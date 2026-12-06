"""Qwen4-35B-A3B decode on ONE RNGD NPU following a FuryFast quantization plan (bench/qwen4_plan42.json).
Every decoder layer = two NPU programs (attention half, MLP half), one token at a time, state (conv/recurrent/KV) kept on the device.
Weights stream from the public HF repo by HTTP range, are quantized in memory (int8 per output channel for planned layers) and sent to the NPU.
Host does: token embedding, n-gram hash + row lookup + PLE (layer 1), argmax. Same compiled program is reused for all layers of one type.
Limits (shortcuts): context <= LMAX tokens, dense causal attention (QSA indexer is exact only up to 2048 tokens), MoE computes all 256 experts
per token (dense-masked), greedy decoding, prefill is token by token.
usage: qwen4_port.py "prompt" [new_tokens=16] [layers=40]"""
import json, os, struct, sys, tempfile, time, math, urllib.request
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack

import torch
import torch.nn.functional as F

REPO = "https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/main/"
LM = "model.language_model."
HC, DIM, HD, NQ, NKV, ROT, NV, NK, KD, VD, KS, TOPK, E_N = 4, 2048, 256, 16, 2, 64, 32, 16, 128, 128, 4, 8, 256
LMAX = int(os.environ.get("LMAX", 128))
EOS = 248044
bf = torch.bfloat16
torch.set_num_threads(8)
LOG = lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True)

# ---------------------------------------------------------------- HF range reads
_idx = json.loads(urllib.request.urlopen(REPO + "model.safetensors.index.json", timeout=60).read())["weight_map"]
_hdr = {}


def _get(shard, rng, tries=6):
    for i in range(tries):
        try:
            return urllib.request.urlopen(urllib.request.Request(REPO + shard, headers={"Range": rng}), timeout=600).read()
        except Exception:
            if i == tries - 1:
                raise
            time.sleep(2 * (i + 1))


def _header(shard):
    if shard not in _hdr:
        n = struct.unpack("<Q", _get(shard, "bytes=0-7"))[0]
        _hdr[shard] = (n, json.loads(_get(shard, f"bytes=8-{7 + n}")))
    return _hdr[shard]


def fetch(name, rows=None):
    shard = _idx[name]
    n, h = _header(shard)
    h = h[name]
    a, b = h["data_offsets"]
    shape = h["shape"]
    if rows is None:
        raw = _get(shard, f"bytes={8 + n + a}-{8 + n + b - 1}")
        return torch.frombuffer(bytearray(raw), dtype=bf).reshape(shape)
    rb = (b - a) // shape[0]
    out = [torch.frombuffer(bytearray(_get(shard, f"bytes={8 + n + a + r * rb}-{8 + n + a + (r + 1) * rb - 1}")), dtype=bf) for r in rows]
    return torch.stack(out)


def fetch_many(names, threads=8):
    with ThreadPoolExecutor(threads) as ex:
        return dict(zip(names, ex.map(fetch, names)))


def q8(w):
    s = w.float().abs().amax(-1, keepdim=True).clamp_min(1e-8) / 127
    return torch.round(w.float() / s).clamp(-127, 127).to(torch.int8), s.squeeze(-1).to(bf)


# ---------------------------------------------------------------- shared math
def hc(h, hn, hd, hu, hb, dtype):
    g = h.float().reshape(-1, HC, DIM)
    n = ((g * torch.rsqrt(g.pow(2).mean(-1, keepdim=True) + 1e-6)).reshape(-1, HC * DIM) * (1 + hn.float())).to(dtype)
    m = torch.sigmoid(F.silu((n @ hd.t()) / HC) @ hu.t()).reshape(-1, HC, DIM)
    mixed = (m * n.reshape(-1, HC, DIM)).mean(-2)
    return mixed, (2 * torch.sigmoid((n @ hb.t()) / HC)) if hb is not None else None


def inject(h, y, inj):
    return h + (y.to(bf).unsqueeze(-2) * inj.to(bf).unsqueeze(-1)).flatten(-2)


def rms(x, w, dtype=bf):
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6) * (1 + w.float())).to(dtype)


def l2(x):
    return x * torch.rsqrt(x.pow(2).sum(-1, keepdim=True) + 1e-6)


class Q(torch.nn.Module):
    """holds named weights either as bf16 params or as int8 buffer + bf16 scale"""
    def put(self, name, w, int8):
        if int8:
            q, s = q8(w); self.register_buffer("q_" + name, q); setattr(self, "s_" + name, torch.nn.Parameter(s, requires_grad=False))
        else:
            setattr(self, "w_" + name, torch.nn.Parameter(w.clone(), requires_grad=False))
        self.__dict__.setdefault("_i8", set())
        if int8:
            self._i8.add(name)

    def w(self, name):
        if name in self._i8:
            return self._buffers["q_" + name].to(bf) * getattr(self, "s_" + name)[..., None]
        return getattr(self, "w_" + name)

    def par(self, name, w):
        setattr(self, "p_" + name, torch.nn.Parameter(w.clone(), requires_grad=False))


class LinAttn(Q):
    def __init__(self, W, hcw, int8):
        super().__init__()
        self._i8 = set()
        for k in ("qkv", "z", "o"):
            self.put(k, W[k], int8)
        for k in ("a", "b", "A", "dt", "cw", "nw"):
            self.par(k, W[k])
        for k, v in hcw.items():
            self.par(k, v)
        sel = torch.zeros(NV, NK); sel[torch.arange(NV), torch.arange(NV) // 2] = 1.0
        self.par("sel", sel.to(bf))

    def forward(self, h, cst, S):
        x, inj = hc(h, self.p_hn, self.p_hd, self.p_hu, self.p_hb, bf)
        mq = (x @ self.w("qkv").t()).t()
        xp = torch.cat([cst, mq], 1)
        cw = self.p_cw.squeeze(1)
        conv = F.silu(sum(cw[:, k:k + 1] * xp[:, k:k + 1] for k in range(KS))).t()
        qq, kk, vv = conv.split([NK * KD, NK * KD, NV * VD], -1)
        qq = torch.einsum("vn,tnd->tvd", self.p_sel, qq.reshape(1, NK, KD))[0]
        kk = torch.einsum("vn,tnd->tvd", self.p_sel, kk.reshape(1, NK, KD))[0]
        vv = vv.reshape(NV, VD)
        qq = l2(qq) / KD ** 0.5; kk = l2(kk)
        beta = torch.sigmoid(x @ self.p_b.t())[0]
        g = (-self.p_A.float().exp() * F.softplus(x @ self.p_a.t() + self.p_dt))[0].to(bf)
        S = S * g.exp()[:, None, None]
        kv = torch.bmm(kk[:, None, :], S).squeeze(1)
        S = S + kk[:, :, None] * ((vv - kv) * beta[:, None])[:, None, :]
        o = torch.bmm(qq[:, None, :], S).squeeze(1)
        z = (x @ self.w("z").t()).reshape(NV, VD)
        o = o * torch.rsqrt(o.float().pow(2).mean(-1, keepdim=True) + 1e-6).to(bf) * self.p_nw        # gated RMSNorm, gate = sigmoid (output_gate_type)
        y = (o * torch.sigmoid(z)).reshape(1, NV * VD) @ self.w("o").t()
        return inject(h, y, inj), xp[:, 1:] * 1.0, S


def _rope(x, cos, sin):
    r, rest = x[..., :ROT], x[..., ROT:]
    return torch.cat([r * cos + torch.cat([-r[..., ROT // 2:], r[..., :ROT // 2]], -1) * sin, rest], -1)


class FullAttn(Q):
    def __init__(self, W, hcw, int8):
        super().__init__()
        self._i8 = set()
        for k in ("q", "k", "v", "o"):
            self.put(k, W[k], int8)
        for k in ("qn", "kn"):
            self.par(k, W[k])
        for k, v in hcw.items():
            self.par(k, v)

    def forward(self, h, K, V, onehot, mask, cos, sin):
        x, inj = hc(h, self.p_hn, self.p_hd, self.p_hu, self.p_hb, bf)
        qg = (x @ self.w("q").t()).reshape(NQ, 2 * HD)
        qh, gate = qg[:, :HD], qg[:, HD:]
        qh = _rope(rms(qh, self.p_qn), cos, sin)
        kn = _rope(rms((x @ self.w("k").t()).reshape(NKV, HD), self.p_kn), cos, sin)
        vn = (x @ self.w("v").t()).reshape(NKV, HD)
        K = K * (1 - onehot) + kn[:, None, :] * onehot
        V = V * (1 - onehot) + vn[:, None, :] * onehot
        sc = torch.einsum("gnd,gld->gnl", qh.reshape(NKV, NQ // NKV, HD), K) * (HD ** -0.5) + mask
        o = torch.einsum("gnl,gld->gnd", torch.softmax(sc.float(), -1).to(bf), V).reshape(1, NQ * HD)
        y = (o * torch.sigmoid(gate.reshape(1, NQ * HD))) @ self.w("o").t()
        return inject(h, y, inj), K * 1.0, V * 1.0


class Moe(Q):
    def __init__(self, W, hcw, int8):
        super().__init__()
        self._i8 = set()
        self.put("gu", W["gu"], int8); self.put("dn", W["dn"], int8)
        for k in ("gate", "sg", "su", "sd", "seg"):
            self.par(k, W[k])
        for k, v in hcw.items():
            self.par(k, v)

    def forward(self, h):
        x, inj = hc(h, self.p_hn, self.p_hd, self.p_hu, self.p_hb, bf)
        probs = F.softmax((x @ self.p_gate.t()).float(), dim=-1)
        v, i = probs.topk(TOPK, -1)
        dense = torch.zeros_like(probs).scatter(1, i, v / v.sum(-1, keepdim=True)).to(bf)
        g, u = torch.einsum("th,efh->etf", x, self.w("gu")).chunk(2, -1)
        o = torch.einsum("eti,ehi->eth", F.silu(g) * u, self.w("dn"))
        y = torch.einsum("te,eth->th", dense, o)
        s = (F.silu(x @ self.p_sg.t()) * (x @ self.p_su.t())) @ self.p_sd.t()
        y = y + torch.sigmoid(x @ self.p_seg.t()) * s
        return inject(h, y, inj)


class Head(Q):
    def __init__(self, W):
        super().__init__()
        self._i8 = set()
        self.put("lm", W["lm"], False)
        for k in ("hn", "hd", "hu"):
            self.par(k, W[k])

    def forward(self, h):
        x, _ = hc(h, self.p_hn, self.p_hd, self.p_hu, None, bf)
        return x @ self.w("lm").t()


# ---------------------------------------------------------------- program cache: one compiled program per (class, int8)
import furiosa.torch as ft
from tplmachine.direct_runtime import prepare_model, _restore_runnable

DEV = torch.device("furiosa:0")
STACK = ExitStack()
PROGS = {}


def make(cls, W, hcw, int8, example):
    """-> (callable taking user inputs, resident device args). Compiles once per (cls,int8); later layers reuse the program."""
    m = (cls(W, hcw, int8) if hcw is not None else cls(W)).eval()
    key = (cls.__name__, int8)
    dm = prepare_model(m, example, artifact_root=tempfile.mkdtemp(dir="/root/dongjin/fastbench/art"))
    dm = dm.__enter__()
    parts = dm.export_parts()
    args = [v.to(DEV) for v in parts["runtime_args"]]
    slots = [i for i, s in enumerate(parts["bindings"]["inputs"]) if s["kind"] == "user_input"]
    if key not in PROGS:
        STACK.callback(dm.__exit__, None, None, None)
        PROGS[key] = (ft.Runnable(_restore_runnable(parts["runnable"])).to(DEV), slots, [tuple(v.shape) for v in args])
        LOG("compiled", key, "user slots", slots)
    else:
        assert [tuple(v.shape) for v in args] == PROGS[key][2], "argument layout differs between layers"
        dm.__exit__(None, None, None)
    prog, slots, _ = PROGS[key]

    def run(*ins):
        a = list(args)
        for j, i in enumerate(slots):
            a[i] = ins[j]
        return prog(*a)
    return run, sum(v.numel() * v.element_size() for v in args)


# ---------------------------------------------------------------- host side: n-gram ids + PLE (layer 1)
def _is_prime(v):
    return v >= 2 and all(v % d for d in range(2, math.isqrt(v) + 1))


def head_vocab(ple_index=0, heads=16, base=10_000_000):
    out, p = [], base - 1
    for gi in range(ple_index * heads, ple_index * heads + heads):
        p = base - 1
        for _ in range(gi + 1):
            p += 1
            while not _is_prime(p):
                p += 1
        out.append(p)
    return out


M64 = (1 << 64) - 1
def _splitmix(v):
    v = (v + 0x9E3779B97F4A7C15) & M64
    v = ((v ^ (v >> 30)) * 0xBF58476D1CE4E5B9) & M64
    v = ((v ^ (v >> 27)) * 0x94D049BB133111EB) & M64
    return (v ^ (v >> 31)) & M64


def multipliers(vocab=248320, ngram=3, ple_index=0, seed=1234):
    half = max(1, ((1 << 63) - 1) // vocab // 2)
    base = seed + 10007 * ple_index
    return [2 * (_splitmix((base + 0x9E3779B97F4A7C15 * (i + 1)) & M64) % half) + 1 for i in range(ngram)]


MULT = torch.tensor(multipliers(), dtype=torch.long)
HV = head_vocab()
HV_T = torch.tensor(HV, dtype=torch.long)
HOFF = torch.tensor([sum(HV[:i]) for i in range(16)], dtype=torch.long)


def ngram_rows(tokens):
    """row indices (16) into the concatenated n-gram table for the LAST token of `tokens` (eos-padded history)."""
    hist = [EOS, EOS] + list(tokens)
    p = len(hist) - 1
    last_eos = max([i for i, t in enumerate(hist[:p]) if t == EOS], default=-1)
    seg_start = last_eos + 1
    sh = []
    for s in range(3):
        src = p - s
        valid = (p - seg_start >= s) and src >= 0
        sh.append(hist[src] if (s == 0 or valid) else EOS)
    ids = []
    for ng in range(2, 4):
        mixed = sh[0] * MULT[0]
        for k in range(1, ng):
            mixed = torch.bitwise_xor(mixed, sh[k] * MULT[k])
        a = (ng - 2) * 8
        ids.append(torch.remainder(mixed, HV_T[a:a + 8]) + HOFF[a:a + 8])
    return torch.cat(ids).tolist()


SHARD_ROWS = 1250028
_row_cache = {}


def ngram_embed(tokens):
    rows = ngram_rows(tokens)
    need = [r for r in rows if r not in _row_cache]
    nm = lambda r: f"{LM}layers.1.ple.ple_embedding.ngram_embedding.shard_{r // SHARD_ROWS}.weight"
    with ThreadPoolExecutor(16) as ex:
        for r, v in zip(need, ex.map(lambda r: fetch(nm(r), [r % SHARD_ROWS])[0], need)):
            _row_cache[r] = v
    return torch.cat([_row_cache[r] for r in rows]).float()[None]              # [1,2048]


class PLE:
    def __init__(self):
        names = {k: f"{LM}layers.1.ple.{v}" for k, v in dict(kp="key_proj.weight", vp="value_proj.weight", nk="norm_key.weight",
                 nq="norm_query.weight", nc="norm_conv.weight", cv="conv1d.weight").items()}
        self.w = {k: v.float() for k, v in fetch_many(list(names.values())).items()}
        self.w = {k: self.w[names[k]] for k in names}
        self.hist = torch.zeros(9, HC * DIM)          # last 9 normed gated values (dilation 3, kernel 4)

    def gn(self, x, w):
        g = x.reshape(-1, HC, DIM)
        return (g * torch.rsqrt(g.pow(2).mean(-1, keepdim=True) + 1e-6)).reshape(-1, HC * DIM) * (1 + w)

    def __call__(self, h, tokens):
        w = self.w
        emb = ngram_embed(tokens)
        key = self.gn(emb @ w["kp"].t(), w["nk"]).reshape(HC, DIM)
        value = emb @ w["vp"].t()
        query = self.gn(h.float(), w["nq"]).reshape(HC, DIM)
        gate = (key * query).sum(-1, keepdim=True) / math.sqrt(DIM)
        gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
        gv = (torch.sigmoid(gate) * value).reshape(1, HC * DIM)          # [1,8192]
        gvn = self.gn(gv, w["nc"])
        taps = torch.cat([self.hist[0:1], self.hist[3:4], self.hist[6:7], gvn])           # t-9, t-6, t-3, t
        conv = F.silu((taps * w["cv"].squeeze(1).t()).sum(0, keepdim=True))
        self.hist = torch.cat([self.hist[1:], gvn])
        return (gv + conv).to(bf)


# ---------------------------------------------------------------- build
def build(n_layers, plan):
    layers = []
    t0 = time.time()
    ex = lambda *s: tuple(torch.zeros(*a, dtype=bf) for a in s)
    for i in range(n_layers):
        lin = i % 4 != 3
        ap, mp = f"{LM}layers.{i}.", f"{LM}layers.{i}.mlp."
        hcn = lambda kind: {k: f"{LM}layers.{i}.{kind}_hyper_connection.{v}" for k, v in dict(hn="hc_norm.weight", hd="input_mix_weight_down.weight",
                            hu="input_mix_weight_up.weight", hb="block_inject_weight.weight").items()}
        if lin:
            an = dict(qkv="linear_attn.in_proj_qkv.weight", z="linear_attn.in_proj_z.weight", o="linear_attn.out_proj.weight", a="linear_attn.in_proj_a.weight",
                      b="linear_attn.in_proj_b.weight", A="linear_attn.A_log", dt="linear_attn.dt_bias", cw="linear_attn.conv1d.weight", nw="linear_attn.norm.weight")
        else:
            an = dict(q="self_attn.q_proj.weight", k="self_attn.k_proj.weight", v="self_attn.v_proj.weight", o="self_attn.o_proj.weight",
                      qn="self_attn.q_norm.weight", kn="self_attn.k_norm.weight")
        mn = dict(gu="mlp.experts.gate_up_proj", dn="mlp.experts.down_proj", gate="mlp.gate.weight", sg="mlp.shared_expert.gate_proj.weight",
                  su="mlp.shared_expert.up_proj.weight", sd="mlp.shared_expert.down_proj.weight", seg="mlp.shared_expert_gate.weight")
        got = fetch_many([ap + v for v in {**an, **mn}.values()] + [v for kind in ("attn", "mlp") for v in hcn(kind).values()])
        pick = lambda d, pre=ap: {k: got[pre + v] for k, v in d.items()}
        A, Mo = pick(an), pick(mn)
        hA = {k: got[v] for k, v in hcn("attn").items()}
        hM = {k: got[v] for k, v in hcn("mlp").items()}
        int8_mlp = plan["experts"][str(i)] == "int8w"
        h0 = torch.zeros(1, HC * DIM, dtype=bf)
        if lin:
            run_a, nb_a = make(LinAttn, A, hA, False, (h0, torch.zeros(8192, 3, dtype=bf), torch.zeros(NV, KD, VD, dtype=bf)))
            st = (torch.zeros(8192, 3, dtype=bf).to(DEV), torch.zeros(NV, KD, VD, dtype=bf).to(DEV))
        else:
            run_a, nb_a = make(FullAttn, A, hA, False, (h0, torch.zeros(NKV, LMAX, HD, dtype=bf), torch.zeros(NKV, LMAX, HD, dtype=bf),
                                                       torch.zeros(LMAX, 1, dtype=bf), torch.zeros(1, LMAX, dtype=bf), torch.zeros(1, ROT, dtype=bf), torch.zeros(1, ROT, dtype=bf)))
            st = (torch.zeros(NKV, LMAX, HD, dtype=bf).to(DEV), torch.zeros(NKV, LMAX, HD, dtype=bf).to(DEV))
        run_m, nb_m = make(Moe, Mo, hM, int8_mlp, (h0,))
        layers.append(dict(lin=lin, run_a=run_a, run_m=run_m, st=list(st)))
        LOG(f"layer {i} {'lin' if lin else 'full'} mlp={'int8' if int8_mlp else 'bf16'} device {(nb_a + nb_m) / 2**20:.0f}MiB total {time.time() - t0:.0f}s")
        del got, A, Mo
    return layers


def rope_inputs(pos):
    f = pos * (1.0 / (1e7 ** (torch.arange(0, ROT, 2).float() / ROT)))
    e = torch.cat([f, f])
    oh = torch.zeros(LMAX, 1, dtype=bf); oh[pos] = 1
    mk = torch.full((1, LMAX), -1e4, dtype=bf); mk[0, :pos + 1] = 0
    return oh, mk, e.cos()[None].to(bf), e.sin()[None].to(bf)


def forward_token(layers, embed, ple, tokens, pos, head):
    h = embed[tokens[-1]][None].repeat(1, HC).to(bf).to(DEV)
    oh, mk, c, s = [t.to(DEV) for t in rope_inputs(pos)]
    for i, L in enumerate(layers):
        if i == 1 and ple is not None:
            h = (h.cpu().float() + ple(h.cpu(), tokens).float()).to(bf).to(DEV)
        if L["lin"]:
            h, L["st"][0], L["st"][1] = L["run_a"](h, *L["st"])
        else:
            h, L["st"][0], L["st"][1] = L["run_a"](h, L["st"][0], L["st"][1], oh, mk, c, s)
        h = L["run_m"](h)
        h = h[0] if isinstance(h, (list, tuple)) else h
    out = head(h)
    return (out[0] if isinstance(out, (list, tuple)) else out).cpu().float()[0]


if __name__ == "__main__":
    prompt = sys.argv[1] if len(sys.argv) > 1 else "The capital of France is"
    n_new = int(sys.argv[2]) if len(sys.argv) > 2 else 16
    n_layers = int(sys.argv[3]) if len(sys.argv) > 3 else 40
    os.makedirs("/root/dongjin/fastbench/art", exist_ok=True)
    plan = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "qwen4_plan42.json")))
    from tokenizers import Tokenizer
    tok = Tokenizer.from_str(_get("tokenizer-compat/tokenizer.json", "bytes=0-").decode())
    ids = tok.encode(prompt).ids
    LOG("prompt ids", ids)
    embed = fetch(LM + "embed_tokens.weight")
    LOG("embed loaded", tuple(embed.shape))
    layers = build(n_layers, plan)
    Wh = fetch_many([LM + "hyper_connection_mixer." + v for v in ("hc_norm.weight", "input_mix_weight_down.weight", "input_mix_weight_up.weight")] + ["lm_head.weight"])
    head_run, _ = make(Head, dict(lm=Wh["lm_head.weight"], hn=Wh[LM + "hyper_connection_mixer.hc_norm.weight"], hd=Wh[LM + "hyper_connection_mixer.input_mix_weight_down.weight"],
                                  hu=Wh[LM + "hyper_connection_mixer.input_mix_weight_up.weight"]), None, False, (torch.zeros(1, HC * DIM, dtype=bf),))
    ple = PLE() if n_layers > 1 else None
    toks, out_ids, t_dec = [], [], []
    for pos in range(len(ids) + n_new - 1):
        toks.append(ids[pos] if pos < len(ids) else out_ids[-1])
        t0 = time.time()
        logits = forward_token(layers, embed, ple, toks, pos, head_run)
        if pos >= len(ids) - 1:
            out_ids.append(int(logits.argmax()))
            t_dec.append(time.time() - t0)
            LOG("token", out_ids[-1], repr(tok.decode(out_ids)), f"{t_dec[-1] * 1000:.0f}ms")
        if pos + 1 >= LMAX:
            break
    print(json.dumps(dict(prompt=prompt, output=tok.decode(out_ids), ids=out_ids, ms_per_token=sum(t_dec) / max(len(t_dec), 1) * 1000)), flush=True)
