"""Attention half-layer for a LINEAR-attention layer (attn_hyper_connection + GatedDeltaNet + injection), real weights, FULL-attention layer (attn_hyper_connection + gated GQA attention with RoPE, KV cache in/out) ONE-token decode steps, real weights.
QSA indexer NOT ported: for context <= budget (2048 tokens) it selects every complete group plus the tail, i.e. plain causal attention.
Run ONE real Qwen4-35B-A3B MoE block (router + 256 experts + shared expert) of a chosen layer on npu1 and compare with a CPU fp32 reference.
usage: qwen4_moe_block.py OUT.json [layer=20] [tokens=4]
Routing (softmax/top-k/normalise) runs on the host; the NPU gets a dense [T,E] weight matrix (zeros for unselected experts) and
computes ALL experts, so latency here is NOT representative of sparse execution; only correctness and weight size are.
Experts are int8 (per-output-channel scale, dequantized in-graph) = the 42GiB plan's 8-bit scheme. Inputs are synthetic."""
import json, os, struct, sys, tempfile, time, urllib.request

import torch
import torch.nn.functional as F

REPO = "https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/main/"
out = sys.argv[1]
layer = int(sys.argv[2]) if len(sys.argv) > 2 else 20
T = int(sys.argv[3]) if len(sys.argv) > 3 else 4
torch.manual_seed(0)
torch.set_num_threads(4)


def get(url, rng):
    return urllib.request.urlopen(urllib.request.Request(url, headers={"Range": rng}), timeout=900).read()


idx = json.loads(urllib.request.urlopen(REPO + "model.safetensors.index.json", timeout=60).read())["weight_map"]


def fetch(name):
    shard = idx[name]
    n = struct.unpack("<Q", get(REPO + shard, "bytes=0-7"))[0]
    h = json.loads(get(REPO + shard, f"bytes=8-{7 + n}"))[name]
    a, b = h["data_offsets"]
    raw = get(REPO + shard, f"bytes={8 + n + a}-{8 + n + b - 1}")
    return torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).reshape(h["shape"])


LAYER_T = layer
p = f"model.language_model.layers.{layer}.self_attn."
q = f"model.language_model.layers.{layer}.attn_hyper_connection."
W = {k: fetch(p + v) for k, v in dict(q="q_proj.weight", k="k_proj.weight", v="v_proj.weight", o="o_proj.weight", qn="q_norm.weight", kn="k_norm.weight").items()}
for k, v in dict(hn="hc_norm.weight", hd="input_mix_weight_down.weight", hu="input_mix_weight_up.weight", hb="block_inject_weight.weight").items():
    W[k] = fetch(q + v)
HC, DIM, HD, NQ, NKV, ROT, LMAX = 4, 2048, 256, 16, 2, 64, 8
def q8(w):
    s = w.float().abs().amax(-1, keepdim=True).clamp_min(1e-8) / 127
    return torch.round(w.float() / s).clamp(-127, 127).to(torch.int8), s.squeeze(-1).to(torch.bfloat16)


def hc(h, w, dtype):
    g = h.float().reshape(-1, HC, DIM)
    n = ((g * torch.rsqrt(g.pow(2).mean(-1, keepdim=True) + 1e-6)).reshape(-1, HC * DIM) * (1 + w["hn"].float())).to(dtype)
    m = torch.sigmoid(F.silu((n @ w["hd"].t()) / HC) @ w["hu"].t()).reshape(-1, HC, DIM)
    return (m * n.reshape(-1, HC, DIM)).mean(-2), 2 * torch.sigmoid((n @ w["hb"].t()) / HC)




def rms(x, w, dtype):
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6) * (1 + w.float())).to(dtype)


def rope(x, cos, sin):                                  # x [..., 256]; rotate first 64 dims
    r, rest = x[..., :ROT], x[..., ROT:]
    rh = torch.cat([-r[..., ROT // 2:], r[..., :ROT // 2]], -1)
    return torch.cat([r * cos + rh * sin, rest], -1)


def cos_sin(pos):
    f = pos * (1.0 / (1e7 ** (torch.arange(0, ROT, 2).float() / ROT)))
    e = torch.cat([f, f])
    return e.cos()[None], e.sin()[None]


def step(x, K, V, onehot, mask, cos, sin, wq, wk, wv, wo, qn, kn, dtype):
    """x [1,DIM]; K,V [NKV,LMAX,HD]; onehot [LMAX,1] marks this position; mask [1,LMAX] additive (0 / -1e4)"""
    qg = (x @ wq.t()).reshape(NQ, 2 * HD)
    qh, gate = qg[:, :HD], qg[:, HD:]
    qh = rope(rms(qh, qn, dtype), cos, sin)
    kn_ = rope(rms((x @ wk.t()).reshape(NKV, HD), kn, dtype), cos, sin)
    vn = (x @ wv.t()).reshape(NKV, HD)
    K = K * (1 - onehot) + kn_[:, None, :] * onehot
    V = V * (1 - onehot) + vn[:, None, :] * onehot
    sc = torch.einsum("gnd,gld->gnl", qh.reshape(NKV, NQ // NKV, HD), K) * (HD ** -0.5) + mask
    pr = torch.softmax(sc.float(), -1).to(dtype)
    o = torch.einsum("gnl,gld->gnd", pr, V).reshape(1, NQ * HD)
    return (o * torch.sigmoid(gate.reshape(1, NQ * HD))) @ wo.t(), K, V


def masks(t, dtype):
    oh = torch.zeros(LMAX, 1, dtype=dtype); oh[t] = 1
    mk = torch.full((1, LMAX), -1e4, dtype=dtype); mk[0, :t + 1] = 0
    c, s_ = cos_sin(float(t))
    return oh, mk, c.to(dtype), s_.to(dtype)


def ref_steps(hs):
    wf = {k: v.float() for k, v in W.items()}
    K, V, outs = torch.zeros(NKV, LMAX, HD), torch.zeros(NKV, LMAX, HD), []
    for t, h in enumerate(hs):
        x, inj = hc(h[None], wf, torch.float32)
        oh, mk, c, s_ = masks(t, torch.float32)
        y, K, V = step(x, K, V, oh, mk, c, s_, wf["q"], wf["k"], wf["v"], wf["o"], wf["qn"], wf["kn"], torch.float32)
        outs.append(h[None] + (y.unsqueeze(-2) * inj.unsqueeze(-1)).flatten(-2))
    return torch.cat(outs)


class Step(torch.nn.Module):
    def __init__(self, int8):
        super().__init__()
        self.int8 = int8
        for k in ("q", "k", "v", "o"):
            if int8:
                qq, s = q8(W[k]); self.register_buffer("q_" + k, qq); setattr(self, "s_" + k, torch.nn.Parameter(s, requires_grad=False))
            else:
                setattr(self, "w_" + k, torch.nn.Parameter(W[k].clone(), requires_grad=False))
        for k in ("qn", "kn", "hn", "hd", "hu", "hb"):
            setattr(self, k, torch.nn.Parameter(W[k].clone(), requires_grad=False))

    def w(self, k):
        return self._buffers["q_" + k].to(torch.bfloat16) * getattr(self, "s_" + k)[:, None] if self.int8 else getattr(self, "w_" + k)

    def forward(self, h, K, V, onehot, mask, cos, sin):
        x, inj = hc(h, dict(hn=self.hn, hd=self.hd, hu=self.hu, hb=self.hb), torch.bfloat16)
        y, K, V = step(x, K, V, onehot, mask, cos, sin, self.w("q"), self.w("k"), self.w("v"), self.w("o"), self.qn, self.kn, torch.bfloat16)
        return h + (y.to(torch.bfloat16).unsqueeze(-2) * inj.to(torch.bfloat16).unsqueeze(-1)).flatten(-2), K * 1.0, V * 1.0


hs = torch.randn(T, HC * DIM)
ref = ref_steps(hs)
rel = lambda a, b: ((a - b).pow(2).sum() / b.pow(2).sum()).sqrt().item()
res = dict(layer=layer, tokens=T, note="synthetic inputs, real weights, T chained one-token steps with KV cache on device, dense causal attention", npu={})
sys.path.insert(0, "/root/dongjin/fastbench")
import furiosa.torch as ft
from tplmachine.direct_runtime import prepare_model, _restore_runnable

bf = torch.bfloat16
for kind in ("int8w", "bf16"):
    try:
        m = Step(kind == "int8w").eval()
        ex = (hs[:1].to(bf), torch.zeros(NKV, LMAX, HD, dtype=bf), torch.zeros(NKV, LMAX, HD, dtype=bf), *masks(0, bf))
        t0 = time.time()
        with prepare_model(m, ex, artifact_root=tempfile.mkdtemp(dir="/root/dongjin/fastbench")) as dm:
            comp = time.time() - t0
            parts = dm.export_parts()
            prog = ft.Runnable(_restore_runnable(parts["runnable"])).to("furiosa:0")
            base = [v.to("furiosa:0") for v in parts["runtime_args"]]
            slots = [i for i, s in enumerate(parts["bindings"]["inputs"]) if s["kind"] == "user_input"]
            dev = torch.device("furiosa:0")
            K, V, ys, ts = ex[1].to(dev), ex[2].to(dev), [], []
            for t in range(T):
                args = list(base)
                ins = (hs[t:t + 1].to(bf), None, None, *masks(t, bf))
                for j, i in enumerate(slots):
                    args[i] = K if j == 1 else V if j == 2 else ins[j].to(dev)
                t1 = time.perf_counter()
                y, K, V = prog(*args)
                ft.current_stream(dev).synchronize()
                ts.append(time.perf_counter() - t1)
                ys.append(y.cpu().float())
        err = [rel(ys[t], ref[t:t + 1]) for t in range(T)]
        res["npu"][kind] = dict(compile_s=round(comp), step_s=sorted(ts)[len(ts) // 2], rel_err_per_step=err,
                                weight_bytes=sum(v.numel() * v.element_size() for v in parts["runtime_args"]) - sum(e.numel() * 2 for e in ex))
    except Exception as ex_:
        res["npu"][kind] = dict(error=f"{type(ex_).__name__}: {str(ex_)[-500:]}")
    print(kind, json.dumps(res["npu"][kind]), flush=True)
    json.dump(res, open(out, "w"), indent=1)
