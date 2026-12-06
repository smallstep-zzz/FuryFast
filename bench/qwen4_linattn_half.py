"""Attention half-layer for a LINEAR-attention layer (attn_hyper_connection + GatedDeltaNet + injection), real weights, T tokens from an empty state.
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


p = f"model.language_model.layers.{layer}.linear_attn."
q = f"model.language_model.layers.{layer}.attn_hyper_connection."
W = {k: fetch(p + v) for k, v in dict(qkv="in_proj_qkv.weight", z="in_proj_z.weight", o="out_proj.weight", a="in_proj_a.weight", b="in_proj_b.weight",
     A="A_log", dt="dt_bias", cw="conv1d.weight", nw="norm.weight").items()}
for k, v in dict(hn="hc_norm.weight", hd="input_mix_weight_down.weight", hu="input_mix_weight_up.weight", hb="block_inject_weight.weight").items():
    W[k] = fetch(q + v)
HC, DIM, KD, VD, NV, NK, KS = 4, 2048, 128, 128, 32, 16, 4
F32 = lambda k: W[k].float()


def hc_pre(h, w):
    g = h.float().reshape(-1, HC, DIM)
    n = (g * torch.rsqrt(g.pow(2).mean(-1, keepdim=True) + 1e-6)).reshape(-1, HC * DIM) * (1 + w["hn"].float())
    m = torch.sigmoid(F.silu((n @ w["hd"].float().t()) / HC) @ w["hu"].float().t()).reshape(-1, HC, DIM)
    return (m * n.reshape(-1, HC, DIM)).mean(-2), 2 * torch.sigmoid((n @ w["hb"].float().t()) / HC)


def l2(x):
    return x * torch.rsqrt(x.pow(2).sum(-1, keepdim=True) + 1e-6)


SEL_G = torch.zeros(32, 16)
SEL_G[torch.arange(32), torch.arange(32) // 2] = 1.0
STAGE = int(os.environ.get('STAGE', 0))


def core(x, qkv_w, z_w, o_w, a_w, b_w, A, dt, cw, nw, dtype, SEL):
    """x [T,DIM] -> [T,DIM]; shared by the CPU reference (fp32) and the NPU module (bf16)."""
    T = x.shape[0]
    mq = (x @ qkv_w.t()).t()                                   # [C,T]
    xp = F.pad(mq, (KS - 1, 0))
    mq = F.silu(sum(cw[:, k:k + 1] * xp[:, k:k + T] for k in range(KS))).t()   # causal depthwise conv
    if STAGE == 1: return mq
    qq, kk, vv = mq.split([NK * KD, NK * KD, NV * VD], -1)
    # head v reads key head v//2 (matmul instead of repeat_interleave)
    qq = torch.einsum('vn,tnd->tvd', SEL, qq.reshape(T, NK, KD)); kk = torch.einsum('vn,tnd->tvd', SEL, kk.reshape(T, NK, KD)); vv = vv.reshape(T, NV, VD)
    qq = l2(qq) / KD ** 0.5; kk = l2(kk)
    if STAGE == 2: return (qq + kk).reshape(T, -1)
    beta = torch.sigmoid(x @ b_w.t())
    g = -A.exp() * F.softplus(x @ a_w.t() + dt)
    g = g.to(dtype); beta = beta.to(dtype); qq = qq.to(dtype); kk = kk.to(dtype); vv = vv.to(dtype)
    S = torch.zeros(NV, KD, VD, dtype=dtype)
    outs = []
    for t in range(T):
        S = S * g[t].exp()[:, None, None]
        kv = torch.bmm(kk[t][:, None, :], S).squeeze(1)
        S = S + kk[t][:, :, None] * ((vv[t] - kv) * beta[t][:, None])[:, None, :]
        outs.append(torch.bmm(qq[t][:, None, :], S).squeeze(1))
    o = torch.stack(outs)                                      # [T,NV,VD]
    if STAGE == 3: return o.reshape(T, -1)
    z = (x @ z_w.t()).reshape(T, NV, VD)
    o = o * torch.rsqrt(o.float().pow(2).mean(-1, keepdim=True) + 1e-6).to(dtype) * nw
    return (o * torch.sigmoid(z)).reshape(T, NV * VD) @ o_w.t()


def reference_half(h):
    mixed, inj = hc_pre(h, W)
    y = core(mixed, F32("qkv"), F32("z"), F32("o"), F32("a"), F32("b"), F32("A"), F32("dt"), F32("cw").squeeze(1), F32("nw"), torch.float32, SEL_G)
    return h.float() + (y.unsqueeze(-2) * inj.unsqueeze(-1)).flatten(-2)


def q8(w):
    s = w.float().abs().amax(-1, keepdim=True).clamp_min(1e-8) / 127
    return torch.round(w.float() / s).clamp(-127, 127).to(torch.int8), s.squeeze(-1).to(torch.bfloat16)


class Block(torch.nn.Module):
    def __init__(self, int8):
        super().__init__()
        self.int8 = int8
        for k in ("qkv", "z", "o"):
            if int8:
                qq, s = q8(W[k]); self.register_buffer("q" + k, qq); setattr(self, "s" + k, torch.nn.Parameter(s, requires_grad=False))
            else:
                setattr(self, k, torch.nn.Parameter(W[k].clone(), requires_grad=False))
        self.sel = torch.nn.Parameter(SEL_G.to(torch.bfloat16), requires_grad=False)
        for k in ("a", "b", "A", "dt", "cw", "nw", "hn", "hd", "hu", "hb"):
            setattr(self, k, torch.nn.Parameter(W[k].clone(), requires_grad=False))

    def w(self, k):
        return self.__dict__["_buffers"]["q" + k].to(torch.bfloat16) * getattr(self, "s" + k)[:, None] if self.int8 else getattr(self, k)

    def forward(self, h):
        g = h.float().reshape(-1, HC, DIM)
        n = ((g * torch.rsqrt(g.pow(2).mean(-1, keepdim=True) + 1e-6)).reshape(-1, HC * DIM) * (1 + self.hn.float())).to(torch.bfloat16)
        m = torch.sigmoid(F.silu((n @ self.hd.t()) / HC) @ self.hu.t()).reshape(-1, HC, DIM)
        x = (m * n.reshape(-1, HC, DIM)).mean(-2)
        inj = 2 * torch.sigmoid((n @ self.hb.t()) / HC)
        y = core(x, self.w("qkv"), self.w("z"), self.w("o"), self.a, self.b, self.A.float(), self.dt, self.cw.squeeze(1), self.nw, torch.bfloat16, self.sel)
        if STAGE: return y
        return h + (y.to(torch.bfloat16).unsqueeze(-2) * inj.to(torch.bfloat16).unsqueeze(-1)).flatten(-2)


x = torch.randn(T, HC * DIM)
ref = reference_half(x) if not STAGE else None
rel = lambda a, b: ((a - b).pow(2).sum() / b.pow(2).sum()).sqrt().item()
res = dict(layer=layer, tokens=T, note="synthetic inputs, real weights, linear attention from empty state, recurrence unrolled in bf16", npu={})
sys.path.insert(0, "/root/dongjin/fastbench")
import furiosa.torch as ft
from tplmachine.direct_runtime import prepare_model, _restore_runnable

xb = x.to(torch.bfloat16)
for kind in (("bf16",) if STAGE else ("int8w", "bf16")):
    try:
        m = Block(kind == "int8w").eval()
        t0 = time.time()
        with prepare_model(m, (xb,), artifact_root=tempfile.mkdtemp(dir="/root/dongjin/fastbench")) as dm:
            comp = time.time() - t0
            parts = dm.export_parts()
            prog = ft.Runnable(_restore_runnable(parts["runnable"])).to("furiosa:0")
            args = [v.to("furiosa:0") for v in parts["runtime_args"]]
            ins = iter([xb])
            for i, s in enumerate(parts["bindings"]["inputs"]):
                if s["kind"] == "user_input":
                    args[i] = next(ins).to("furiosa:0")
            ts, y = [], None
            for i in range(14):
                t1 = time.perf_counter()
                y = prog(*args)
                ft.current_stream(torch.device("furiosa:0")).synchronize()
                if i >= 4:
                    ts.append(time.perf_counter() - t1)
            y = (y[0] if isinstance(y, (list, tuple)) else y).cpu().float()
        ts.sort()
        res["npu"][kind] = dict(compile_s=round(comp), latency_s=ts[len(ts) // 2], rel_err_vs_cpu_fp32=rel(y, ref) if not STAGE else None,
                                weight_bytes=sum(v.numel() * v.element_size() for v in parts["runtime_args"]) - xb.numel() * 2)
    except Exception as ex:
        res["npu"][kind] = dict(error=f"{type(ex).__name__}: {str(ex)[-400:]}")
    print(kind, json.dumps(res["npu"][kind]), flush=True)
    json.dump(res, open(out, "w"), indent=1)
