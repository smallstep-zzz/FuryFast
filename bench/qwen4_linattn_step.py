"""Attention half-layer for a LINEAR-attention layer (attn_hyper_connection + GatedDeltaNet + injection), real weights, ONE-token decode STEP with explicit conv/recurrent state in and out; T steps are chained on the NPU.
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



def q8(w):
    s = w.float().abs().amax(-1, keepdim=True).clamp_min(1e-8) / 127
    return torch.round(w.float() / s).clamp(-127, 127).to(torch.int8), s.squeeze(-1).to(torch.bfloat16)


SEL_G = torch.zeros(NV, NK)
SEL_G[torch.arange(NV), torch.arange(NV) // 2] = 1.0


def step(x, cst, S, qkv_w, z_w, o_w, a_w, b_w, A, dt, cw, nw, sel, dtype):
    """x [1,DIM], cst [C,3] last conv inputs, S [NV,KD,VD] -> (y [1,DIM], cst, S)"""
    mq = (x @ qkv_w.t()).t()                                   # [C,1]
    xp = torch.cat([cst, mq], 1)                               # [C,4]
    conv = F.silu(sum(cw[:, k:k + 1] * xp[:, k:k + 1] for k in range(KS))).t()   # [1,C]
    qq, kk, vv = conv.split([NK * KD, NK * KD, NV * VD], -1)
    qq = torch.einsum('vn,tnd->tvd', sel, qq.reshape(1, NK, KD))[0]; kk = torch.einsum('vn,tnd->tvd', sel, kk.reshape(1, NK, KD))[0]; vv = vv.reshape(NV, VD)
    qq = l2(qq) / KD ** 0.5; kk = l2(kk)
    beta = torch.sigmoid(x @ b_w.t())[0].to(dtype)
    g = (-A.exp() * F.softplus(x @ a_w.t() + dt))[0].to(dtype)
    S = S * g.exp()[:, None, None]
    kv = torch.bmm(kk[:, None, :], S).squeeze(1)
    S = S + kk[:, :, None] * ((vv - kv) * beta[:, None])[:, None, :]
    o = torch.bmm(qq[:, None, :], S).squeeze(1)                # [NV,VD]
    z = (x @ z_w.t()).reshape(NV, VD)
    o = o * torch.rsqrt(o.float().pow(2).mean(-1, keepdim=True) + 1e-6).to(dtype) * nw
    return ((o * torch.sigmoid(z)).reshape(1, NV * VD) @ o_w.t()), xp[:, 1:] * 1.0, S


def hc(h, w, dtype):
    g = h.float().reshape(-1, HC, DIM)
    n = ((g * torch.rsqrt(g.pow(2).mean(-1, keepdim=True) + 1e-6)).reshape(-1, HC * DIM) * (1 + w["hn"].float())).to(dtype)
    m = torch.sigmoid(F.silu((n @ w["hd"].t()) / HC) @ w["hu"].t()).reshape(-1, HC, DIM)
    return (m * n.reshape(-1, HC, DIM)).mean(-2), 2 * torch.sigmoid((n @ w["hb"].t()) / HC)


def ref_steps(hs):
    cst, S, outs = torch.zeros(NV * KD * 0 + 8192, 3), torch.zeros(NV, KD, VD), []
    wf = {k: v.float() for k, v in W.items()}
    for h in hs:
        x, inj = hc(h[None], wf, torch.float32)
        y, cst, S = step(x, cst, S, wf["qkv"], wf["z"], wf["o"], wf["a"], wf["b"], wf["A"], wf["dt"], wf["cw"].squeeze(1), wf["nw"], SEL_G, torch.float32)
        outs.append(h[None] + (y.unsqueeze(-2) * inj.unsqueeze(-1)).flatten(-2))
    return torch.cat(outs)


class Step(torch.nn.Module):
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
        return self._buffers["q" + k].to(torch.bfloat16) * getattr(self, "s" + k)[:, None] if self.int8 else getattr(self, k)

    def forward(self, h, cst, S):
        x, inj = hc(h, dict(hn=self.hn, hd=self.hd, hu=self.hu, hb=self.hb), torch.bfloat16)
        y, cst, S = step(x, cst, S, self.w("qkv"), self.w("z"), self.w("o"), self.a, self.b, self.A.float(), self.dt, self.cw.squeeze(1), self.nw, self.sel, torch.bfloat16)
        return h + (y.to(torch.bfloat16).unsqueeze(-2) * inj.to(torch.bfloat16).unsqueeze(-1)).flatten(-2), cst, S


hs = torch.randn(T, HC * DIM)
ref = ref_steps(hs)
rel = lambda a, b: ((a - b).pow(2).sum() / b.pow(2).sum()).sqrt().item()
res = dict(layer=layer, tokens=T, note="synthetic inputs, real weights, T chained one-token steps, state kept on device", npu={})
sys.path.insert(0, "/root/dongjin/fastbench")
import furiosa.torch as ft
from tplmachine.direct_runtime import prepare_model, _restore_runnable

bf = torch.bfloat16
for kind in ("int8w", "bf16"):
    try:
        m = Step(kind == "int8w").eval()
        ex = (hs[:1].to(bf), torch.zeros(8192, 3, dtype=bf), torch.zeros(NV, KD, VD, dtype=bf))
        t0 = time.time()
        with prepare_model(m, ex, artifact_root=tempfile.mkdtemp(dir="/root/dongjin/fastbench")) as dm:
            comp = time.time() - t0
            parts = dm.export_parts()
            prog = ft.Runnable(_restore_runnable(parts["runnable"])).to("furiosa:0")
            base = [v.to("furiosa:0") for v in parts["runtime_args"]]
            slots = [i for i, s in enumerate(parts["bindings"]["inputs"]) if s["kind"] == "user_input"]
            dev = torch.device("furiosa:0")
            cst, S, ys, ts = ex[1].to(dev), ex[2].to(dev), [], []
            for t in range(T):
                args = list(base)
                for j, i in enumerate(slots):
                    args[i] = (hs[t:t + 1].to(bf).to(dev), cst, S)[j]
                t1 = time.perf_counter()
                y, cst, S = prog(*args)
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
