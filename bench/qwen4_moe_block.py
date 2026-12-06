"""Run ONE real Qwen4-35B-A3B MoE block (router + 256 experts + shared expert) of a chosen layer on npu1 and compare with a CPU fp32 reference.
usage: qwen4_moe_block.py OUT.json [layer=20] [tokens=4]
Routing (softmax/top-k/normalise) runs on the host; the NPU gets a dense [T,E] weight matrix (zeros for unselected experts) and
computes ALL experts, so latency here is NOT representative of sparse execution; only correctness and weight size are.
Experts are int8 (per-output-channel scale, dequantized in-graph) = the 42GiB plan's 8-bit scheme. Inputs are synthetic."""
import json, struct, sys, tempfile, time, urllib.request

import torch
import torch.nn.functional as F

REPO = "https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/main/"
out = sys.argv[1]
layer = int(sys.argv[2]) if len(sys.argv) > 2 else 20
T = int(sys.argv[3]) if len(sys.argv) > 3 else 4
TOPK = 8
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


p = f"model.language_model.layers.{layer}.mlp."
names = dict(gu="experts.gate_up_proj", dn="experts.down_proj", gate="gate.weight", sg="shared_expert.gate_proj.weight",
             su="shared_expert.up_proj.weight", sd="shared_expert.down_proj.weight", seg="shared_expert_gate.weight")
W = {k: fetch(p + v) for k, v in names.items()}
print({k: list(v.shape) for k, v in W.items()}, flush=True)
E, H = W["gate"].shape


def route(x):
    probs = F.softmax(x.float() @ W["gate"].float().t(), dim=-1)
    v, i = probs.topk(TOPK, -1)
    v = v / v.sum(-1, keepdim=True)   # norm_topk_prob assumed true (checked against config by caller)
    dense = torch.zeros(x.shape[0], E).scatter_(1, i, v)
    return dense, i


def shared(x, w):
    xf = x.float()
    s = (F.silu(xf @ w["sg"].float().t()) * (xf @ w["su"].float().t())) @ w["sd"].float().t()
    return torch.sigmoid(xf @ w["seg"].float().t()) * s


def reference(x):
    dense, i = route(x)
    y = torch.zeros(x.shape[0], H)
    for t in range(x.shape[0]):
        for e in i[t].tolist():
            g, u = (x[t].float() @ W["gu"][e].float().t()).chunk(2, -1)
            y[t] += dense[t, e] * ((F.silu(g) * u) @ W["dn"][e].float().t())
    return y + shared(x, W)


def q8(w):
    s = w.float().abs().amax(-1, keepdim=True).clamp_min(1e-8) / 127
    return torch.round(w.float() / s).clamp(-127, 127).to(torch.int8), s.squeeze(-1).to(torch.bfloat16)


class Block(torch.nn.Module):
    def __init__(self, int8):
        super().__init__()
        self.int8 = int8
        for k in ("gu", "dn"):
            if int8:
                q, s = q8(W[k]); self.register_buffer("q" + k, q); setattr(self, "s" + k, torch.nn.Parameter(s, requires_grad=False))
            else:
                setattr(self, k, torch.nn.Parameter(W[k].clone(), requires_grad=False))
        for k in ("sg", "su", "sd", "seg"):
            setattr(self, k, torch.nn.Parameter(W[k].clone(), requires_grad=False))

    def forward(self, x, dense):                       # x [T,H] bf16, dense [T,E] bf16
        gu = self.qgu.to(torch.bfloat16) * self.sgu[..., None] if self.int8 else self.gu
        dn = self.qdn.to(torch.bfloat16) * self.sdn[..., None] if self.int8 else self.dn
        g, u = torch.einsum("th,efh->etf", x, gu).chunk(2, -1)            # [E,T,I]
        o = torch.einsum("eti,ehi->eth", F.silu(g) * u, dn)               # [E,T,H]
        y = torch.einsum("te,eth->th", dense, o)
        s = (F.silu(x @ self.sg.t()) * (x @ self.su.t())) @ self.sd.t()
        return y + torch.sigmoid(x @ self.seg.t()) * s


x = torch.randn(T, H)
ref = reference(x)
dense, sel = route(x)
rel = lambda a, b: ((a - b).pow(2).sum() / b.pow(2).sum()).sqrt().item()
res = dict(layer=layer, tokens=T, experts=E, note="synthetic inputs, real weights, dense-over-all-experts on NPU", npu={})
sys.path.insert(0, "/root/dongjin/fastbench")
import furiosa.torch as ft
from tplmachine.direct_runtime import prepare_model, _restore_runnable

xb, db = x.to(torch.bfloat16), dense.to(torch.bfloat16)
for kind in ("int8w", "bf16"):
    try:
        m = Block(kind == "int8w").eval()
        t0 = time.time()
        with prepare_model(m, (xb, db), artifact_root=tempfile.mkdtemp(dir="/root/dongjin/fastbench")) as dm:
            comp = time.time() - t0
            parts = dm.export_parts()
            prog = ft.Runnable(_restore_runnable(parts["runnable"])).to("furiosa:0")
            args = [v.to("furiosa:0") for v in parts["runtime_args"]]
            ins = iter([xb, db])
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
        res["npu"][kind] = dict(compile_s=round(comp), latency_s=ts[len(ts) // 2], rel_err_vs_cpu_fp32=rel(y, ref),
                                weight_bytes=sum(v.numel() * v.element_size() for v in parts["runtime_args"]) - xb.numel() * 2 - db.numel() * 2)
    except Exception as ex:
        res["npu"][kind] = dict(error=f"{type(ex).__name__}: {str(ex)[-400:]}")
    print(kind, json.dumps(res["npu"][kind]), flush=True)
    json.dump(res, open(out, "w"), indent=1)
