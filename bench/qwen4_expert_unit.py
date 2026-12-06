"""Quantize ONE real Qwen4-35B-A3B MoE layer (256 experts) in memory and measure the error; run one expert on the NPU.
Reads only the two expert tensors of one layer from the public repo by HTTP range (about 1.6 GB, kept in RAM, never written to disk).
usage: qwen4_expert_unit.py OUT.json [layer=20] [experts_on_npu=1] [--no-npu]
Inputs are SYNTHETIC (random normal hidden states); weights are real. Errors are relative to the bf16 weights/outputs."""
import json, struct, sys, time, urllib.request

import torch

REPO = "https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/main/"
out = sys.argv[1]
layer = int(sys.argv[2]) if len(sys.argv) > 2 and not sys.argv[2].startswith("--") else 20
n_npu = int(sys.argv[3]) if len(sys.argv) > 3 and not sys.argv[3].startswith("--") else 1
torch.manual_seed(0)
torch.set_num_threads(4)


def get(url, rng):
    return urllib.request.urlopen(urllib.request.Request(url, headers={"Range": rng}), timeout=600).read()


def fetch(names):
    idx = json.loads(urllib.request.urlopen(REPO + "model.safetensors.index.json", timeout=60).read())["weight_map"]
    res = {}
    for name in names:
        shard = idx[name]
        n = struct.unpack("<Q", get(REPO + shard, "bytes=0-7"))[0]
        h = json.loads(get(REPO + shard, f"bytes=8-{7 + n}"))[name]
        a, b = h["data_offsets"]
        t0 = time.time()
        raw = get(REPO + shard, f"bytes={8 + n + a}-{8 + n + b - 1}")
        res[name] = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).reshape(h["shape"])
        print(f"fetched {name} {h['shape']} {len(raw) / 2**20:.0f} MiB in {time.time() - t0:.0f}s", flush=True)
    return res


FP4 = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6])


def quant_int8(w):
    """Per-output-channel symmetric int8 over the input dim: w [..., out, in]."""
    s = w.abs().amax(-1, keepdim=True).clamp_min(1e-8) / 127
    return torch.round(w / s).clamp(-127, 127).to(torch.int8), s


def deq_int8(q, s):
    return q.float() * s


def quant_mxfp4(w, block=32):
    """OCP MXFP4: blocks of 32 along the input dim share a power-of-two scale; elements are e2m1 values. Returns the dequantized tensor."""
    sh = w.shape
    x = w.float().reshape(*sh[:-1], sh[-1] // block, block)
    amax = x.abs().amax(-1, keepdim=True).clamp_min(1e-30)
    scale = torch.exp2(torch.floor(torch.log2(amax)) - 2)             # emax of e2m1 is 2
    y = (x / scale).abs()
    idx = (y.unsqueeze(-1) - FP4).abs().argmin(-1)
    deq = FP4[idx] * torch.sign(x) * scale
    return deq.reshape(sh)


def rel(a, b):
    return ((a - b).pow(2).sum() / b.pow(2).sum()).sqrt().item()


def ffn(x, gu, dn):
    g, u = (x @ gu.t()).chunk(2, -1)
    return (torch.nn.functional.silu(g) * u) @ dn.t()


p = f"model.language_model.layers.{layer}.mlp.experts."
W = fetch([p + "gate_up_proj", p + "down_proj"])
GU, DN = W[p + "gate_up_proj"], W[p + "down_proj"]              # [E,1024,2048] [E,2048,512] bf16
E = GU.shape[0]
res = dict(layer=layer, experts=E, note="synthetic inputs, real weights", scheme={})
x = torch.randn(16, 2048)                                       # hidden state stand-in
ref = [ffn(x, GU[e].float(), DN[e].float()) for e in range(E)]
for name, fn in (("int8w", lambda w: deq_int8(*quant_int8(w.float()))), ("mxfp4", lambda w: quant_mxfp4(w))):
    t0 = time.time()
    wr, orr = [], []
    for e in range(E):
        gu, dn = fn(GU[e]), fn(DN[e])
        wr.append((rel(gu, GU[e].float()) + rel(dn, DN[e].float())) / 2)
        orr.append(rel(ffn(x, gu, dn), ref[e]))
    t = torch.tensor
    res["scheme"][name] = dict(weight_rel_err=dict(mean=t(wr).mean().item(), max=t(wr).max().item()),
                               expert_output_rel_err=dict(mean=t(orr).mean().item(), max=t(orr).max().item(), p90=t(orr).quantile(.9).item()),
                               seconds=round(time.time() - t0, 1))
    print(name, json.dumps(res["scheme"][name]), flush=True)

if "--no-npu" not in sys.argv:
    sys.path.insert(0, "/root/dongjin/fastbench")
    import tempfile
    import furiosa.torch as ft
    from tplmachine.direct_runtime import prepare_model, _restore_runnable

    class Expert(torch.nn.Module):
        def __init__(self, gu, dn, int8):
            super().__init__()
            self.int8 = int8
            if int8:
                qg, sg = quant_int8(gu.float()); qd, sd = quant_int8(dn.float())
                self.register_buffer("qg", qg); self.register_buffer("qd", qd)
                self.sg = torch.nn.Parameter(sg.squeeze(-1).to(torch.bfloat16), requires_grad=False)
                self.sd = torch.nn.Parameter(sd.squeeze(-1).to(torch.bfloat16), requires_grad=False)
            else:
                self.gu = torch.nn.Parameter(gu.clone(), requires_grad=False)
                self.dn = torch.nn.Parameter(dn.clone(), requires_grad=False)

        def forward(self, x):
            gu = self.qg.to(torch.bfloat16) * self.sg[:, None] if self.int8 else self.gu
            dn = self.qd.to(torch.bfloat16) * self.sd[:, None] if self.int8 else self.dn
            g, u = (x @ gu.t()).chunk(2, -1)
            return (torch.nn.functional.silu(g) * u) @ dn.t()

    xb = x.to(torch.bfloat16)
    res["npu"] = []
    for e in range(n_npu):
        row = dict(expert=e)
        for kind in ("bf16", "int8w"):
            m = Expert(GU[e], DN[e], kind == "int8w").eval()
            try:
                with prepare_model(m, (xb,), artifact_root=tempfile.mkdtemp(dir="/root/dongjin/fastbench")) as dm:
                    parts = dm.export_parts()
                    prog = ft.Runnable(_restore_runnable(parts["runnable"])).to("furiosa:0")
                    args = [v.to("furiosa:0") for v in parts["runtime_args"]]
                    for i, s in enumerate(parts["bindings"]["inputs"]):
                        if s["kind"] == "user_input":
                            args[i] = xb.to("furiosa:0")
                    ts, y = [], None
                    for i in range(54):
                        t0 = time.perf_counter()
                        y = prog(*args)
                        ft.current_stream(torch.device("furiosa:0")).synchronize()
                        if i >= 4:
                            ts.append(time.perf_counter() - t0)
                    y = (y[0] if isinstance(y, (list, tuple)) else y).cpu().float()
                ts.sort()
                row[kind] = dict(latency_s=ts[len(ts) // 2], vs_fp32_cpu_rel_err=rel(y, ref[e]),
                                 weight_bytes=sum(v.numel() * v.element_size() for v in parts["runtime_args"]) - xb.numel() * 2)
            except Exception as ex:
                row[kind] = dict(error=f"{type(ex).__name__}: {str(ex)[-300:]}")
        res["npu"].append(row)
        print("npu", json.dumps(row), flush=True)
json.dump(res, open(out, "w"), indent=1)
print("saved", out)
