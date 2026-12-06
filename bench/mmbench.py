"""bf16 matmul (m,k,n) NPU latency. Scope: compiled Runnable on device with inputs already resident; synchronized.
First call and WARM calls excluded. usage: mmbench.py OUT.jsonl REPEATS m,k,n[,dtype] ...   dtype: bf16 (default), fp32, fp16, int8w (weight-only, dequantized in the graph)"""
import json, os, statistics, subprocess, sys, tempfile, time
import torch
import furiosa.torch as ft
from tplmachine.direct_runtime import prepare_model, _restore_runnable

class IntW8(torch.nn.Module):
    """Weight-only int8: int8 weights + per-column bf16 scale, dequantized inside the graph on every call (activations stay bf16)."""
    def __init__(self, k, n):
        super().__init__()
        self.register_buffer("w", torch.randint(-127, 128, (n, k), dtype=torch.int8))
        self.scale = torch.nn.Parameter(torch.full((n,), 0.01, dtype=torch.bfloat16), requires_grad=False)

    def forward(self, x):
        return x @ (self.w.to(torch.bfloat16) * self.scale[:, None]).t()


out, reps, WARM = sys.argv[1], int(sys.argv[2]), 3
dev = "furiosa:0"
for spec in sys.argv[3:]:
    parts = spec.split(",")
    m, k, n = map(int, parts[:3])
    prec = parts[3] if len(parts) > 3 else "bf16"
    dt = dict(bf16=torch.bfloat16, fp32=torch.float32, fp16=torch.float16, int8w=torch.bfloat16)[prec]
    lin = (IntW8(k, n) if prec == "int8w" else torch.nn.Linear(k, n, bias=False).to(dt)).eval()
    x = torch.randn(m, k).to(dt)
    rec = dict(m=m, k=k, n=n, precision=prec, source="mmbench pilot 2026-12-06",
               visible_chips=os.environ.get("FURIOSA_VISIBLE_CHIPS"), sdk=ft.__name__)
    try:
        t = time.perf_counter()
        with prepare_model(lin, (x,), artifact_root=tempfile.mkdtemp(prefix="mm_", dir="/root/dongjin/fastbench")) as dm:
            rec["compile_s"] = round(time.perf_counter() - t, 2)
            parts = dm.export_parts()
            prog = ft.Runnable(_restore_runnable(parts["runnable"])).to(dev)
            args = [v.to(dev) for v in parts["runtime_args"]]
            times = []
            for i in range(reps + WARM + 1):
                t = time.perf_counter()
                r = prog(*args)
                ft.current_stream(torch.device(dev)).synchronize()
                dt = time.perf_counter() - t
                if i == 0: rec["first_s"] = dt
                elif i > WARM: times.append(dt)
        times.sort()
        rec.update(latency_s=statistics.median(times), min_s=times[0], max_s=times[-1], calls=len(times))
    except Exception as e:
        rec.update(error=f"{type(e).__name__}: {str(e)[:300]}")
    open(out, "a").write(json.dumps(rec) + "\n")
    print(json.dumps(rec), flush=True)
