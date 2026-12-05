"""bf16 matmul (m,k,n) NPU latency. Scope: compiled Runnable on device with inputs already resident; synchronized.
First call and WARM calls excluded. usage: mmbench.py OUT.jsonl REPEATS m,k,n [m,k,n ...]"""
import json, os, statistics, subprocess, sys, tempfile, time
import torch
import furiosa.torch as ft
from tplmachine.direct_runtime import prepare_model, _restore_runnable

out, reps, WARM = sys.argv[1], int(sys.argv[2]), 3
dev = "furiosa:0"
for spec in sys.argv[3:]:
    m, k, n = map(int, spec.split(","))
    lin = torch.nn.Linear(k, n, bias=False).to(torch.bfloat16).eval()
    x = torch.randn(m, k).to(torch.bfloat16)
    rec = dict(m=m, k=k, n=n, precision="bf16", source="mmbench pilot 2026-12-06",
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
