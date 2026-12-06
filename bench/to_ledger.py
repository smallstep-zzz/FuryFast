"""Join mmbench jsonl with the compiler tactic plots into ledger rows (latency_s, cycles, tactic factors, compile_s).
usage: python bench/to_ledger.py bench/grid24.jsonl tests/fixtures/rngd > ledger.json"""
import json, sys
from pathlib import Path
from furyfast_core import tactic

rows, root = [json.loads(l) for l in open(sys.argv[1])], Path(sys.argv[2])
out = []
for r in rows:
    if "error" in r:
        continue
    k = (r["m"], r["k"], r["n"])
    p = next(q for q in (root / "plots" / "{}-{}-{}.json".format(*k), root / "plot_{}_{}_{}.json".format(*k)) if q.exists())
    t = tactic.load(p)
    out.append(dict(m=r["m"], k=r["k"], n=r["n"], precision=r["precision"], latency_s=r["latency_s"], cycles=t["cycles"],
                    compile_s=r["compile_s"], first_s=r["first_s"], tactic=dict(flags=t["flags"], factors=t["factors"], pad=t["pad"]),
                    source="mmbench npu1 2026-12-06"))
json.dump(out, sys.stdout, ensure_ascii=False)
