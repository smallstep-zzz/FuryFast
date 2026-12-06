"""Does FuryNo5's native planner (TCL rules) accept each Qwen4 program? Preflight only, random weights with the real shapes.
usage: qwen4_fxb_probe.py OUT.json [class ...]   classes: lin full moe8 moe16 head"""
import json, os, sys, tempfile, traceback
sys.argv, args = sys.argv[:1], sys.argv[1:]
import torch
sys.path.insert(0, "/root/dongjin/fastbench")
import qwen4_port as P  # noqa
from tplmachine.execution_plan import export_model
bf = torch.bfloat16
r = lambda *s: (torch.randn(*s) * 0.02).to(bf)
hcw = dict(hn=r(8192), hd=r(256, 8192), hu=r(8192, 256), hb=r(4, 8192))
z = lambda *s: torch.zeros(*s, dtype=bf)
h0 = z(1, 8192)
import qwen4_native as N
def mk(W): return {k: v for k, v in W.items()}
cw = dict(qkv=r(8192, 2048), z=r(4096, 2048), o=r(2048, 4096), a=r(32, 2048), b=r(32, 2048), A=r(32), dt=r(32), cw=r(8192, 1, 4), nw=r(128))
fw = dict(q=r(8192, 2048), k=r(512, 2048), v=r(512, 2048), o=r(2048, 4096), qn=r(256), kn=r(256))
ew = dict(gu=r(256, 1024, 2048), dn=r(256, 2048, 512), sg=r(512, 2048), su=r(512, 2048), sd=r(2048, 512), seg=r(1, 2048))
cases = {
 "lin": lambda: (N.NLin(cw, hcw), (h0, z(3, 8192), z(32, 128, 128)), dict(state_inputs={1: "lin.cst", 2: "lin.S"}, state_updates={"lin.cst": 1, "lin.S": 2})),
 "full": lambda: (N.NFull(fw, hcw), (h0, z(2, 128, 256), z(2, 128, 256), z(128, 1), z(128, 1) + 1, z(1, 128), z(1, 64), z(1, 64)), dict(state_inputs={1: "full.K", 2: "full.V"}, state_updates={"full.K": 1, "full.V": 2})),
 "router": lambda: (N.NRouter(dict(gate=r(256, 2048)), hcw), (h0,), {}),
 "experts": lambda: (N.NExperts(ew), (h0, z(1, 2048), z(1, 4), z(1, 256)), {}),
 "head": lambda: (N.NHead(dict(lm=r(248320, 2048), hn=r(8192), hd=r(256, 8192), hu=r(8192, 256))), (h0,), {}),
}
res = {}
for name in (args[1:] or cases):
    try:
        m, ex, opt = cases[name]()
        out = tempfile.mkdtemp(dir="/root/dongjin/fastbench/art") + "/x.fxb"
        res[name] = export_model(m.eval(), ex, out, preflight_only=True, **opt)
        res[name] = {k: (v if isinstance(v, (int, float, str, bool, type(None))) else str(v)[:300]) for k, v in (res[name] or {}).items()} if isinstance(res[name], dict) else str(res[name])[:500]
    except Exception as e:
        res[name] = dict(error=f"{type(e).__name__}: {str(e)[-700:]}")
    print(name, json.dumps(res[name])[:900], flush=True)
json.dump(res, open(args[0], "w"), indent=1)
