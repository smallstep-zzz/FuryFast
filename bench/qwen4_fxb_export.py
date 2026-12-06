"""Export Qwen4 programs (native TCL route, bf16, random weights with the real shapes) as ONE named-entry fxbX program and validate
them in the same process through ExecutionFXB against the CPU modules. usage: qwen4_fxb_export.py OUTDIR [entries...]
entries: lin0 lin1 full0 router0 head   (default: all)"""
import json, os, sys, time
args = sys.argv[1:]
import torch
sys.path.insert(0, "/root/dongjin/fastbench")
import qwen4_native as N
from tplmachine.execution_program import export_program
bf = torch.bfloat16
g = torch.Generator().manual_seed(0)
r = lambda *s: (torch.randn(*s, generator=g) * 0.02).to(bf)
z = lambda *s: torch.zeros(*s, dtype=bf)
hcw = lambda: dict(hn=r(8192), hd=r(256, 8192), hu=r(8192, 256), hb=r(4, 8192))


class Wrap(torch.nn.Module):
    def __init__(self, name, inner):
        super().__init__(); self.name = name; self.add_module(name, inner)
    def forward(self, *a): return getattr(self, self.name)(*a)


def lin(n): return Wrap(n, N.NLin(dict(qkv=r(8192, 2048), z=r(4096, 2048), o=r(2048, 4096), a=r(32, 2048), b=r(32, 2048), A=r(32), dt=r(32), cw=r(8192, 1, 4), nw=r(128)), hcw()).eval())
def full(n): return Wrap(n, N.NFull(dict(q=r(8192, 2048), k=r(512, 2048), v=r(512, 2048), o=r(2048, 4096), qn=r(256), kn=r(256)), hcw()).eval())
def router(n): return Wrap(n, N.NRouter(dict(gate=r(256, 2048)), hcw()).eval())
def experts(n): return Wrap(n, N.NExperts(dict(gu=r(256, 1024, 2048), dn=r(256, 2048, 512), sg=r(512, 2048), su=r(512, 2048), sd=r(2048, 512), seg=r(1, 2048))).eval())
def experts8(n, E=16): return Wrap(n, N.NExperts8(dict(gu=r(E, 1024, 2048), dn=r(E, 2048, 512), sg=r(512, 2048), su=r(512, 2048), sd=r(2048, 512), seg=r(1, 2048))).eval())
def head(n): return Wrap(n, N.NHead(dict(lm=r(248320, 2048), hn=r(8192), hd=r(256, 8192), hu=r(8192, 256))).eval())
h0 = z(1, 8192)
LMAX = 128
spec = {
 "lin0": (lambda: lin("lin0"), (h0, z(3, 8192), z(32, 128, 128)), dict(state_inputs={1: "lin0.cst", 2: "lin0.S"}, state_updates={"lin0.cst": 1, "lin0.S": 2})),
 "lin1": (lambda: lin("lin1"), (h0, z(3, 8192), z(32, 128, 128)), dict(state_inputs={1: "lin1.cst", 2: "lin1.S"}, state_updates={"lin1.cst": 1, "lin1.S": 2})),
 "full0": (lambda: full("full0"), (h0, z(2, LMAX, 256), z(2, LMAX, 256), z(LMAX, 1), z(LMAX, 1) + 1, z(1, LMAX), z(1, 64), z(1, 64)), dict(state_inputs={1: "full0.K", 2: "full0.V"}, state_updates={"full0.K": 1, "full0.V": 2})),
 "router0": (lambda: router("router0"), (h0,), {}),
 "experts0": (lambda: experts("experts0"), (h0, z(1, 2048), z(1, 4), z(1, 256)), {}),
 "experts8": (lambda: experts8("experts8"), (h0, z(1, 2048), z(1, 4), z(1, 16)), {}),
 "head": (lambda: head("head"), (h0,), {}),
}
def main():
    names = args[1:] or list(spec)
    mods = {n: spec[n][0]() for n in names}
    entries = {n: dict(model=mods[n], example_inputs=spec[n][1], **spec[n][2]) for n in names}
    out = os.path.abspath(args[0]) + "/qwen4-probe.fxbx"
    os.makedirs(args[0], exist_ok=True)
    if os.path.exists(out):
        os.remove(out)
    t0 = time.time()
    res = export_program(entries, out)
    print("export", json.dumps({k: v for k, v in res.items() if k != "package"})[:1200], f"{time.time() - t0:.0f}s", flush=True)

    from fxbex.execution_fxb import ExecutionFXB
    weights = {}
    for n in names:
        weights.update({k: v.detach() for k, v in mods[n].state_dict().items()})
    rel = lambda a, b: ((a.float() - b.float()).pow(2).sum() / b.float().pow(2).sum().clamp_min(1e-30)).sqrt().item()
    report = {}
    x = (torch.randn(4, 1, 8192, generator=g)).to(bf)
    with ExecutionFXB(out, weights=weights, max_request_states=1) as m:
        for n in names:
            errs = []; norms = []
            st = [e for e in spec[n][1][1:]]
            cpu_state = [t.clone() for t in spec[n][1][1:]]
            for t in range(4):
                if n.startswith("lin"):
                    ref = mods[n](x[t], *cpu_state[:2]); got = m.run(n, (x[t],))
                    cpu_state = [ref[1], ref[2]]
                elif n.startswith("full"):
                    oh = z(LMAX, 1); oh[t] = 1; mk = torch.full((1, LMAX), -1e4).to(bf); mk[0, :t + 1] = 0
                    c = torch.cos(torch.arange(64).float() * (t + 1) * 0.01)[None].to(bf); s = torch.sin(torch.arange(64).float() * (t + 1) * 0.01)[None].to(bf)
                    ins = (x[t], oh, 1 - oh, mk, c, s)
                    ref = mods[n](x[t], cpu_state[0], cpu_state[1], oh, 1 - oh, mk, c, s); got = m.run(n, ins)
                    cpu_state = [ref[1], ref[2]]
                elif n.startswith("experts"):
                    xx = torch.randn(1, 2048, generator=g).to(bf); inj = (torch.rand(1, 4, generator=g) * 2).to(bf)
                    NE = 16 if n == 'experts8' else 256; dn = torch.zeros(1, NE); dn[0, torch.randperm(NE, generator=g)[:8]] = 0.125; dn = dn.to(bf)
                    ref = mods[n](x[t], xx, inj, dn); got = m.run(n, (x[t], xx, inj, dn))
                else:
                    ref = mods[n](x[t]); got = m.run(n, (x[t],))
                got = got if isinstance(got, (list, tuple)) else [got]
                ref0 = ref if not isinstance(ref, (list, tuple)) else ref[0]
                errs.append(rel(got[0], ref0)); norms.append(float(ref0.float().norm()))
            report[n] = errs
            print(n, errs, 'ref norms', norms, flush=True)
    json.dump(dict(export={k: v for k, v in res.items() if k != "package"}, rel_err=report), open(args[0] + "/report.json", "w"), indent=1, default=str)



if __name__ == "__main__":
    main()
