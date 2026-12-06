"""Which sub-op of the GatedDeltaNet breaks the compiler ('memory explosion')? Compile each piece alone with random data."""
import json, sys, tempfile, torch, torch.nn.functional as F
sys.path.insert(0, "/root/dongjin/fastbench")
from tplmachine.direct_runtime import prepare_model
T, NV, NK, KD, VD, C = 4, 32, 16, 128, 128, 8192
bf = torch.bfloat16
class M(torch.nn.Module):
    """first arg is the runtime input, the rest are resident parameters (the way the real port holds weights)"""
    def __init__(s, f, rest):
        super().__init__(); s.f = f; s.p = torch.nn.ParameterList([torch.nn.Parameter(t, requires_grad=False) for t in rest])
    def forward(s, x): return s.f(x, *s.p)
def conv(mq, cw):
    xp = F.pad(mq, (3, 0)); return F.silu(sum(cw[:, k:k + 1] * xp[:, k:k + T] for k in range(4)))
def rec_bmm(q, k, v, g, beta):
    S = torch.zeros(NV, KD, VD, dtype=bf); o = []
    for t in range(T):
        S = S * g[t].exp()[:, None, None]
        kv = torch.bmm(k[t][:, None, :], S).squeeze(1)
        S = S + k[t][:, :, None] * ((v[t] - kv) * beta[t][:, None])[:, None, :]
        o.append(torch.bmm(q[t][:, None, :], S).squeeze(1))
    return torch.stack(o)
def rec_one(q, k, v, g, beta):   # a single step, no loop
    S = torch.zeros(NV, KD, VD, dtype=bf) * g[0].exp()[:, None, None]
    kv = torch.bmm(k[0][:, None, :], S).squeeze(1)
    S = S + k[0][:, :, None] * ((v[0] - kv) * beta[0][:, None])[:, None, :]
    return torch.bmm(q[0][:, None, :], S).squeeze(1)
def gnorm(o, z, w):
    o = o * torch.rsqrt(o.float().pow(2).mean(-1, keepdim=True) + 1e-6).to(bf) * w
    return o * F.silu(z)
def inject(y, h, inj):
    return h + (y.unsqueeze(-2) * inj.unsqueeze(-1)).flatten(-2)
r = lambda *s: torch.randn(*s).to(bf)
cases = dict(conv=(conv, (r(C, T), r(C, 4))), rec_one=(rec_one, (r(T, NV, KD), r(T, NV, KD), r(T, NV, VD), r(T, NV), r(T, NV))),
             rec_bmm=(rec_bmm, (r(T, NV, KD), r(T, NV, KD), r(T, NV, VD), r(T, NV), r(T, NV))),
             gnorm=(gnorm, (r(T, NV, VD), r(T, NV, VD), r(VD))), inject=(inject, (r(T, 2048), r(T, 8192), r(T, 4))))
res = {}
for name in (sys.argv[1:] or cases):
    f, a = cases[name]
    try:
        with prepare_model(M(f, a[1:]).eval(), a[:1], artifact_root=tempfile.mkdtemp(dir="/root/dongjin/fastbench")):
            res[name] = "ok"
    except Exception as e:
        res[name] = f"{type(e).__name__}: {str(e)[-260:]}"
    print(name, res[name].replace("\n", " "), flush=True)
