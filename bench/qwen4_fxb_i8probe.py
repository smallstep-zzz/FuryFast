"""Native planner preflight on tiny building blocks: int8 weight dequant matmul, batched matmul, rsub-free update, slicing, softmax."""
import json, sys, tempfile
sys.argv, args = sys.argv[:1], sys.argv[1:]
import torch
from tplmachine.execution_plan import export_model
bf = torch.bfloat16
class I8(torch.nn.Module):
    def __init__(s):
        super().__init__(); s.register_buffer("q", torch.randint(-100, 100, (256, 512), dtype=torch.int8)); s.s = torch.nn.Parameter(torch.rand(256).to(bf), requires_grad=False)
    def forward(s, x): return x @ (s.q.to(bf) * s.s[:, None]).transpose(0, 1) if False else x @ (s.q.to(bf) * s.s[:, None])[:, :].reshape(256, 512).transpose(0, 1)
class I8b(torch.nn.Module):   # weights stored [in,out] so no transpose is needed
    def __init__(s):
        super().__init__(); s.register_buffer("q", torch.randint(-100, 100, (512, 256), dtype=torch.int8)); s.s = torch.nn.Parameter(torch.rand(1, 256).to(bf), requires_grad=False)
    def forward(s, x): return x @ (s.q.to(bf) * s.s)
class BM(torch.nn.Module):
    def __init__(s):
        super().__init__(); s.w = torch.nn.Parameter(torch.randn(16, 64, 128).to(bf), requires_grad=False)
    def forward(s, x): return torch.matmul(s.w, x.reshape(1, 128, 1).expand(16, 128, 1))
class Misc(torch.nn.Module):
    def __init__(s):
        super().__init__(); s.w = torch.nn.Parameter(torch.randn(512, 512).to(bf), requires_grad=False)
    def forward(s, x, keep):
        y = x @ s.w
        a, b = y[:, :256], y[:, 256:]
        return torch.softmax(a.float(), -1).to(bf) * keep + torch.sigmoid(b)
cases = dict(i8=(I8b, (torch.randn(1, 512).to(bf),)), i8t=(I8, (torch.randn(1, 512).to(bf),)), bmm=(BM, (torch.randn(1, 128).to(bf),)),
             misc=(Misc, (torch.randn(1, 512).to(bf), torch.randn(1, 256).to(bf))))
res = {}
for name in (args[1:] or cases):
    cls, ex = cases[name]
    try:
        r = export_model(cls().eval(), ex, tempfile.mkdtemp(dir="/root/dongjin/fastbench/art") + "/x.fxb", preflight_only=True)
        res[name] = "ok"
    except Exception as e:
        res[name] = f"{type(e).__name__}: {str(e)[:1500]}"
    print(name, res[name], flush=True)
