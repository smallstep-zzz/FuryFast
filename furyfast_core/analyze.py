"""Static analysis. Every finding says whether it is proven (exact arithmetic) or estimated (model)."""
from .ir import load, nbytes, IRError


def analyze(src, hw):
    try:
        prog, tensors = load(src)
    except IRError as e:
        return [dict(area="correctness", severity="error", basis="proven", message=str(e))]
    out, req = [], prog.get("requirements", {})
    total = sum(nbytes(s, d) for s, d in tensors.values())
    limit = req.get("performance", {}).get("max_memory_bytes")
    if limit and total > limit:
        out.append(dict(area="memory", severity="error", basis="proven",
                        message=f"all tensors need {total} B > limit {limit} B"))
    ridge = hw["peak_flops"]["fp32"] / hw["hbm_bytes_per_s"]
    for op in prog["program"]["operations"]:
        if op["op"] == "matmul":
            (m, k), _ = tensors[op["inputs"][0]]
            n = tensors[op["inputs"][1]][0][1]
            ai = 2 * m * n * k / ((m * k + k * n + m * n) * 4)
            if ai < ridge:
                out.append(dict(area="compute", severity="high", basis="estimated", node=op["id"],
                                message=f"arithmetic intensity {ai:.1f} < ridge {ridge:.1f} FLOP/B: memory bound"))
        else:
            out.append(dict(area="scheduling", severity="info", basis="estimated", node=op["id"],
                            message=f"{op['op']} is memory bound; fuse into the producer"))
    tol = req.get("accuracy", {}).get("max_relative_error")
    if tol is not None and tol >= 1e-3 and any(d == "fp32" for _, d in tensors.values()):
        out.append(dict(area="precision", severity="research", basis="estimated",
                        message=f"tolerance {tol} may allow bf16 with fp32 accumulation; verify on hardware"))
    return out
