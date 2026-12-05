"""Candidate strategies (kept apart from the op definition), predicted cost, Pareto choice.
Predicted and measured numbers live in separate fields and are never mixed."""
from itertools import product
from math import ceil, sqrt

from .ir import load, nbytes, DTYPE_BYTES

# precision -> (storage dtype, relative-error model); shortcut: rough rounding model, replace by measured error
PRECISIONS = {"fp32": ("fp32", lambda k: 6e-8), "bf16_acc32": ("bf16", lambda k: 8e-3),
              "bf16": ("bf16", lambda k: 4e-3 * sqrt(k))}
TILES = [(32, 128, 64), (64, 64, 64), (128, 128, 128)]
BASE = dict(precision="fp32", tile=[64, 64, 64], double_buffering=False)


def mm_dims(op, tensors):
    (m, k), _ = tensors[op["inputs"][0]]
    return m, k, tensors[op["inputs"][1]][0][1]


def compile_risk(op, tensors, strat, hw):
    """'fail' (proven: local memory exceeded), 'pad' (dims not tile multiples), or None."""
    if op["op"] != "matmul":
        return None
    m, k, n = mm_dims(op, tensors)
    tm, tn, tk = strat["tile"]
    b = DTYPE_BYTES[PRECISIONS[strat["precision"]][0]]
    if (tm * tk + tk * tn) * b + tm * tn * 4 > hw["local_mem_bytes"]:
        return "fail"
    return "pad" if m % tm or n % tn or k % tk else None


def ideal_s(op, tensors, strat, hw):
    """Roofline lower bound: compute-bound or one-pass memory traffic, whichever is larger."""
    if op["op"] != "matmul":
        return (len(op["inputs"]) + 1) * nbytes(*tensors[op["output"]]) / hw["hbm_bytes_per_s"]
    m, k, n = mm_dims(op, tensors)
    b = DTYPE_BYTES[PRECISIONS[strat["precision"]][0]]
    return max(2 * m * n * k / hw["peak_flops"][strat["precision"]], ((m * k + k * n) * b + m * n * 4) / hw["hbm_bytes_per_s"])


def op_cost(op, tensors, strat, hw):
    """Predicted (latency_s, rel_error) of one op under a strategy."""
    if op["op"] != "matmul":
        s, d = tensors[op["output"]]
        return (len(op["inputs"]) + 1) * nbytes(s, d) / hw["hbm_bytes_per_s"], 0.0
    m, k, n = mm_dims(op, tensors)
    tm, tn, _ = strat["tile"]
    b = DTYPE_BYTES[PRECISIONS[strat["precision"]][0]]
    traffic = (m * k * ceil(n / tn) + k * n * ceil(m / tm)) * b + m * n * 4
    tc = 2 * m * n * k / hw["peak_flops"][strat["precision"]]
    tmem = traffic / hw["hbm_bytes_per_s"]
    lat = max(tc, tmem) if strat["double_buffering"] else tc + tmem
    return lat, PRECISIONS[strat["precision"]][1](k)


def candidates(src, hw):
    prog, tensors = load(src)
    ops = prog["program"]["operations"]
    out = []
    for prec, tile, dbuf in product(PRECISIONS, TILES, (False, True)):
        strat = dict(precision=prec, tile=list(tile), double_buffering=dbuf)
        costs = [op_cost(o, tensors, strat, hw) for o in ops]
        risks = [compile_risk(o, tensors, strat, hw) for o in ops]
        out.append(dict(id=f"{prec}/t{tile[0]}x{tile[1]}x{tile[2]}/{'db' if dbuf else 'nodb'}",
                        strategy=strat, compile_risk="fail" if "fail" in risks else ("pad" if "pad" in risks else None),
                        predicted=dict(latency_s=sum(c[0] for c in costs), rel_error=max(c[1] for c in costs)), measured=None))
    return out


def _val(c, key):
    # a measurement always wins over the prediction; `verified` says which one was used
    return (c["measured"] or c["predicted"])[key]


def select(cands, tolerance, objective="latency_s"):
    """Pareto front over (latency, error) among candidates within tolerance that compile, then pick by objective."""
    ok = [c for c in cands if _val(c, "rel_error") <= tolerance and c.get("compile_risk") != "fail"]
    front = [c for c in ok if not any(
        _val(o, "latency_s") <= _val(c, "latency_s") and _val(o, "rel_error") <= _val(c, "rel_error")
        and (_val(o, "latency_s"), _val(o, "rel_error")) != (_val(c, "latency_s"), _val(c, "rel_error")) for o in ok)]
    key = "rel_error" if objective == "accuracy" else "latency_s"
    front.sort(key=lambda c: (_val(c, key), c["id"]))
    return [dict(c, verified=c["measured"] is not None) for c in front]
