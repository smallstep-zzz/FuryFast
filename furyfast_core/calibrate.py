"""Matmul prediction in two layers: (1) structure computed from hardware limits (tiles, padding, local memory, traffic),
(2) correction learned from a ledger of earlier measurements in the same regime. The spread of those neighbours is the
interval. Nothing here is a measurement of the current model; the ledger holds only what an agent submitted."""
from math import ceil
from statistics import median

from .ir import DTYPE_BYTES
from .optimize import PRECISIONS, mm_dims, op_cost

PAD_BAD = 0.10      # padding waste above this is its own regime
FAR_WIDEN = 0.25    # extra spread when the neighbours are from other regimes


def structure(op, T, strat, hw):
    m, k, n = mm_dims(op, T)
    tm, tn, tk = strat["tile"]
    b = DTYPE_BYTES[PRECISIONS[strat["precision"]][0]]
    tiles = ceil(m / tm) * ceil(n / tn) * ceil(k / tk)
    waste = 1 - (m * n * k) / (ceil(m / tm) * tm * ceil(n / tn) * tn * ceil(k / tk) * tk)
    use = ((tm * tk + tk * tn) * b + tm * tn * 4) / hw["local_mem_bytes"]
    traffic = (m * k * ceil(n / tn) + k * n * ceil(m / tm)) * b + m * n * 4
    minimal = (m * k + k * n) * b + m * n * 4
    ai = 2 * m * n * k / traffic
    ridge = hw["peak_flops"][strat["precision"]] / hw["hbm_bytes_per_s"]
    bound = "compute" if ai >= ridge else "memory"
    regime = f"{bound}/{'pad' if waste > PAD_BAD else 'aligned'}/{'1tile' if tiles == 1 else 'tiled'}"
    return dict(m=m, k=k, n=n, tiles=tiles, pad_waste=waste, local_use=use, reload=traffic / minimal,
                intensity=ai, ridge=ridge, regime=regime,
                drivers=[f"{bound}-bound (연산강도 {ai:.0f} vs 경계 {ridge:.0f} FLOP/B)", f"타일 {tiles}개, 패딩 낭비 {waste:.0%}",
                         f"로컬 메모리 {use:.0%} 사용", f"재적재 트래픽 {traffic / minimal:.1f}배"])


def _record_op(r):
    prec = r.get("precision", "fp32")
    dt = PRECISIONS[prec][0]
    T = {"a": ([r["m"], r["k"]], dt), "b": ([r["k"], r["n"]], dt), "c": ([r["m"], r["n"]], dt)}
    return {"op": "matmul", "inputs": ["a", "b"], "output": "c"}, T, dict(precision=prec, tile=r.get("tile", [64, 64, 64]),
                                                                     double_buffering=r.get("double_buffering", False))


def valid(r):
    return all(isinstance(r.get(x), int) and r[x] > 0 for x in "mkn") and isinstance(r.get("latency_s"), (int, float)) \
        and r["latency_s"] > 0 and r.get("precision", "fp32") in PRECISIONS


def factors(ledger, hw):
    """Per record: measured / model-predicted latency, and the regime it fell in."""
    out = []
    for r in ledger:
        op, T, st = _record_op(r)
        out.append((structure(op, T, st, hw)["regime"], r["latency_s"] / op_cost(op, T, st, hw)[0]))
    return out


def predict(op, T, strat, hw, ledger):
    """Calibrated (mid, lo, hi, info) for one matmul, or None when the ledger is empty."""
    if not ledger:
        return None
    s = structure(op, T, strat, hw)
    base = op_cost(op, T, strat, hw)[0]
    fs = factors(ledger, hw)
    near = [f for g, f in fs if g == s["regime"]]
    far = not near
    use = near or [f for _, f in fs]
    lo, hi = min(use), max(use)
    if far or len(use) == 1:
        lo, hi = lo * (1 - FAR_WIDEN), hi * (1 + FAR_WIDEN)
    return dict(mid=base * median(use), lo=base * lo, hi=base * hi,
                info=dict(regime=s["regime"], neighbours=len(use), same_regime=not far, factor=[lo, median(use), hi]))
