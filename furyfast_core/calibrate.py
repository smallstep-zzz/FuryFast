"""Matmul prediction: (1) structure computed from hardware limits (tiles, padding, local memory, traffic) for display,
(2) latency fitted on a ledger of earlier NPU measurements: us = a + b*GFLOP + c*MB (+ d*kcycles when the compiler's
estimated cycles are known for both the ledger row and the op). The interval is the 10th..90th percentile of
leave-one-out error ratios on the ledger. Nothing here is a measurement of the current model."""
from math import ceil

from .ir import DTYPE_BYTES
from .optimize import PRECISIONS, mm_dims

# bytes per weight element and per activation/output element of what actually sits in HBM; int8w keeps bf16 activations
WBYTES = {"fp32": 4, "bf16": 2, "bf16_acc32": 2, "int8w": 1}
ABYTES = {"fp32": 4, "bf16": 2, "bf16_acc32": 2, "int8w": 2}
PAD_BAD = 0.10      # padding waste above this is its own regime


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

MIN_QUALITY = 0.7   # share of leave-one-out predictions within 0.5x..1.5x of the measurement; below this the fit is not offered
MIN_ROWS = 8        # below this a fit is not trustworthy; callers keep the roofline prediction


def valid(r):
    return all(isinstance(r.get(x), int) and r[x] > 0 for x in "mkn") and isinstance(r.get("latency_s"), (int, float)) \
        and r["latency_s"] > 0 and r.get("precision", "fp32") in WBYTES


def _feat(m, k, n, prec, cycles=None):
    f = [1.0, 2 * m * n * k / 1e9, (k * n * WBYTES[prec] + (m * k + m * n) * ABYTES[prec]) / 1e6]
    return f + [cycles / 1e3] if cycles is not None else f


def _solve(X, y, ridge=1e-6):
    """Least squares by normal equations + Gaussian elimination (stdlib only; <= 4 unknowns)."""
    p = len(X[0])
    A = [[sum(r[i] * r[j] for r in X) + (ridge if i == j else 0) for j in range(p)] + [sum(r[i] * v for r, v in zip(X, y))] for i in range(p)]
    for c in range(p):
        piv = max(range(c, p), key=lambda r: abs(A[r][c]))
        A[c], A[piv] = A[piv], A[c]
        for r in range(p):
            if r != c:
                f = A[r][c] / A[c][c]
                A[r] = [a - f * b for a, b in zip(A[r], A[c])]
    return [A[i][p] / A[i][i] for i in range(p)]


def _rows(ledger, with_cycles, prec=None):
    return [(_feat(r["m"], r["k"], r["n"], r.get("precision", "fp32"), r["cycles"] if with_cycles else None), r["latency_s"] * 1e6)
            for r in ledger if valid(r) and (prec is None or r.get("precision", "fp32") == prec) and (not with_cycles or isinstance(r.get("cycles"), (int, float)))]


def fit(ledger, cycles=False, prec=None):
    """Coefficients plus the interval factors (q10, q90 of measured/predicted on leave-one-out), or None if too few rows."""
    rows = _rows(ledger or [], cycles, prec)
    if len(rows) < MIN_ROWS:
        return None
    ratios = []
    for i, (x, y) in enumerate(rows):
        rest = rows[:i] + rows[i + 1:]
        w = _solve([a for a, _ in rest], [b for _, b in rest])
        pred = sum(a * b for a, b in zip(x, w))
        if pred > 0:
            ratios.append(y / pred)
    ratios.sort()
    good = sum(0.5 <= r <= 1.5 for r in ratios) / len(ratios)
    if good < MIN_QUALITY:
        return None
    q = lambda t: ratios[min(len(ratios) - 1, int(t * len(ratios)))]
    return dict(w=_solve([a for a, _ in rows], [b for _, b in rows]), n=len(rows), cycles=cycles, q=(q(0.1), q(0.9)), loo_median=ratios[len(ratios) // 2], quality=good)


def predict(op, T, strat, hw, ledger, cycles=None):
    """(mid, lo, hi, info) seconds for one matmul, or None when the ledger is too small."""
    m, k, n = mm_dims(op, T)
    p = strat["precision"]   # a fit never crosses precisions: bf16 timings say nothing about fp32
    strat = dict(strat, precision="bf16") if p == "int8w" else strat   # structure/roofline are defined for bf16; the fit itself is per precision
    use = cycles is not None and fit(ledger, True, p)
    f = use or fit(ledger, False, p)
    if not f:
        return None
    x = _feat(m, k, n, strat["precision"], cycles if use else None)
    mid = max(sum(a * b for a, b in zip(x, f["w"])), 1.0) / 1e6   # never below 1us: a fit can go negative far outside its data
    lo, hi = mid * f["q"][0], mid * f["q"][1]
    return dict(mid=mid, lo=lo, hi=hi, info=dict(model="cycles+flops+bytes" if use else "flops+bytes", rows=f["n"], factor=list(f["q"]),
                                                 regime=structure(op, T, strat, hw)["regime"]))


def why(ledger, prec, cycles=False):
    """Plain reason for an absent prediction, shown instead of silently falling back."""
    rows = _rows(ledger or [], cycles, prec)
    if len(rows) < MIN_ROWS:
        return f"{prec} 실측 {len(rows)}건(8건 미만)"
    return f"{prec} 실측 {len(rows)}건이 있지만 크기만으로는 예측이 맞지 않아 예측을 내지 않음(점 하나씩 빼고 예측한 값이 0.5~1.5배 안에 든 비율 {MIN_QUALITY:.0%} 미만)"
