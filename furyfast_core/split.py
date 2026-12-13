"""Split plan: which large layers to compute in pieces, decided here and applied by FuryNo5.

FuryFast does not split anything itself. It records the shapes of the layers the compiler finds
hardest when they are large (attention, linear, matmul, einsum, conv2d), estimates how much one piece
leaves the compiler to schedule, and writes a plan: `furyfast.split-plan.v1`. FuryNo5 reads the plan at
capture time and rewrites each matching call into row chunks, all exact:

- scaled_dot_product_attention: query chunks (softmax runs per query row; every chunk uses all keys,
  values and its own mask rows), scored by heads x queries x keys in fp32 (twice with a full mask).
- linear / matmul: chunks of the left operand's rows (dim -2), each against the whole weight / right
  operand, scored by the rows' input plus output in fp32.
- einsum (two operands, explicit output): chunks of the output's second-to-last index (or the nearest
  one before it) that only one operand carries, sliced from that operand, scored by both operands plus the output in fp32.
- conv2d: chunks of output rows (height); each chunk reads its input rows plus the kernel's overlap,
  scored by those input rows plus the output rows in fp32.

    calls = record_layers(model, *inputs)              # meta tensors are enough: only shapes matter
    plan = split_plan(calls, budget_bytes=1 << 30)
    json.dump(plan, open('split_plan.json', 'w'))      # -> build_whole(..., split_plan='split_plan.json')
"""
import json
from contextlib import ExitStack, contextmanager
from math import prod

SCHEMA = "furyfast.split-plan.v1"
FP32 = 4   # scores and accumulators are scheduled in fp32 whatever the input dtype
# shortcut: 1 GiB per chunk is a guess, not calibrated against compiler memory; tune once compile peaks per chunk size are measured
DEFAULT_BUDGET = 1 << 30
SDPA = "scaled_dot_product_attention"
# op -> the names of its two shaped operands, as written in a rule
OPERANDS = {SDPA: ("q_shape", "k_shape"), "linear": ("x_shape", "w_shape"), "matmul": ("a_shape", "b_shape"),
            "einsum": ("a_shape", "b_shape"), "conv2d": ("x_shape", "w_shape")}
# op -> the other fields that tell two calls with the same shapes apart
EXTRA = {"einsum": ("equation",), "conv2d": ("stride", "padding", "dilation", "groups")}


@contextmanager
def _patched(owner, name, wrap):
    original = getattr(owner, name)
    setattr(owner, name, wrap(original))
    try:
        yield
    finally:
        setattr(owner, name, original)


def _shape(t):
    return list(t.shape)


def _pair(v):
    return list(v) * (2 // len(v)) if isinstance(v, (list, tuple)) else [v, v]


@contextmanager
def watch_layers(seen):
    """Record every attention, linear, matmul, two-operand einsum and conv2d call made inside the block."""
    import torch
    import torch.nn.functional as F

    def dt(t):
        return str(t.dtype).removeprefix("torch.")

    def sdpa(original):
        def watched(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, **kw):   # callers pass these by name
            seen.append(dict(op=SDPA, q_shape=_shape(query), k_shape=_shape(key), dtype=dt(query),
                             mask_shape=None if attn_mask is None else _shape(attn_mask),
                             is_causal=bool(is_causal), dropout_p=float(dropout_p)))
            return original(query, key, value, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, **kw)
        return watched

    def linear(original):
        def watched(x, w, b=None):
            seen.append(dict(op="linear", x_shape=_shape(x), w_shape=_shape(w), dtype=dt(x)))
            return original(x, w, b)
        return watched

    def matmul(original):
        def watched(a, b, *rest):
            seen.append(dict(op="matmul", a_shape=_shape(a), b_shape=_shape(b), dtype=dt(a)))
            return original(a, b, *rest)
        return watched

    def einsum(original):
        def watched(equation, *operands):
            ops = tuple(operands[0]) if len(operands) == 1 and isinstance(operands[0], (list, tuple)) else operands
            if len(ops) == 2 and all(torch.is_tensor(t) for t in ops):
                seen.append(dict(op="einsum", equation=equation.replace(" ", ""), a_shape=_shape(ops[0]),
                                 b_shape=_shape(ops[1]), dtype=dt(ops[0])))
            return original(equation, *operands)
        return watched

    def conv2d(original):
        def watched(x, w, b=None, stride=1, padding=0, dilation=1, groups=1):
            seen.append(dict(op="conv2d", x_shape=_shape(x), w_shape=_shape(w), dtype=dt(x), stride=_pair(stride),
                             padding=padding if isinstance(padding, str) else _pair(padding),
                             dilation=_pair(dilation), groups=int(groups)))
            return original(x, w, b, stride, padding, dilation, groups)
        return watched

    with ExitStack() as stack:
        stack.enter_context(_patched(F, "scaled_dot_product_attention", sdpa))
        stack.enter_context(_patched(F, "linear", linear))
        stack.enter_context(_patched(torch, "matmul", matmul))
        stack.enter_context(_patched(torch.Tensor, "__matmul__", matmul))
        stack.enter_context(_patched(torch, "einsum", einsum))
        stack.enter_context(_patched(F, "conv2d", conv2d))
        yield


def record_layers(model, *inputs):
    """Run `model(*inputs)` once and return the shapes of every call `watch_layers` sees."""
    import torch
    seen = []
    with watch_layers(seen), torch.no_grad():
        model(*inputs)
    return seen


def record_attention(model, *inputs):
    return [c for c in record_layers(model, *inputs) if c["op"] == SDPA]


def _frozen(v):
    return tuple(_frozen(x) for x in v) if isinstance(v, list) else v


def call_key(call):
    """Calls with the same key share one rule: op, operand shapes, and the op's other fields."""
    op = call.get("op", SDPA)
    return (op,) + tuple(_frozen(call[n]) for n in OPERANDS[op] + EXTRA.get(op, ()))


def _einsum_rows(call):
    """(operand index, operand axis, output axis) of the index split for einsum, or a reason it cannot be."""
    eq = call["equation"]
    if "->" not in eq or "." in eq:
        return "needs an explicit output without ..."
    ins, out = eq.split("->")
    ins = ins.split(",")
    if len(ins) != 2 or len(out) < 2:
        return "needs two operands and a 2-D output"
    for at in range(len(out) - 2, -1, -1):   # the output's second-to-last index, else the nearest one before it
        has = [i for i, s in enumerate(ins) if out[at] in s]
        if len(has) == 1 and ins[has[0]].count(out[at]) == 1:
            return has[0], ins[has[0]].index(out[at]), at
    return "no output index is in exactly one operand"


def _conv_out(call):
    """Output height and width of a conv2d call (numeric padding)."""
    (*_, h, w), (_, _, kh, kw) = call["x_shape"], call["w_shape"]
    (sh, sw), (ph, pw), (dh, dw) = call["stride"], call["padding"], call["dilation"]
    return (h + 2 * ph - dh * (kh - 1) - 1) // sh + 1, (w + 2 * pw - dw * (kw - 1) - 1) // sw + 1


def rows(call):
    """How many rows the split axis has (chunks must divide it)."""
    op = call.get("op", SDPA)
    if op == "einsum":
        where = _einsum_rows(call)
        return call[("a_shape", "b_shape")[where[0]]][where[1]] if isinstance(where, tuple) else 1
    if op == "conv2d":
        return _conv_out(call)[0] if not isinstance(call["padding"], str) else 1
    return call[OPERANDS[op][0]][-2]


def chunk_bytes(call, chunks=1):
    """What one row chunk leaves the compiler to schedule, in bytes (see the module docstring)."""
    op = call.get("op", SDPA)
    if op == SDPA:
        *batch, nq, _ = call["q_shape"]
        nk = call["k_shape"][-2]
        one = prod(batch) * -(-nq // chunks) * nk * FP32
        full_mask = call.get("mask_shape") and call["mask_shape"][-2:] == [nq, nk]
        return one * (2 if full_mask else 1)
    if op == "einsum":
        ins, out = call["equation"].split("->") if "->" in call["equation"] else (call["equation"], "")
        size = {}
        for s, shape in zip(ins.split(","), (call["a_shape"], call["b_shape"])):
            size.update(zip(s, shape))
        where = _einsum_rows(call)
        if isinstance(where, tuple):
            letter = out[where[2]]
            size[letter] = -(-size[letter] // chunks)
        terms = list(ins.split(",")) + [out]
        return sum(prod(size.get(c, 1) for c in t) for t in terms) * FP32
    if op == "conv2d":
        n_c_hw = call["x_shape"]
        (*lead, c, h, w), (o, _, kh, _) = n_c_hw, call["w_shape"]
        if isinstance(call["padding"], str):
            return prod(lead) * (c * h * w) * FP32
        ho, wo = _conv_out(call)
        out_rows = -(-ho // chunks)
        in_rows = min(h + 2 * call["padding"][0], (out_rows - 1) * call["stride"][0] + call["dilation"][0] * (kh - 1) + 1)
        return prod(lead) * (c * in_rows * (w + 2 * call["padding"][1]) + o * out_rows * wo) * FP32
    left, right = (call[k] for k in OPERANDS[op])
    *batch, m, k = left
    n = right[0] if op == "linear" else right[-1]
    return prod(batch) * -(-m // chunks) * (k + n) * FP32


score_bytes = chunk_bytes   # the attention-only name of the first version


def _splittable(call):
    op = call.get("op", SDPA)
    if op == SDPA:
        return None if not (call.get("is_causal") or call.get("dropout_p")) else "causal or dropout"
    if op == "einsum":
        where = _einsum_rows(call)
        return where if isinstance(where, str) else None
    if op == "conv2d":
        return "string padding" if isinstance(call["padding"], str) else None
    left, right = (call[k] for k in OPERANDS[op])
    if len(left) < 2 or (op == "matmul" and len(right) < 2):
        return "no row axis"
    return None


def axis(op):
    return "query" if op == SDPA else "rows"


def rule_for(call, chunks, why):
    """One plan rule for the calls sharing `call`'s key; chunks 1 (or None) keeps them whole."""
    op = call.get("op", SDPA)
    rule = dict(op=op, **{n: call[n] for n in OPERANDS[op] + EXTRA.get(op, ())})
    if not chunks or chunks == 1:
        return dict(rule, split=None, why=why)
    return dict(rule, split=dict(axis=axis(op), chunks=chunks), why=dict(why, chunk_bytes=chunk_bytes(call, chunks)))


def split_plan(calls, budget_bytes=DEFAULT_BUDGET):
    """One rule per distinct call key whose single piece exceeds the budget.

    Chunks are the smallest power of two that brings one chunk under the budget and divides the
    row count; a call that cannot be split exactly is reported with `split: null`."""
    calls = [dict(c, op=c.get("op", SDPA)) for c in calls]   # first-version records had no op
    rules, done = [], set()
    for call in calls:
        key = call_key(call)
        if key in done:
            continue
        done.add(key)
        whole = chunk_bytes(call)
        if whole <= budget_bytes:
            continue
        why = dict(whole_bytes=whole, calls=sum(call_key(c) == key for c in calls))
        blocked = _splittable(call)
        if blocked:
            rules.append(rule_for(call, None, dict(why, left_whole=blocked)))
            continue
        n, chunks = rows(call), 1
        while chunk_bytes(call, chunks) > budget_bytes and chunks * 2 <= n and n % (chunks * 2) == 0:
            chunks *= 2
        rules.append(rule_for(call, chunks, why if chunks > 1 else dict(why, left_whole=f"{n} rows do not halve")))
    return dict(schema=SCHEMA, budget_bytes=budget_bytes, rules=rules)


def main(argv=None):
    """furyfast split-plan --calls CALLS.json [--budget-mib N] [--out PLAN.json]"""
    import argparse
    p = argparse.ArgumentParser(prog="furyfast split-plan")
    p.add_argument("--calls", required=True, help="JSON list from record_layers")
    p.add_argument("--budget-mib", type=float, default=DEFAULT_BUDGET / 2**20)
    p.add_argument("--out")
    a = p.parse_args(argv)
    plan = split_plan(json.load(open(a.calls)), int(a.budget_mib * 2**20))
    if a.out:
        open(a.out, "w").write(json.dumps(plan, ensure_ascii=False, indent=1) + "\n")
    return plan
