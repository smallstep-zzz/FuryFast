"""Split plan: which large layers to compute in pieces, decided here and applied by FuryNo5.

FuryFast does not split anything itself. It records the shapes of the layers the compiler finds
hardest when they are large (attention, linear, matmul), estimates how much one piece leaves the
compiler to schedule, and writes a plan: `furyfast.split-plan.v1`. FuryNo5 reads the plan at capture
time and rewrites each matching call into row chunks, all exact:

- scaled_dot_product_attention: query chunks (softmax runs per query row; every chunk uses all keys,
  values and its own mask rows), scored by heads x queries x keys in fp32 (twice with a full mask).
- linear / matmul: chunks of the left operand's rows (dim -2), each against the whole weight / right
  operand, scored by the rows' input plus output in fp32.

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
# op -> the names of its two shaped operands, as written in a rule
OPERANDS = {"scaled_dot_product_attention": ("q_shape", "k_shape"), "linear": ("x_shape", "w_shape"),
            "matmul": ("a_shape", "b_shape")}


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


@contextmanager
def watch_layers(seen):
    """Record every attention, linear and matmul call made inside the block into `seen`."""
    import torch
    import torch.nn.functional as F

    def sdpa(original):
        def watched(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, **kw):
            seen.append(dict(op="scaled_dot_product_attention", q_shape=_shape(q), k_shape=_shape(k),
                             dtype=str(q.dtype).removeprefix("torch."),
                             mask_shape=None if attn_mask is None else _shape(attn_mask),
                             is_causal=bool(is_causal), dropout_p=float(dropout_p)))
            return original(q, k, v, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, **kw)
        return watched

    def linear(original):
        def watched(x, w, b=None):
            seen.append(dict(op="linear", x_shape=_shape(x), w_shape=_shape(w), dtype=str(x.dtype).removeprefix("torch.")))
            return original(x, w, b)
        return watched

    def matmul(original):
        def watched(a, b, *rest):
            seen.append(dict(op="matmul", a_shape=_shape(a), b_shape=_shape(b), dtype=str(a.dtype).removeprefix("torch.")))
            return original(a, b, *rest)
        return watched

    with ExitStack() as stack:
        stack.enter_context(_patched(F, "scaled_dot_product_attention", sdpa))
        stack.enter_context(_patched(F, "linear", linear))
        stack.enter_context(_patched(torch, "matmul", matmul))
        stack.enter_context(_patched(torch.Tensor, "__matmul__", matmul))
        yield


def record_layers(model, *inputs):
    """Run `model(*inputs)` once and return the shapes of every attention, linear and matmul call."""
    import torch
    seen = []
    with watch_layers(seen), torch.no_grad():
        model(*inputs)
    return seen


def record_attention(model, *inputs):
    return [c for c in record_layers(model, *inputs) if c["op"] == "scaled_dot_product_attention"]


def _rows(call):
    return call[OPERANDS[call["op"]][0]][-2]


def chunk_bytes(call, chunks=1):
    """What one row chunk leaves the compiler to schedule, in bytes (see the module docstring)."""
    op = call["op"]
    if op == "scaled_dot_product_attention":
        *batch, nq, _ = call["q_shape"]
        nk = call["k_shape"][-2]
        one = prod(batch) * -(-nq // chunks) * nk * FP32
        full_mask = call.get("mask_shape") and call["mask_shape"][-2:] == [nq, nk]
        return one * (2 if full_mask else 1)
    left, right = (call[k] for k in OPERANDS[op])
    *batch, m, k = left
    n = right[0] if op == "linear" else right[-1]
    return prod(batch) * -(-m // chunks) * (k + n) * FP32


score_bytes = chunk_bytes   # the attention-only name of the first version


def _splittable(call):
    if call["op"] == "scaled_dot_product_attention":
        return None if not (call.get("is_causal") or call.get("dropout_p")) else "causal or dropout"
    left, right = (call[k] for k in OPERANDS[call["op"]])
    if len(left) < 2 or (call["op"] == "matmul" and len(right) < 2):
        return "no row axis"
    return None


def split_plan(calls, budget_bytes=DEFAULT_BUDGET):
    """One rule per distinct (op, shapes) whose single piece exceeds the budget.

    Chunks are the smallest power of two that brings one chunk under the budget and divides the
    row count; a call that cannot be split exactly is reported with `split: null`."""
    calls = [dict(c, op=c.get("op", "scaled_dot_product_attention")) for c in calls]   # first-version records had no op
    rules, done = [], set()
    for call in calls:
        names = OPERANDS[call["op"]]
        key = (call["op"],) + tuple(tuple(call[n]) for n in names)
        if key in done:
            continue
        done.add(key)
        whole = chunk_bytes(call)
        if whole <= budget_bytes:
            continue
        same = sum(c["op"] == call["op"] and all(c[n] == call[n] for n in names) for c in calls)
        rule = dict(op=call["op"], **{n: call[n] for n in names})
        why = dict(whole_bytes=whole, calls=same)
        blocked = _splittable(call)
        if blocked:
            rules.append(dict(rule, split=None, why=dict(why, left_whole=blocked)))
            continue
        rows, chunks = _rows(call), 1
        while chunk_bytes(call, chunks) > budget_bytes and chunks * 2 <= rows and rows % (chunks * 2) == 0:
            chunks *= 2
        axis = "query" if call["op"] == "scaled_dot_product_attention" else "rows"
        rules.append(dict(rule, split=dict(axis=axis, chunks=chunks), why=dict(why, chunk_bytes=chunk_bytes(call, chunks))))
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
