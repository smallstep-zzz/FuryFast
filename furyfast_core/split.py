"""Split plan: which large layers to compute in pieces, decided here and applied by FuryNo5.

FuryFast does not split anything itself. It records each attention call's shapes, estimates the
score tensor the compiler must schedule in one piece (heads x queries x keys), and writes a plan:
`furyfast.split-plan.v1`. FuryNo5 reads the plan at capture time and rewrites each matching
`scaled_dot_product_attention` into query chunks (exact: softmax runs per query row, every chunk
uses all keys and values), so the compiler sees chunk-sized problems instead of one huge one.

    calls = record_attention(model, *inputs)          # meta tensors are enough: only shapes matter
    plan = split_plan(calls, budget_bytes=1 << 30)
    json.dump(plan, open('split_plan.json', 'w'))      # -> build_whole(..., split_plan='split_plan.json')
"""
import json
from contextlib import contextmanager
from math import prod

SCHEMA = "furyfast.split-plan.v1"
SCORE_BYTES = 4   # softmax scores are scheduled in fp32 whatever the input dtype
# shortcut: 1 GiB per chunk is a guess, not calibrated against compiler memory; tune once compile peaks per chunk size are measured
DEFAULT_BUDGET = 1 << 30


@contextmanager
def _watch_sdpa(seen):
    import torch.nn.functional as F
    original = F.scaled_dot_product_attention

    def watched(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, **kw):
        seen.append(dict(q_shape=list(q.shape), k_shape=list(k.shape), dtype=str(q.dtype).removeprefix("torch."),
                         mask_shape=None if attn_mask is None else list(attn_mask.shape), is_causal=bool(is_causal),
                         dropout_p=float(dropout_p)))
        return original(q, k, v, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, **kw)

    F.scaled_dot_product_attention = watched
    try:
        yield
    finally:
        F.scaled_dot_product_attention = original


def record_attention(model, *inputs):
    """Run `model(*inputs)` once and return the shapes of every scaled_dot_product_attention call."""
    import torch
    seen = []
    with _watch_sdpa(seen), torch.no_grad():
        model(*inputs)
    return seen


def score_bytes(call, chunks=1):
    """Bytes of one chunk's score tensor, plus an equally large additive mask when the call has one."""
    *batch, nq, _ = call["q_shape"]
    nk = call["k_shape"][-2]
    one = prod(batch) * -(-nq // chunks) * nk * SCORE_BYTES
    full_mask = call.get("mask_shape") and call["mask_shape"][-2:] == [nq, nk]
    return one * (2 if full_mask else 1)


def split_plan(calls, budget_bytes=DEFAULT_BUDGET):
    """One rule per distinct attention shape whose score tensor exceeds the budget.

    Chunks are the smallest power of two that brings one chunk under the budget and divides the
    query count. Causal and dropout calls are left whole (a query chunk would need the causal offset)."""
    rules, done = [], set()
    for call in calls:
        key = (tuple(call["q_shape"]), tuple(call["k_shape"]))
        if key in done:
            continue
        done.add(key)
        whole = score_bytes(call)
        if whole <= budget_bytes:
            continue
        why = dict(score_bytes=whole, calls=sum((tuple(c["q_shape"]), tuple(c["k_shape"])) == key for c in calls))
        if call.get("is_causal") or call.get("dropout_p"):
            rules.append(dict(op="scaled_dot_product_attention", q_shape=call["q_shape"], k_shape=call["k_shape"],
                              split=None, why={**why, "left_whole": "causal or dropout"}))
            continue
        nq, chunks = call["q_shape"][-2], 1
        while score_bytes(call, chunks) > budget_bytes and chunks * 2 <= nq and nq % (chunks * 2) == 0:
            chunks *= 2
        rules.append(dict(op="scaled_dot_product_attention", q_shape=call["q_shape"], k_shape=call["k_shape"],
                          split=dict(axis="query", chunks=chunks), why={**why, "chunk_bytes": score_bytes(call, chunks)}))
    return dict(schema=SCHEMA, budget_bytes=budget_bytes, rules=rules)


def main(argv=None):
    """furyfast split-plan --calls CALLS.json [--budget-mib N] [--out PLAN.json]"""
    import argparse
    p = argparse.ArgumentParser(prog="furyfast split-plan")
    p.add_argument("--calls", required=True, help="JSON list from record_attention")
    p.add_argument("--budget-mib", type=float, default=DEFAULT_BUDGET / 2**20)
    p.add_argument("--out")
    a = p.parse_args(argv)
    plan = split_plan(json.load(open(a.calls)), int(a.budget_mib * 2**20))
    text = json.dumps(plan, ensure_ascii=False, indent=1)
    if a.out:
        open(a.out, "w").write(text + "\n")
    return plan
