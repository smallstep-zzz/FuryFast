"""Semantic IR: load/validate a program JSON and infer shapes. Rules only, no LLM."""
import json
from math import prod

DTYPE_BYTES = {"fp32": 4, "bf16": 2, "fp16": 2, "fp8": 1}
ELEMENTWISE = {"add", "relu"}


class IRError(ValueError):
    pass


def load(src):
    """src: path, JSON string, or dict. Returns (program dict, tensors {name: (shape, dtype)})."""
    if isinstance(src, str):
        src = json.load(open(src)) if not src.lstrip().startswith("{") else json.loads(src)
    prog = src.get("program") or {}
    tensors = {}
    for name, t in (prog.get("inputs") or {}).items():
        if t.get("dtype") not in DTYPE_BYTES:
            raise IRError(f"input {name}: unknown dtype {t.get('dtype')}")
        if not t.get("shape") or any(not isinstance(d, int) or d <= 0 for d in t["shape"]):
            raise IRError(f"input {name}: bad shape {t.get('shape')}")
        tensors[name] = (tuple(t["shape"]), t["dtype"])
    for op in prog.get("operations", []):
        tensors[op["output"]] = _infer(op, tensors)
    for o in prog.get("outputs", []):
        if o not in tensors:
            raise IRError(f"output {o} is never produced")
    return src, tensors


def _infer(op, tensors):
    ins = []
    for n in op["inputs"]:
        if n not in tensors:
            raise IRError(f"{op['id']}: input {n} undefined (ops must be in dependency order)")
        ins.append(tensors[n])
    kind = op["op"]
    if kind == "matmul":
        (a, da), (b, db) = ins
        if len(a) != 2 or len(b) != 2 or a[1] != b[0]:
            raise IRError(f"{op['id']}: matmul shape mismatch {a} x {b}")
        if da != db:
            raise IRError(f"{op['id']}: dtype mismatch {da} vs {db}")
        return ((a[0], b[1]), da)
    if kind in ELEMENTWISE:
        if any(s != ins[0][0] or d != ins[0][1] for s, d in ins):
            raise IRError(f"{op['id']}: {kind} needs identical shape/dtype, got {ins}")
        return ins[0]
    raise IRError(f"{op['id']}: unsupported op {kind}")


def nbytes(shape, dtype):
    return prod(shape) * DTYPE_BYTES[dtype]
