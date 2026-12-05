"""Compile-risk forecast with reasons and mechanical workarounds. Rules are data (failure_rules.json);
every workaround is either re-checked by arithmetic ('verified') or quoted from a documented case ('documented')."""
import json
import re
from importlib.resources import files
from math import ceil, log2

from .ir import DTYPE_BYTES
from .optimize import PRECISIONS, TILES, compile_risk, mm_dims

RULES = {r["id"]: r for r in json.loads(files(__package__).joinpath("failure_rules.json").read_text())}
NONE = dict(status="none", text="알려진 회피 방법이 등록되어 있지 않음", patch=None)


def _ws(strat):
    tm, tn, tk = strat["tile"]
    return (tm * tk + tk * tn) * DTYPE_BYTES[PRECISIONS[strat["precision"]][0]] + tm * tn * 4


def _pow2(n):
    return 1 << ceil(log2(n))


def _tile_fix(op, T, strat, hw, need_divisor):
    """Largest tile (by volume) that fits local memory, and divides the dims when need_divisor."""
    m, k, n = mm_dims(op, T)
    ok = [t for t in TILES if compile_risk(op, T, dict(strat, tile=list(t)), hw) != "fail"
          and (not need_divisor or (m % t[0] == 0 and n % t[1] == 0 and k % t[2] == 0))]
    if not ok:
        return NONE
    t = max(ok, key=lambda t: t[0] * t[1] * t[2])
    return dict(status="verified", text=f"타일을 {t[0]}×{t[1]}×{t[2]}로 변경 (작업 집합 {_ws(dict(strat, tile=list(t))):,} B)", patch=dict(tile=list(t)))


def check(op, T, strat, hw, tol):
    """Findings for one matmul under one strategy: [{rule, level(fail|risk|info), reason, workaround}]."""
    if op["op"] != "matmul":
        return []
    m, k, n = mm_dims(op, T)
    tm, tn, tk = strat["tile"]
    out = []
    r = compile_risk(op, T, strat, hw)
    if r == "fail":
        out.append(dict(rule="local-mem", level="fail",
                        reason=f"타일 {tm}×{tn}×{tk} {strat['precision']}의 작업 집합 {_ws(strat):,} B가 로컬 메모리 {hw['local_mem_bytes']:,} B를 넘음",
                        workaround=_tile_fix(op, T, strat, hw, False)))
    elif r == "pad":
        out.append(dict(rule="tile-pad", level="info", reason=f"치수 {m}×{k}×{n}이 타일 {tm}×{tn}×{tk}의 배수가 아님",
                        workaround=_tile_fix(op, T, strat, hw, True)))
    if strat["precision"] == "fp32" and tol <= 1e-3:
        out.append(dict(rule="fp32-default-cast", level="risk",
                        reason=f"FP32 matmul을 기본 컴파일 옵션으로 만들면 정밀도가 크게 깎인 문서 사례가 있고, 허용 오차 {tol:.0e}에서는 위험",
                        workaround=dict(status="documented", text=RULES["fp32-default-cast"]["fix"],
                                        patch=dict(compiler_options=dict(implicit_type_casting=False, implicit_type_casting_all_activation=False)))))
    odd = [d for d in (m, k, n) if d <= 64 and d & (d - 1)]
    if strat["precision"] == "fp32" and odd:
        pad = {d: _pow2(d) for d in odd}
        out.append(dict(rule="fp32-fused-cover", level="risk",
                        reason=f"짧고 2의 거듭제곱이 아닌 축 {odd}: 같은 조건의 문서 사례(40·48)에서 컴파일 실패, 8은 통과 (조건은 추정)",
                        workaround=dict(status="documented", text=f"{RULES['fp32-fused-cover']['fix']}: " + ", ".join(f"{a}→{b}" for a, b in pad.items()),
                                        patch=dict(pad_to=pad))))
    return out


def match_log(text):
    """Failure log -> known rules by signature (mechanical, no LLM)."""
    return [r for r in RULES.values() if r.get("signature") and re.search(re.escape(r["signature"]), text)]
