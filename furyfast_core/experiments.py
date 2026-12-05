"""Replacement experiments: a finding becomes a runnable request; a result decides promote/reject and,
for a failed compile, mechanically chains the documented workaround as the next experiment.
Execution is NOT wired here: the request is handed to FuryNo5 / an agent on an NPU server, the result is posted back."""
import time

from .risks import match_log

NOISE = 0.03   # measured variation assumed; shortcut: use the measured p95 spread when available
GUARD = ["첫 호출은 통계에서 제외하고 반복 측정", "공유 서버는 fury run 공유 모드로 한 번에 하나", "수치 검사 실패 시 기존 유지",
         "CPU 폴백 금지", "스케줄/예측 값을 측정값으로 표시하지 않음"]
STORE = {}   # persisted by server.py
LEASE_S = 1800   # a claim older than this goes back to the queue


def _new(finding, kind, title, variant, baseline_s, nodes):
    e = dict(id=f"E{len(STORE) + 1}", finding=finding, kind=kind, title=title, variant=variant, nodes=nodes, status="planned",
             baseline_s=baseline_s, result=None, verdict=None, followups=[],
             request=dict(schema="furyfast.experiment/1", kind=kind, nodes=nodes, variant=variant,
                          measure=dict(warmup=1, repeat=10, exclude_first=True), guardrails=GUARD))
    STORE[e["id"]] = e
    return e


def plan(f, ops):
    """f: one finding from discover(); ops: its op estimates. Returns the created experiments."""
    mid = {o["id"]: o["mid"] for o in ops}
    base = sum(mid[n] for n in f["nodes"])
    out = []
    if f["type"] == "tradeoff":
        out.append(_new(f["id"], "strategy", f"정밀도 {f['prec']}로 교체 후 컴파일·실측", dict(precision=f["prec"]), base, f["nodes"]))
    elif f["type"] == "replace":
        out.append(_new(f["id"], "tcl_partial", "융합 구간만 TCL로 작성해 컴파일·실측", dict(fuse=f["title"]), base, f["nodes"]))
    elif f["type"] == "compile" and f["workaround"]["patch"]:
        out.append(_new(f["id"], "strategy" if "tile" in f["workaround"]["patch"] else "compile_options",
                        f"회피 적용 후 컴파일·실측: {f['workaround']['text'][:50]}", f["workaround"]["patch"], base, f["nodes"]))
    elif f["type"] == "headroom":
        out.append(_new(f["id"], "tcl_whole", "해당 구간을 통 TCL로 작성해 컴파일·실측", dict(scope="whole"), base, f["nodes"]))
    return out


def record(eid, res, tol):
    """res: {compile_ok, log?, latency_s?, rel_error?}. latency_s covers the same nodes as baseline_s."""
    e = STORE[eid]
    e["result"] = res
    if not res.get("compile_ok"):
        e["status"], e["verdict"] = "failed", "컴파일 실패"
        for r in match_log(res.get("log", "")):                      # known failure -> documented workaround as next step
            e["followups"].append(_new(e["finding"], "workaround", f"{r['title']}: {r['fix']}", dict(rule=r["id"], fix=r["fix"]), e["baseline_s"], e["nodes"])["id"])
        return e
    e["status"] = "measured"
    lat, err = res["latency_s"], res.get("rel_error")
    e["verdict"] = ("기각: 정확도(허용 오차 초과)" if err is not None and err > tol else
                    "승격 후보" if lat < e["baseline_s"] * (1 - NOISE) else
                    "기각: 더 느림" if lat > e["baseline_s"] * (1 + NOISE) else "차이 없음(±3%)")
    return e


def plan_package(sha, name):
    """Per-kernel official trace of a downloaded package (a package has no timings of its own)."""
    return _new(None, "package_trace", f"{name}: NPU에서 공식 trace로 커널별 시간 측정", dict(package_sha256=sha), None, [])


def claim(agent, eid=None):
    """Hand the oldest planned experiment (or a given one) to an agent. One owner at a time; None if nothing is waiting."""
    for x in STORE.values():   # an agent that died must not block the queue
        if x["status"] == "claimed" and time.time() - x.get("claimed_at", 0) > LEASE_S:
            x["status"] = "planned"
    e = STORE.get(eid) if eid else next((x for x in STORE.values() if x["status"] == "planned"), None)
    if e is None or e["status"] != "planned":
        return None
    e.update(status="claimed", claimed_by=agent, claimed_at=time.time())
    return e
