import json
from furyfast_core.discover import discover
from furyfast_core.server import HW

P = json.load(open("furyfast_core/examples/mlp.json"))
D0 = discover(P, HW, {}, 1e-2)


def src(d):
    return {o["id"]: o["source"] for o in d["ops"]}


def test_repeat_groups_found():
    r = [f for f in D0["findings"] if f["type"] == "repeat" and "matmul" in f["title"]][0]
    assert r["nodes"] == ["mm_1", "mm_2", "mm_3", "mm_4"] and r["basis"] == "proven"


def test_one_measurement_covers_the_group_and_narrows_the_range():
    d = discover(P, HW, {"mm_1": 1e-4}, 1e-2)
    s = src(d)
    assert s["mm_1"] == "measured" and s["mm_3"] == "inferred" and s["mm_out"] == "predicted"
    w = lambda x: x["summary"]["total"]["hi"] - x["summary"]["total"]["lo"]
    assert w(d) < w(D0) and d["summary"]["measured_share"] > 0.8


def test_measure_only_what_matters():
    assert [p["nodes"][0] for p in D0["measure_plan"]] == ["mm_1"]          # one measurement, not 14
    assert D0["summary"]["measure_cost_plan_s"] < D0["summary"]["measure_cost_all_s"]
    assert discover(P, HW, {"mm_1": 1e-4}, 1e-2)["measure_plan"] == []     # nothing left worth measuring


def test_tradeoff_blocked_by_tolerance_goes_to_llm():
    d = discover(P, HW, {}, 1e-4)
    t = [f for f in d["findings"] if f["type"] == "tradeoff"]
    assert t and all(f["blocked"] for f in t) and d["llm_queue"]


def test_compile_failure_forecast_is_proven():
    big = json.loads(json.dumps(P)); big["strategy"] = dict(precision="fp32", tile=[128, 128, 128], double_buffering=False)
    c = [f for f in discover(big, HW, {}, 1e-2)["findings"] if f["type"] == "compile" and f["severity"] == "fail"]
    assert c and c[0]["basis"] == "proven"
