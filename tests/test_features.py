import json
from furyfast_core import experiments as X
from furyfast_core.discover import discover
from furyfast_core.furiosa_opt import capture
from furyfast_core.ir import load
from furyfast_core.optimize import compile_risk
from furyfast_core.risks import check, match_log
from furyfast_core.server import HW

MLP = json.load(open("furyfast_core/examples/mlp.json"))
RES = json.load(open("furyfast_core/examples/residual.json"))
FP32 = dict(precision="fp32", double_buffering=False)


def test_compile_fail_has_reason_and_a_workaround_that_really_compiles():
    prog, T = load(MLP)
    op = prog["program"]["operations"][0]
    big = dict(FP32, tile=[128, 128, 128])
    r = [x for x in check(op, T, big, HW, 1e-2) if x["rule"] == "local-mem"][0]
    assert "196,608" in r["reason"] and r["workaround"]["status"] == "verified"
    assert compile_risk(op, T, dict(FP32, tile=r["workaround"]["patch"]["tile"]), HW) != "fail"   # re-checked, not trusted


def test_documented_rule_only_when_its_condition_holds():
    def rules(m):
        mm = json.load(open("furyfast_core/examples/matmul.json")); mm["program"]["inputs"]["A"]["shape"] = [m, 1024]
        prog, T = load(mm)
        return {x["rule"] for x in check(prog["program"]["operations"][0], T, dict(FP32, tile=[64, 64, 64]), HW, 1e-2)}
    assert "fp32-fused-cover" in rules(48) and "fp32-fused-cover" not in rules(64)     # 48 is the documented failing size, 64 is a power of two


def test_no_workaround_goes_to_llm_queue():
    d = discover(MLP, HW, {}, 1e-4)
    assert not [q for q in d["llm_queue"] if "등록된 회피법이 없음" in q["question"]]   # all current rules have one
    assert [r["id"] for r in match_log("boom Fail to cover valid range")] == ["fp32-fused-cover"]


def test_residual_and_parallel_branches():
    d = discover(RES, HW, {}, 1e-2)
    assert d["summary"]["critical_s"] < d["summary"]["total"]["mid"]
    assert {(e["src"], e["dst"]) for e in d["edges"] if e["skip"]} >= {("res_1", "res_2")}
    assert any(f["type"] == "parallel" and f["save_lo"] == 0 for f in d["findings"])    # overlap is not assumed to be a sure gain
    assert not any(f["type"] == "replace" and "res_" in " ".join(f["nodes"]) for f in d["findings"] if f["title"].startswith("add+"))  # fan-out outputs are never fused away


def test_experiment_verdicts_and_failure_chain():
    X.STORE.clear()
    d = discover(MLP, HW, {}, 1e-2)
    f = next(f for f in d["findings"] if f["type"] == "tradeoff")
    e = X.plan(f, d["ops"])[0]
    assert X.record(e["id"], dict(compile_ok=True, latency_s=e["baseline_s"] * .5, rel_error=1e-3), 1e-2)["verdict"] == "승격 후보"
    e2 = X.plan(f, d["ops"])[0]
    assert "정확도" in X.record(e2["id"], dict(compile_ok=True, latency_s=e2["baseline_s"] * .5, rel_error=.5), 1e-2)["verdict"]
    e3 = X.plan(f, d["ops"])[0]
    r = X.record(e3["id"], dict(compile_ok=False, log="Fail to cover valid range"), 1e-2)
    assert r["status"] == "failed" and X.STORE[r["followups"][0]]["kind"] == "workaround"


def test_capture_refuses_without_explicit_trust():
    assert not capture("/x", "k", "/tmp/o")["ok"]
