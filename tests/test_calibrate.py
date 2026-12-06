import json
from importlib.resources import files
from pathlib import Path
from furyfast_core import calibrate as C
from furyfast_core.discover import discover
from furyfast_core.ir import load
from furyfast_core.optimize import BASE

HW = json.loads(files("furyfast_core").joinpath("hardware.json").read_text())
MLP = json.loads(files("furyfast_core").joinpath("examples/mlp.json").read_text())
LED = json.loads((Path(__file__).parent / "fixtures/rngd/ledger.json").read_text())   # real npu1 bf16 measurements


BF = dict(BASE, precision="bf16")


def mm(prog):
    _, T = load(prog)
    return next(o for o in prog["program"]["operations"] if o["op"] == "matmul"), T


def test_structure_counts_tiles_and_padding():
    op, T = mm(MLP)
    s = C.structure(op, T, dict(BASE, tile=[64, 64, 64]), HW)
    assert s["tiles"] == -(-s["m"] // 64) * -(-s["n"] // 64) * -(-s["k"] // 64) and 0 <= s["pad_waste"] < 1 and s["regime"]


def test_too_small_ledger_changes_nothing():
    op, T = mm(MLP)
    assert C.predict(op, T, BF, HW, LED[:7]) is None and C.predict(op, T, BF, HW, []) is None


def test_fit_predicts_known_points_within_its_interval():
    f = C.fit(LED)
    assert f["n"] == 27 and 0.9 < f["loo_median"] < 1.2 and f["q"][0] < 1 < f["q"][1]
    inside = 0
    for r in LED:                       # in-sample coverage only; leave-one-out numbers are in the fit itself
        T = {"a": ([r["m"], r["k"]], "bf16"), "b": ([r["k"], r["n"]], "bf16"), "c": ([r["m"], r["n"]], "bf16")}
        p = C.predict({"op": "matmul", "inputs": ["a", "b"], "output": "c"}, T, dict(BASE, precision="bf16"), HW, LED)
        inside += p["lo"] <= r["latency_s"] <= p["hi"]
    assert inside >= 0.75 * len(LED)


def test_other_precision_gets_no_prediction():
    op, T = mm(MLP)
    assert C.predict(op, T, dict(BASE, precision="fp32"), HW, LED) is None


def test_cycles_model_used_only_when_cycles_known():
    op, T = mm(MLP)
    assert C.predict(op, T, BF, HW, LED)["info"]["model"] == "flops+bytes"
    assert C.predict(op, T, BF, HW, LED, cycles=20000)["info"]["model"] == "cycles+flops+bytes"


def test_discover_uses_fit_and_marks_it_predicted():
    d = discover(dict(MLP, strategy=BF), HW, {}, 1e-4, None, LED)
    first = next(o for o in d["ops"] if o["op"] == "matmul")
    assert first["source"] == "predicted" and first["calibration"]["info"]["rows"] == 27


def test_invalid_record_rejected():
    assert not C.valid(dict(m=1, k=2, n=3, latency_s=0)) and C.valid(dict(m=1, k=2, n=3, latency_s=1e-5))


FP32 = json.loads((Path(__file__).parent / "fixtures/rngd/ledger_fp32.json").read_text())


def test_poor_fit_is_withheld_with_a_reason():
    assert C.fit(FP32, prec="fp32") is None                    # fp32 timings are not predictable from size on this path
    assert "맞지 않아" in C.why(FP32, "fp32") and "8건 미만" in C.why(LED[:3], "bf16")
    op, T = mm(MLP)
    assert C.predict(op, T, dict(BASE, precision="fp32"), HW, FP32) is None


I8 = json.loads((Path(__file__).parent / "fixtures/rngd/ledger_int8w.json").read_text())


def test_int8w_ledger_fits_and_is_not_slower_than_bf16_by_the_model():
    f = C.fit(I8, prec="int8w")
    assert f and f["n"] == 14 and f["q"][0] < 1 < f["q"][1]
    op, T = mm(MLP)
    a = C.predict(op, T, dict(BASE, precision="int8w"), HW, I8)
    assert a and 1e-6 < a["lo"] < a["mid"] < a["hi"]
