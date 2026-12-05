import json
from importlib.resources import files
from furyfast_core import calibrate as C
from furyfast_core.discover import discover
from furyfast_core.ir import load
from furyfast_core.optimize import BASE

HW = json.loads(files("furyfast_core").joinpath("hardware.json").read_text())
MLP = json.loads(files("furyfast_core").joinpath("examples/mlp.json").read_text())


def mm(prog):
    _, T = load(prog)
    return next(o for o in prog["program"]["operations"] if o["op"] == "matmul"), T


def test_structure_counts_tiles_and_padding():
    op, T = mm(MLP)
    s = C.structure(op, T, dict(BASE, tile=[64, 64, 64]), HW)
    m, k, n = s["m"], s["k"], s["n"]
    assert s["tiles"] == -(-m // 64) * -(-n // 64) * -(-k // 64) and 0 <= s["pad_waste"] < 1 and s["regime"]


def test_no_ledger_changes_nothing():
    op, T = mm(MLP)
    assert C.predict(op, T, BASE, HW, []) is None and discover(MLP, HW, {}, 1e-4)["summary"]["total"]["mid"] > 0


def test_ledger_scales_prediction_and_gives_interval():
    op, T = mm(MLP)
    s = C.structure(op, T, BASE, HW)
    base_mid = discover(MLP, HW, {}, 1e-4)["ops"][0]
    led = [dict(m=s["m"], k=s["k"], n=s["n"], latency_s=2e-4), dict(m=s["m"], k=s["k"], n=s["n"], latency_s=4e-4)]
    p = C.predict(op, T, BASE, HW, led)
    assert p["info"]["same_regime"] and p["lo"] < p["mid"] < p["hi"]
    d = discover(MLP, HW, {}, 1e-4, None, led)
    first = next(o for o in d["ops"] if o["op"] == "matmul")
    assert first["calibration"]["info"]["neighbours"] == 2 and first["source"] == "predicted"


def test_invalid_record_rejected():
    assert not C.valid(dict(m=1, k=2, n=3, latency_s=0)) and C.valid(dict(m=1, k=2, n=3, latency_s=1e-5))
