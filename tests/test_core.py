import json, copy
from furyfast_core.analyze import analyze
from furyfast_core.optimize import candidates, select
from furyfast_core.server import HW, context, S

P = json.load(open("furyfast_core/examples/matmul.json"))


def test_shape_error_is_proven():
    bad = copy.deepcopy(P); bad["program"]["inputs"]["B"]["shape"] = [999, 512]
    f = analyze(bad, HW)
    assert f[0]["severity"] == "error" and f[0]["basis"] == "proven"


def test_memory_limit_proven():
    p = copy.deepcopy(P); p["requirements"]["performance"]["max_memory_bytes"] = 1000
    assert any(x["area"] == "memory" and x["basis"] == "proven" for x in analyze(p, HW))


def test_tolerance_filters_and_picks_fastest():
    c = candidates(P, HW)
    best = select(c, 1e-4)[0]
    assert best["strategy"]["precision"] == "fp32"            # bf16 variants exceed 1e-4
    assert select(c, 1e-2)[0]["strategy"]["precision"] != "fp32"
    assert all(not x["verified"] for x in select(c, 1e-4))     # predictions are never presented as verified


def test_measurement_overrides_prediction():
    c = candidates(P, HW)
    for x in c:
        if x["strategy"]["precision"] == "bf16_acc32":
            x["measured"] = dict(latency_s=1e-9, rel_error=1e-5)
    best = select(c, 1e-4)[0]
    assert best["strategy"]["precision"] == "bf16_acc32" and best["verified"]


def test_incremental_context():
    S["prog"] = P
    r = context(None)["revision"]
    assert context(r) == dict(revision=r, changed=False)
