import json, threading, urllib.error, urllib.request as ur
from pathlib import Path
import pytest
from furyfast_core import quant as Q
from furyfast_core.server import serve

G = 2 ** 30
T = json.loads((Path(__file__).parent / "fixtures/models/qwen4-35b-a3b.tensors.json").read_text())   # real header table of Qwen/Qwen4-35B-A3B


def role_bytes(p, role):
    return next(r for r in p["roles"] if r["role"] == role)["plan_bytes"]


def test_plan_hits_target_by_shrinking_experts_and_hosting_lookups():
    p = Q.plan(T, 42 * G)
    assert p["feasible"] and p["npu_bytes"] <= 42 * G
    assert role_bytes(p, "lookup_table") == 0 and p["host_bytes"] > 30 * G
    assert role_bytes(p, "experts") < 0.7 * next(r for r in p["roles"] if r["role"] == "experts")["bf16_bytes"]
    assert all(role_bytes(p, r) == next(x for x in p["roles"] if x["role"] == r)["bf16_bytes"] for r in ("router", "mixer", "lm_head"))   # protected or too sensitive


def test_loose_target_changes_nothing_but_dropped_parts():
    p = Q.plan(T, 200 * G, drop_mtp=False, drop_vision=False)
    assert p["npu_bytes"] == p["base_bytes"] == p["bf16_bytes"] and not p["host_bytes"]


def test_unreachable_target_is_reported_not_forced():
    p = Q.plan(T, 20 * G)
    assert not p["feasible"] and p["npu_bytes"] > 20 * G
    assert not any(u["scheme"] == "mxfp4" for u in p["units"])                 # int4 only when allowed
    assert Q.plan(T, 20 * G, allow_4bit=True)["npu_bytes"] < p["npu_bytes"]


def test_edge_layers_are_shrunk_last():
    p = Q.plan(T, 50 * G)
    layers = {u["layer"]: u["scheme"] for u in p["units"] if u["role"] == "experts"}
    assert layers[20] == "int8w" or layers[0] == "bf16"                        # middle layers go first, never the other way round
    assert not (layers[0] == "int8w" and layers[20] == "bf16")


def test_exec_mode_follows_half_of_available_memory():
    assert Q.exec_mode(40 * G, 100 * G)["mode"] == "in_memory"
    assert Q.exec_mode(60 * G, 100 * G)["mode"] == "stream_shards"
    assert Q.exec_mode(70 * G, 200 * G)["mode"] == "in_memory"               # 200GB granted: a 70GB model fits in memory


@pytest.fixture(scope="module")
def url():
    srv, u = serve(0, "furyfast_core/examples/mlp.json")
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield u
    srv.shutdown()


def post(u, p, b):
    try:
        return json.load(ur.urlopen(ur.Request(u + p, json.dumps(b).encode(), {"X-FuryFast": "1"})))
    except urllib.error.HTTPError as e:
        return json.load(e)


def test_slider_cli_and_agents_share_one_setting(url):
    assert json.load(ur.urlopen(url + "/api/quant"))["empty"]
    r = post(url, "/api/quant/table", dict(table=T, name="qwen4"))
    assert r["plan"]["feasible"] and r["settings"]["target_gib"] == 42
    r = post(url, "/api/quant/settings", dict(target_gib=60))
    assert r["plan"]["npu_bytes"] > 50 * G and json.load(ur.urlopen(url + "/api/quant"))["settings"]["target_gib"] == 60
    assert "error" in post(url, "/api/quant/settings", dict(target_gib="x")) and "error" in post(url, "/api/quant/settings", dict(nope=1))
    assert post(url, "/api/quant/settings", dict(card_gib=24, reserve_gib=4))["settings"]["target_gib"] == 20   # "fit one card" follows the card


def test_repo_name_is_validated(url):
    assert "error" in post(url, "/api/quant/table", dict(repo="../etc/passwd"))


def test_no_overshoot_left_over_after_reaching_target():
    for tgt, four in ((42, False), (18, True)):
        for dv in (True, False):
            p = Q.plan(T, tgt * G, allow_4bit=four, drop_vision=dv)
            assert p["feasible"] and tgt * G - p["npu_bytes"] < 0.8 * G, (tgt, dv, p["npu_bytes"] / G)   # within one expert-layer step (~0.8 GiB) of the target


def test_dropping_vision_lowers_damage_not_bytes_at_a_fixed_target():
    a, b = Q.plan(T, 18 * G, allow_4bit=True, drop_vision=False), Q.plan(T, 18 * G, allow_4bit=True, drop_vision=True)
    assert b["expected_damage"] <= a["expected_damage"] and abs(a["npu_bytes"] - b["npu_bytes"]) < 0.6 * G


def test_kept_vision_and_mtp_are_not_shrunk_for_free():
    p = Q.plan(T, 33 * G, allow_4bit=True, allow_host=False, drop_mtp=False, drop_vision=False)
    sch = {r["role"]: r["schemes"] for r in p["roles"]}
    assert p["feasible"] and "mxfp4" not in sch["vision"] and "mxfp4" not in sch["mtp"]     # at most the milder int8w while they are kept


def test_shipped_only_uses_fp8_not_int8w():
    p = Q.plan(T, 42 * G, shipped_only=True)
    sch = {x["scheme"] for x in p["units"]}
    assert p["feasible"] and "fp8" in sch and "int8w" not in sch
    assert p["expected_damage"] > Q.plan(T, 42 * G)["expected_damage"]            # FP8 is less accurate than int8 weight-only


def test_setting_is_shared_with_the_server(url):
    post(url, "/api/quant/table", dict(table=T, name="qwen4"))
    assert post(url, "/api/quant/settings", dict(shipped_only=True))["plan"]["options"]["shipped_only"] is True
