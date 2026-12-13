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


def test_split_plan_is_shown_grouped_largest_first(url):
    assert json.load(ur.urlopen(url + "/api/split"))["empty"]
    sam = dict(op="scaled_dot_product_attention", q_shape=[1, 12, 16384, 64], k_shape=[1, 12, 16384, 64], mask_shape=None)
    lin = dict(op="linear", x_shape=[1, 196, 768], w_shape=[768, 768])
    v = post(url, "/api/split", dict(calls=[lin, sam, lin, sam], name="usvg"))   # no plan: FuryFast makes one at 1 GiB (no mask: 16 chunks)
    assert [(g["op"], g["calls"]) for g in v["groups"]] == [("scaled_dot_product_attention", 2), ("linear", 2)]
    assert v["groups"][0]["rule"]["split"]["chunks"] == 16 and v["groups"][1]["rule"] is None
    assert json.load(ur.urlopen(url + "/api/split"))["name"] == "usvg"
    assert "error" in post(url, "/api/split", dict(calls=[dict(op="conv")]))


def test_person_can_change_chunks_and_agents_read_the_plan(url):
    sam = dict(op="scaled_dot_product_attention", q_shape=[1, 12, 16384, 64], k_shape=[1, 12, 16384, 64], mask_shape=None)
    lin = dict(op="linear", x_shape=[1, 196, 768], w_shape=[768, 768])
    post(url, "/api/split", dict(calls=[sam, lin], name="usvg"))
    v = post(url, "/api/split/rule", dict(op=sam["op"], shapes=[sam["q_shape"], sam["k_shape"]], chunks=32))
    g = v["groups"][0]
    assert g["rule"]["split"]["chunks"] == 32 and g["rule"]["why"]["set_by"] == "person" and g["rule"]["why"]["chunk_bytes"] == 12 * 512 * 16384 * 4
    post(url, "/api/split/rule", dict(op="linear", shapes=[lin["x_shape"], lin["w_shape"]], chunks=4))   # under budget, split anyway
    assert "error" in post(url, "/api/split/rule", dict(op="linear", shapes=[lin["x_shape"], lin["w_shape"]], chunks=3))   # 196 rows
    plan = json.load(ur.urlopen(url + "/api/split/plan"))
    assert plan["schema"] == "furyfast.split-plan.v1"
    assert sorted((r["op"], r["split"]["chunks"]) for r in plan["rules"]) == [("linear", 4), ("scaled_dot_product_attention", 32)]
    post(url, "/api/split/rule", dict(op="linear", shapes=[lin["x_shape"], lin["w_shape"]], chunks=1))
    assert [r["split"] for r in json.load(ur.urlopen(url + "/api/split/plan"))["rules"] if r["op"] == "linear"] == [None]


def test_snapshot_holds_what_the_person_set(url):
    post(url, "/api/quant/table", dict(table=T, name="qwen4"))
    post(url, "/api/quant/settings", dict(avail_gib=80))
    sam = dict(op="scaled_dot_product_attention", q_shape=[1, 12, 16384, 64], k_shape=[1, 12, 16384, 64], mask_shape=None)
    post(url, "/api/split", dict(calls=[sam], name="usvg"))
    post(url, "/api/split/rule", dict(op=sam["op"], shapes=[sam["q_shape"], sam["k_shape"]], chunks=256))
    s = json.load(ur.urlopen(url + "/api/snapshot"))
    assert s["schema"] == "furyfast.settings-snapshot.v1" and s["quant"]["settings"]["avail_gib"] == 80
    assert s["split"]["plan"]["rules"][0]["split"]["chunks"] == 256 and s["split"]["plan"]["rules"][0]["why"]["set_by"] == "person"


def test_qwen_image_layers_and_components_stay_apart():
    cases = {
        "transformer/transformer_blocks.7.attn.to_q.weight": ("attn_proj", 7),
        "transformer/transformer_blocks.7.img_mlp.net.2.weight": ("mlp", 7),
        "transformer/transformer_blocks.7.txt_mod.1.weight": ("modulation", 7),
        "transformer/img_in.weight": ("io_proj", None),
        "transformer/norm_out.linear.weight": ("io_proj", None),
        "text_encoder/model.layers.3.mlp.up_proj.weight": ("mlp", 3),
        "text_encoder/model.layers.3.self_attn.q_proj.weight": ("attn_proj", 3),
        "text_encoder/visual.blocks.5.mlp.gate_proj.weight": ("vision", 5),
        "text_encoder/lm_head.weight": ("lm_head", None),
    }
    for name, want in cases.items():
        assert Q.classify(name, [4096, 4096])[:2] == want, name
    us, _ = Q.units({n: dict(shape=[8, 8], dtype="BF16") for n in
                     ("transformer/blocks.0.attn.to_q.weight", "text_encoder/blocks.0.attn.to_q.weight")})
    assert {u["component"] for u in us} == {"transformer", "text_encoder"}


def test_weight_files_counts_each_weight_once():
    index = lambda f: dict(weight_map=dict(a="model-1.safetensors", b="model-2.safetensors"))
    assert Q.weight_files({"model.safetensors.index.json", "model-1.safetensors", "model-2.safetensors",
                           "consolidated.safetensors"}, index) == ["model-1.safetensors", "model-2.safetensors"]
    assert Q.weight_files({"model_index.json", "all_in_one.safetensors", "vae/diffusion_pytorch_model.safetensors",
                           "vae/diffusion_pytorch_model.fp16.safetensors"}, index) == ["vae/diffusion_pytorch_model.safetensors"]
    assert Q.weight_files({"a.safetensors", "b.safetensors", "README.md"}, index) == ["a.safetensors", "b.safetensors"]
