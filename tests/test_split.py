import json

import torch

from furyfast_core import split as S
from furyfast_core.__main__ import main

SAM_GLOBAL = dict(q_shape=[1, 12, 16384, 64], k_shape=[1, 12, 16384, 64], dtype="bfloat16",
                  mask_shape=[1, 12, 16384, 16384], is_causal=False, dropout_p=0.0)   # Unlimited-SVG 2048px, block 11
SAM_WINDOW = dict(q_shape=[25, 12, 196, 64], k_shape=[25, 12, 196, 64], dtype="bfloat16",
                  mask_shape=[25, 12, 196, 196], is_causal=False, dropout_p=0.0)


def test_large_attention_gets_query_chunks_under_budget_small_ones_stay_whole():
    plan = S.split_plan([SAM_WINDOW, SAM_GLOBAL, SAM_GLOBAL], budget_bytes=1 << 30)
    assert plan["schema"] == "furyfast.split-plan.v1"
    (rule,) = plan["rules"]
    assert rule["q_shape"] == SAM_GLOBAL["q_shape"] and rule["split"]["axis"] == "query"
    # 12 x 16384 x 16384 fp32 scores + an equally large mask = 24 GiB -> 32 chunks of 0.75 GiB
    assert rule["why"]["whole_bytes"] == 24 * 2**30 and rule["split"]["chunks"] == 32
    assert rule["why"]["chunk_bytes"] <= 1 << 30 and rule["why"]["calls"] == 2


def test_causal_attention_is_reported_but_left_whole():
    plan = S.split_plan([dict(SAM_GLOBAL, mask_shape=None, is_causal=True)], budget_bytes=1 << 30)
    assert plan["rules"][0]["split"] is None


def test_recorder_sees_attention_inside_a_module_on_meta_tensors():
    class Block(torch.nn.Module):
        def forward(self, q, k, v):
            return torch.nn.functional.scaled_dot_product_attention(q, k, v)
    q = torch.empty(1, 2, 4096, 8, device="meta")
    calls = S.record_attention(Block(), q, q, q)
    assert calls == [dict(op="scaled_dot_product_attention", q_shape=[1, 2, 4096, 8], k_shape=[1, 2, 4096, 8], dtype="float32",
                          mask_shape=None, is_causal=False, dropout_p=0.0)]
    assert torch.nn.functional.scaled_dot_product_attention.__name__ == "scaled_dot_product_attention"


def test_cli_writes_the_plan_file(tmp_path, capsys):
    (tmp_path / "calls.json").write_text(json.dumps([SAM_GLOBAL]))
    main(["split-plan", "--calls", str(tmp_path / "calls.json"), "--budget-mib", "1024", "--out", str(tmp_path / "plan.json")])
    assert json.loads((tmp_path / "plan.json").read_text())["rules"][0]["split"]["chunks"] == 32
    assert json.loads(capsys.readouterr().out)["budget_bytes"] == 1 << 30


def test_large_linear_and_matmul_get_row_chunks():
    lin = dict(op="linear", x_shape=[1, 16384, 768], w_shape=[3072, 768], dtype="bfloat16")
    mm = dict(op="matmul", a_shape=[1, 12, 16384, 64], b_shape=[1, 12, 64, 16384], dtype="bfloat16")
    small = dict(op="linear", x_shape=[1, 196, 768], w_shape=[768, 768], dtype="bfloat16")
    plan = S.split_plan([lin, mm, small, lin], budget_bytes=64 << 20)
    by_op = {r["op"]: r for r in plan["rules"]}
    assert set(by_op) == {"linear", "matmul"}
    # 16384 x (768 + 3072) x 4 = 240 MiB -> 4 chunks of 60 MiB
    assert by_op["linear"]["why"]["whole_bytes"] == 16384 * 3840 * 4
    assert by_op["linear"]["split"] == dict(axis="rows", chunks=4) and by_op["linear"]["why"]["calls"] == 2
    assert by_op["matmul"]["why"]["chunk_bytes"] <= 64 << 20


def test_recorder_sees_linear_and_matmul_operators():
    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = torch.nn.Linear(8, 16)
        def forward(self, x):
            return self.fc(x) @ self.fc(x).transpose(-1, -2)
    calls = S.record_layers(Block().to("meta"), torch.empty(1, 32, 8, device="meta"))
    assert [c["op"] for c in calls] == ["linear", "linear", "matmul"]
    assert calls[2]["a_shape"] == [1, 32, 16] and calls[2]["b_shape"] == [1, 16, 32]
    assert torch.Tensor.__matmul__.__name__ == "__matmul__"


def test_einsum_and_conv2d_are_recorded_and_planned():
    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv2d(3, 8, 3, stride=1, padding=1)
            self.rel = torch.nn.Parameter(torch.zeros(16, 16, 8))
        def forward(self, x):
            h = self.conv(x).permute(0, 2, 3, 1)                       # b h w c
            return torch.einsum("bhwc,hkc->bhwk", h, self.rel)
    calls = S.record_layers(Net().to("meta"), torch.empty(1, 3, 16, 16, device="meta"))
    conv, ein = calls
    assert conv["op"] == "conv2d" and conv["stride"] == [1, 1] and conv["padding"] == [1, 1] and conv["groups"] == 1
    assert ein == dict(op="einsum", equation="bhwc,hkc->bhwk", a_shape=[1, 16, 16, 8], b_shape=[16, 16, 8], dtype="float32")
    assert S.rows(ein) == 16 and S.rows(conv) == 16                    # output w of einsum (from operand a), conv output height
    plan = S.split_plan(calls, budget_bytes=1)
    by_op = {r["op"]: r for r in plan["rules"]}
    assert by_op["einsum"]["split"]["chunks"] == 16 and by_op["einsum"]["equation"] == "bhwc,hkc->bhwk"
    assert by_op["conv2d"]["split"]["chunks"] == 16 and by_op["conv2d"]["padding"] == [1, 1]
    # an index that both operands carry cannot be split, and the reason is kept
    # SAM's rel-pos w term: w is in both operands, so the split takes h (only in the first)
    sam_w = dict(ein, equation="bhwc,wkc->bhwk")
    assert S._einsum_rows(sam_w) == (0, 1, 1) and S.rows(sam_w) == 16
    # no output index that only one operand carries: kept whole, with the reason
    both = dict(ein, equation="hwc,hwc->hw", a_shape=[16, 16, 8], b_shape=[16, 16, 8])
    assert S._splittable(both) == "no output index is in exactly one operand"
    assert S.split_plan([both], 1)["rules"][0]["split"] is None


def test_recorder_takes_attention_operands_passed_by_name():   # diffusers calls it this way
    class Net(torch.nn.Module):
        def forward(self, x):
            return torch.nn.functional.scaled_dot_product_attention(query=x, key=x, value=x)
    calls = S.record_layers(Net(), torch.empty(1, 2, 4, 8, device="meta"))
    assert [c["op"] for c in calls] == [S.SDPA]
