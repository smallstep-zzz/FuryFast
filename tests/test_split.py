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
    assert rule["why"]["score_bytes"] == 24 * 2**30 and rule["split"]["chunks"] == 32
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
    assert calls == [dict(q_shape=[1, 2, 4096, 8], k_shape=[1, 2, 4096, 8], dtype="float32",
                          mask_shape=None, is_causal=False, dropout_p=0.0)]
    assert torch.nn.functional.scaled_dot_product_attention.__name__ == "scaled_dot_product_attention"


def test_cli_writes_the_plan_file(tmp_path, capsys):
    (tmp_path / "calls.json").write_text(json.dumps([SAM_GLOBAL]))
    main(["split-plan", "--calls", str(tmp_path / "calls.json"), "--budget-mib", "1024", "--out", str(tmp_path / "plan.json")])
    assert json.loads((tmp_path / "plan.json").read_text())["rules"][0]["split"]["chunks"] == 32
    assert json.loads(capsys.readouterr().out)["budget_bytes"] == 1 << 30
