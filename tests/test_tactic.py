import json
from pathlib import Path
import pytest
from furyfast_core import tactic

F = Path(__file__).parent / "fixtures" / "rngd"


def test_real_plots_parse():
    a, b, c = (tactic.load(F / f"plot_{s}.json") for s in ("64_1024_1024", "1024_1024_1024", "1000_1024_1024"))
    assert (a["cycles"], b["cycles"], c["cycles"]) == (3108, 18540, 19265)
    assert a["flags"] == ["Col", "swap"] and b["flags"] == ["Col"]
    assert b["factors"]["Cluster"] == 2 and b["factors"]["Pe"] == 4 and b["factors"]["Gat"] == 64
    assert a["factors"]["Slice"] == 32 and b["factors"]["Slice"] == 1 and b["tiles"]["Slice"] == []   # not every tactic splits on Slice
    assert c["pad"] == {"M": 8}


def test_unknown_text_is_an_error():
    with pytest.raises(ValueError):
        tactic.parse({"instructions": [{"description": "EinsumByDpe[Col](\n)"}]})


def test_pilot_records_are_valid_ledger_rows():
    from furyfast_core import calibrate
    rows = [json.loads(x) for x in (F / "pilot.jsonl").read_text().splitlines()]
    assert len(rows) == 3 and all(calibrate.valid(r) for r in rows)
