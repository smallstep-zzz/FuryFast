"""Parse the compiler's EinsumByDpe tactic (furiosa-tcc --evaluate-tcl --tcl-plot) into hardware-axis factors.
Format is read from real captured plots (tests/fixtures/rngd); an unknown shape of text raises instead of guessing."""
import json
import re
from math import prod

ROLES = ("Cluster", "Pe", "Slice", "Gat", "OuterAcc", "Acc", "FeedReuse", "MacRows", "DpeRegTile", "Lat")
_ROLE = re.compile(r"^\s*(" + "|".join(ROLES) + r")=\[([^\]]*)\]\s*$", re.M)
_ITEM = re.compile(r"([A-Za-z]+)_(\d+)=(\d+)")
_HEAD = re.compile(r"EinsumByDpe\[([^\]]*)\]")
_PAD = re.compile(r"\[([MKN])=(\d+)\(\+(\d+)\)")


def parse(plot):
    """plot: dict loaded from --tcl-plot. Returns dict(cycles, flags, factors{role: count}, tiles{role: [(axis,size,count)]}, pad{axis: extra})."""
    ins = [i for i in plot["instructions"] if "EinsumByDpe" in i["description"]]
    if len(ins) != 1:
        raise ValueError(f"EinsumByDpe 하나를 기대했지만 {len(ins)}개")
    text = ins[0]["description"]
    head = _HEAD.search(text)
    roles = {r: [(a, int(s), int(c)) for a, s, c in _ITEM.findall(body)] for r, body in _ROLE.findall(text)}
    if not head or not {"Cluster", "Pe"} <= set(roles):   # other axes are absent when the compiler does not split on them
        raise ValueError("tactic 형식을 해석하지 못함")
    cyc = re.search(r"cycles:\s*(\d+)", text)
    return dict(cycles=int(cyc.group(1)), flags=[f.strip() for f in head.group(1).split(",")],
                factors={r: prod(c for _, _, c in roles.get(r, [])) for r in ROLES}, tiles={r: roles.get(r, []) for r in ROLES},
                pad={a: int(p) for a, _, p in _PAD.findall(text)})


def load(path):
    return parse(json.load(open(path)))
