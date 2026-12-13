"""Quantization planner: which tensors to shrink, and how, to reach a memory target with the least expected damage.
Input is a tensor table ({name: {shape, dtype}}), read from safetensors headers; no weights are needed.
Unit = (role, layer). Moving a unit to a cheaper scheme saves bytes and costs `sens * err`; the damage of one quantized
tensor does not grow with its size, so large tensors give the most bytes per unit of damage (greedy by that ratio).
Priors live in quant_rules.json and are heuristics, not measurements. Plans are estimates until a run confirms them."""
import heapq
import json
import re
import struct
import urllib.request
from importlib.resources import files
from math import prod, sqrt

RULES = json.loads(files(__package__).joinpath("quant_rules.json").read_text())
DTYPE_BYTES = {"BF16": 2, "F16": 2, "F32": 4, "F64": 8, "I64": 8, "I32": 4, "I16": 2, "I8": 1, "U8": 1, "BOOL": 1, "F8_E4M3": 1, "F8_E5M2": 1}
LADDER = ["bf16", "int8w", "mxfp4"]          # default ladder, cheaper to the right; "host" is a separate branch for lookup tables
SHIPPED_LADDER = ["bf16", "fp8", "mxfp4"]    # only formats that SDK kernels exist for


def classify(name, shape):
    """-> (role, layer or None, rule). Vectors/scalars are never quantized."""
    # Qwen-Image DiT blocks are `transformer_blocks.N.` and its vision tower `blocks.N.`; without these the blocks
    # collapse into one unit per role and no single layer can be quantized alone.
    layer = re.search(r"(?:layers|transformer_blocks|blocks)\.(\d+)\.", name)
    for r in RULES["roles"]:
        if re.search(r["match"], name):
            if len(shape) <= 1 and not r.get("drop"):
                r = dict(r, never=True)
            return r["role"], int(layer.group(1)) if layer else None, r
    raise ValueError("no rule matched")  # unreachable: the last rule is ".*"


def units(table, n_layers=None):
    """Group the table into planning units with parameter counts and role rules."""
    out = {}
    for name, t in table.items():
        role, layer, rule = classify(name, t["shape"])
        comp = name.split("/", 1)[0] if "/" in name else ""   # component folder: transformer, text_encoder, ...
        u = out.setdefault((comp, role, layer), dict(component=comp, role=role, layer=layer, params=0, fixed_bytes=0, rule=rule, tensors=0))
        if u["rule"].get("never") and not rule.get("never"):   # a bias/norm vector came first: the unit's rule is the matrix's
            u["rule"] = rule
        n = prod(t["shape"])
        if t["dtype"] in ("BF16", "F16", "F32") and not rule.get("never"):
            u["params"] += n
        else:
            u["fixed_bytes"] += n * DTYPE_BYTES.get(t["dtype"], 2)   # integers, tiny or protected tensors stay as they are
        u["tensors"] += 1
    return list(out.values()), n_layers or 1 + max((u["layer"] for u in out.values() if u["layer"] is not None), default=0)


def _damage(u, scheme, n_layers):
    e = RULES["edge_layers"]
    edge = u["layer"] is not None and (u["layer"] < e["count"] or u["layer"] >= n_layers - e["count"])
    sens = u["rule"].get("sens_if_kept", u["rule"]["sens"])   # a dropped-role that is kept is not free to quantize
    return sens * (e["factor"] if edge else 1.0) * RULES["schemes"][scheme]["err"]


def _bytes(u, scheme):
    s = RULES["schemes"][scheme]
    return u["params"] * (s["bytes_per_param"] + s["scale_bytes_per_param"])


def plan(table, target_bytes, allow_4bit=False, allow_host=True, drop_mtp=True, drop_vision=True, shipped_only=False):
    """Greedy plan to bring NPU-resident bytes to `target_bytes`. Returns a dict; never raises for an unreachable target."""
    us, n_layers = units(table)
    ladder = SHIPPED_LADDER if shipped_only else LADDER
    state = {}
    for i, u in enumerate(us):
        dropped = u["rule"].get("drop") and ((u["role"] == "mtp" and drop_mtp) or (u["role"] == "vision" and drop_vision))
        state[i] = "drop" if dropped else "bf16"
    cur = lambda i: 0.0 if state[i] == "drop" else _bytes(us[i], state[i]) + us[i]["fixed_bytes"]
    total = lambda: sum(cur(i) for i in state)
    base = total()
    heap = []

    def push(i):
        u, s = us[i], state[i]
        if s == "drop" or u["rule"].get("never") or u["params"] == 0:
            return
        nxt = []
        if u["rule"].get("lookup") and allow_host and s == "bf16":
            nxt.append("host")
        if s in ladder:
            j = ladder.index(s) + 1
            if j < len(ladder) and (ladder[j] != "mxfp4" or allow_4bit):
                nxt.append(ladder[j])
        for n in nxt:
            saved = _bytes(u, s) - _bytes(u, n)
            dmg = max(_damage(u, n, n_layers) - _damage(u, s, n_layers), 1e-12)
            if saved > 0:
                heapq.heappush(heap, (-saved / dmg, i, n))

    for i in state:
        push(i)
    moves = []
    while total() > target_bytes and heap:
        _, i, n = heapq.heappop(heap)
        st = state[i]   # a queued move can be stale if the unit already moved
        if not ((n == "host" and st == "bf16") or (n in ladder and st in ladder and ladder.index(n) == ladder.index(st) + 1)):
            continue
        moves.append((i, st, n))
        state[i] = n
        push(i)
    if total() <= target_bytes:   # give back overshoot: undo the latest (worst damage per byte) moves that the target does not need
        for i, frm, to in reversed(moves):
            if state[i] == to:
                state[i] = frm
                if total() > target_bytes:
                    state[i] = to
    host = sum(_bytes(u, "bf16") for i, u in enumerate(us) if state[i] == "host")
    damage = sqrt(sum(_damage(us[i], state[i], n_layers) ** 2 for i in state if state[i] in RULES["schemes"]))
    roles = {}
    for i, u in enumerate(us):
        r = roles.setdefault(u["role"], dict(role=u["role"], params=0, bf16_bytes=0.0, plan_bytes=0.0, schemes={}, note=u["rule"].get("note", "")))
        r["params"] += u["params"]
        r["bf16_bytes"] += u["params"] * 2 + u["fixed_bytes"]
        r["plan_bytes"] += cur(i)
        r["schemes"][state[i]] = r["schemes"].get(state[i], 0) + 1
    final = total()
    return dict(feasible=final <= target_bytes, target_bytes=target_bytes, base_bytes=base, npu_bytes=final, host_bytes=host,
                bf16_bytes=sum(u["params"] * 2 + u["fixed_bytes"] for u in us), expected_damage=damage, n_layers=n_layers,
                options=dict(shipped_only=shipped_only, allow_4bit=allow_4bit, allow_host=allow_host, drop_mtp=drop_mtp, drop_vision=drop_vision),
                roles=sorted(roles.values(), key=lambda r: -r["bf16_bytes"]),
                units=[dict(component=u["component"], role=u["role"], layer=u["layer"], scheme=state[i], bytes=cur(i)) for i, u in enumerate(us)],
                basis="estimated: priors from quant_rules.json, not measured error")


def exec_mode(model_bytes, avail_bytes, ratio=0.5):
    """Where quantization happens. A model at most `ratio` of the available memory is quantized in memory and sent
    straight to the NPU (bf16 + quantized copy fit together); otherwise it is streamed shard by shard."""
    if model_bytes <= ratio * avail_bytes:
        return dict(mode="in_memory", reason=f"모델 {model_bytes / 2**30:.0f}GiB ≤ 가용 {avail_bytes / 2**30:.0f}GiB의 {ratio:.0%}: 디스크 저장 없이 메모리에서 양자화해 NPU로 전송")
    return dict(mode="stream_shards", reason=f"모델 {model_bytes / 2**30:.0f}GiB > 가용 {avail_bytes / 2**30:.0f}GiB의 {ratio:.0%}: 샤드 하나씩 읽어 양자화하고 바로 전송(전체를 메모리에 올리지 않음). 중간 결과를 디스크에 두려면 가용 디스크 확인 필요")


def table_from_json(path):
    return json.load(open(path))


def weight_files(paths, index):
    """The one set of weight files to count. Repos often ship the same weights twice (fp16 variant, consolidated or
    all-in-one file): per folder take what the index names, else the standard single file, else every file."""
    found = [p for p in paths if p.endswith(".safetensors")]
    if "model_index.json" in paths:   # diffusers: the weights are in the component folders, root files are copies
        found = [p for p in found if "/" in p]
    out = []
    for folder in sorted({p[:p.rfind("/") + 1] for p in found}):
        files = [p for p in found if p[:p.rfind("/") + 1] == folder]
        for std in ("model", "diffusion_pytorch_model"):
            if f"{folder}{std}.safetensors.index.json" in paths:
                files = sorted({folder + s for s in index(f"{folder}{std}.safetensors.index.json")["weight_map"].values()})
                break
            if f"{folder}{std}.safetensors" in files:
                files = [f"{folder}{std}.safetensors"]
                break
        out += sorted(files)
    return out


def fetch_hf_table(repo, revision="main", timeout=60):
    """Tensor table from the safetensors headers of a public Hugging Face repo (range reads, no weights downloaded).
    Reads subfolder layouts too (diffusers: transformer/, text_encoder/); see weight_files. Names are prefixed with their folder ("transformer/x") so same-named tensors in two folders stay apart."""
    base = f"https://huggingface.co/{repo}/resolve/{revision}/"
    get = lambda f, rng=None: urllib.request.urlopen(urllib.request.Request(base + f, headers={"Range": rng} if rng else {}), timeout=timeout).read()
    tree = json.loads(urllib.request.urlopen(f"https://huggingface.co/api/models/{repo}/tree/{revision}?recursive=true", timeout=timeout).read())
    shards = weight_files({x.get("path", "") for x in tree}, lambda f: json.loads(get(f)))
    if not shards:
        raise ValueError(f"{repo}: no .safetensors files")
    table = {}
    for s in shards:
        prefix = s.rsplit("/", 1)[0] + "/" if "/" in s else ""
        n = struct.unpack("<Q", get(s, "bytes=0-7"))[0]
        for k, v in json.loads(get(s, f"bytes=8-{7 + n}")).items():
            if k != "__metadata__":
                table[prefix + k] = dict(shape=v["shape"], dtype=v["dtype"], shard=s)
    return table
