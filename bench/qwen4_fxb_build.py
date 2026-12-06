"""Qwen4-35B-A3B as ONE fxbX native program (FuryNo5 TCL route) + a quantized external checkpoint, and a decode driver that runs it.
  qwen4_fxb_build.py quantize OUTDIR [layers=40]   HF -> OUTDIR/ckpt/*.safetensors (int8/bf16 per bench/qwen4_plan42.json), host assets
  qwen4_fxb_build.py export   OUTDIR [layers=40]   graph only (random shared weights) -> OUTDIR/qwen4-35b-a3b-42g.fxbx
  qwen4_fxb_build.py run      OUTDIR "prompt" [new=12] [layers=40]   load the package + checkpoint, decode on npu1
Needs the FuryNo5 checkout whose pointwise cast rule accepts int8 inputs (FN5=/root/dongjin/fn5-int8)."""
import json, os, sys, time
args = sys.argv[1:]
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "/root/dongjin/fastbench")
import qwen4_native as N
bf = torch.bfloat16
HERE = os.path.dirname(os.path.abspath(__file__))
PLAN = json.load(open(os.path.join(HERE, "qwen4_plan42.json")))
LMAX = 128
LM = "model.language_model."
LOG = lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True)


class Wrap(torch.nn.Module):
    def __init__(self, name, inner):
        super().__init__(); self.name = name; self.add_module(name, inner)
    def forward(self, *a): return getattr(self, self.name)(*a)


def layer_names(i):
    ap = f"{LM}layers.{i}."
    lin = i % 4 != 3
    hcn = lambda kind: dict(hn=f"{ap}{kind}_hyper_connection.hc_norm.weight", hd=f"{ap}{kind}_hyper_connection.input_mix_weight_down.weight",
                            hu=f"{ap}{kind}_hyper_connection.input_mix_weight_up.weight", hb=f"{ap}{kind}_hyper_connection.block_inject_weight.weight")
    if lin:
        an = {k: ap + "linear_attn." + v for k, v in dict(qkv="in_proj_qkv.weight", z="in_proj_z.weight", o="out_proj.weight", a="in_proj_a.weight", b="in_proj_b.weight",
                                                          A="A_log", dt="dt_bias", cw="conv1d.weight", nw="norm.weight").items()}
    else:
        an = {k: ap + "self_attn." + v for k, v in dict(q="q_proj.weight", k="k_proj.weight", v="v_proj.weight", o="o_proj.weight", qn="q_norm.weight", kn="k_norm.weight").items()}
    mn = {k: ap + "mlp." + v for k, v in dict(gu="experts.gate_up_proj", dn="experts.down_proj", gate="gate.weight", sg="shared_expert.gate_proj.weight", su="shared_expert.up_proj.weight",
                                               sd="shared_expert.down_proj.weight", seg="shared_expert_gate.weight").items()}
    return lin, an, hcn("attn"), hcn("mlp"), mn


def layer_load(i, P, threads=4):
    lin, an, ha, hm, mn = layer_names(i)
    names = list(an.values()) + list(ha.values()) + list(hm.values()) + list(mn.values())
    return P.fetch_many(names, threads)


def layer_modules(i, got):
    """the three modules of layer i built (and quantized) from fetched real weights, wrapped under their entry names"""
    from qwen4_native import NExperts, NExperts8
    lin, an, ha, hm, mn = layer_names(i)
    pick = lambda d: {k: got[v] for k, v in d.items()}
    A = (N.NLin if lin else N.NFull)(pick(an), pick(ha)).eval()
    R = N.NRouter(dict(gate=got[mn["gate"]]), pick(hm)).eval()
    Ew = dict(gu=got[mn["gu"]], dn=got[mn["dn"]], sg=got[mn["sg"]], su=got[mn["su"]], sd=got[mn["sd"]], seg=got[mn["seg"]])
    E = (NExperts8 if PLAN["experts"][str(i)] == "int8w" else NExperts)(Ew).eval()
    return Wrap(f"a{i}", A), Wrap(f"r{i}", R), Wrap(f"e{i}", E)


def quantize(out, n_layers, workers=10, mem_gib=40):
    """FuryFast pipeline (furyfast_core.qpipe): `workers` threads each load -> quantize -> save one layer; bytes in flight stay under mem_gib."""
    import qwen4_port as P
    from safetensors.torch import save_file
    sys.path.insert(0, os.path.join(HERE, ".."))
    from furyfast_core import qpipe
    os.makedirs(out + "/ckpt", exist_ok=True); os.makedirs(out + "/host", exist_ok=True)
    torch.set_num_threads(max(1, (os.cpu_count() or 8) // workers))
    hm = LM + "hyper_connection_mixer."
    head_names = [hm + v for v in ("hc_norm.weight", "input_mix_weight_down.weight", "input_mix_weight_up.weight")] + ["lm_head.weight"]
    ple_names = {k: f"{LM}layers.1.ple.{v}" for k, v in dict(kp="key_proj.weight", vp="value_proj.weight", nk="norm_key.weight", nq="norm_query.weight", nc="norm_conv.weight", cv="conv1d.weight").items()}

    def load(item):
        if item == "head":
            return P.fetch_many(head_names, 4)
        if item == "host":
            return P.fetch_many([LM + "embed_tokens.weight"] + list(ple_names.values()), 4)
        return layer_load(item, P)

    def process(item, got):
        if item == "head":
            h = N.NHead(dict(lm=got["lm_head.weight"], hn=got[hm + "hc_norm.weight"], hd=got[hm + "input_mix_weight_down.weight"], hu=got[hm + "input_mix_weight_up.weight"])).eval()
            return Wrap("head", h).state_dict()
        if item == "host":
            return {"embed": got[LM + "embed_tokens.weight"], **{"ple_" + k: got[v] for k, v in ple_names.items()}}
        t = {}
        for m in layer_modules(item, got):
            t.update(m.state_dict())
        return t

    def save(item, tensors):
        path = {"head": out + "/ckpt/head.safetensors", "host": out + "/host/host.safetensors"}.get(item, f"{out}/ckpt/L{item:02d}.safetensors" if isinstance(item, int) else None)
        save_file({k: v.detach().contiguous() for k, v in tensors.items()}, path)
        return sum(v.numel() * v.element_size() for v in tensors.values())

    size = lambda item: int(5.5 * 2**30) if isinstance(item, int) else 2 * 2**30   # bytes alive per item: fetched bf16 + quantized copy + temporaries
    items = list(range(n_layers)) + ["head", "host"]
    res = qpipe.run(items, load, process, save, workers=workers, mem_budget=mem_gib * 2**30, size=size,
                    on_done=lambda it, info, t: LOG(f"{it} saved {info / 2**20:.0f} MiB at {t:.0f}s"))
    LOG(f"quantize done in {res['seconds']:.0f}s with {workers} threads; peak in-flight estimate {res['peak_bytes'] / 2**30:.0f} GiB")


def entry_specs(n_layers):
    """export entries; one random shared module per type is reused (planner keys weights by target name, graphs ignore values)"""
    g = torch.Generator().manual_seed(0)
    r = lambda *s: (torch.randn(*s, generator=g) * 0.02).to(bf)
    z = lambda *s: torch.zeros(*s, dtype=bf)
    hcw = lambda: dict(hn=r(8192), hd=r(256, 8192), hu=r(8192, 256), hb=r(4, 8192))
    ew = lambda: dict(gu=r(256, 1024, 2048), dn=r(256, 2048, 512), sg=r(512, 2048), su=r(512, 2048), sd=r(2048, 512), seg=r(1, 2048))
    shared = dict(
        lin=N.NLin(dict(qkv=r(8192, 2048), z=r(4096, 2048), o=r(2048, 4096), a=r(32, 2048), b=r(32, 2048), A=r(32), dt=r(32), cw=r(8192, 1, 4), nw=r(128)), hcw()).eval(),
        full=N.NFull(dict(q=r(8192, 2048), k=r(512, 2048), v=r(512, 2048), o=r(2048, 4096), qn=r(256), kn=r(256)), hcw()).eval(),
        router=N.NRouter(dict(gate=r(256, 2048)), hcw()).eval(), e8=N.NExperts8(ew()).eval(), e16=N.NExperts(ew()).eval())
    h0 = z(1, 8192)
    spec = {}
    for i in range(n_layers):
        lin = i % 4 != 3
        a = Wrap(f"a{i}", shared["lin" if lin else "full"])
        spec[f"a{i}"] = dict(model=a, example_inputs=(h0, z(3, 8192), z(32, 128, 128)) if lin else (h0, z(2, LMAX, 256), z(2, LMAX, 256), z(LMAX, 1), z(LMAX, 1) + 1, z(1, LMAX), z(1, 64), z(1, 64)),
                             state_inputs={1: f"a{i}.s0", 2: f"a{i}.s1"}, state_updates={f"a{i}.s0": 1, f"a{i}.s1": 2})
        spec[f"r{i}"] = dict(model=Wrap(f"r{i}", shared["router"]), example_inputs=(h0,))
        if PLAN["experts"][str(i)] == "int8w":
            spec[f"e{i}"] = dict(model=Wrap(f"e{i}", shared["e8"]), example_inputs=(h0, z(1, 2048), z(1, 4), z(1, 256), z(1, 1)),
                                 state_inputs={4: f"e{i}.tick"}, state_updates={f"e{i}.tick": 1})
        else:
            spec[f"e{i}"] = dict(model=Wrap(f"e{i}", shared["e16"]), example_inputs=(h0, z(1, 2048), z(1, 4), z(1, 256)))
    spec["head"] = dict(model=Wrap("head", N.NHead(dict(lm=r(248320, 2048), hn=r(8192), hd=r(256, 8192), hu=r(8192, 256))).eval()), example_inputs=(h0,))
    return spec


def export(out, n_layers):
    from tplmachine.execution_program import export_program
    pkg = f"{out}/qwen4-35b-a3b-42g.fxbx"
    if os.path.exists(pkg):
        os.remove(pkg)
    t0 = time.time()
    res = export_program(entry_specs(n_layers), pkg, compile_workers=2,
                         source_metadata=dict(model="Qwen/Qwen4-35B-A3B", plan="bench/qwen4_plan42.json", note="host steps: embedding, n-gram PLE (layer 1), top-8 routing, argmax"))
    LOG("export", json.dumps({k: v for k, v in res.items() if k not in ("package", "entries")}), f"{time.time() - t0:.0f}s")
    json.dump({k: v for k, v in res.items() if k != "package"}, open(out + "/export_result.json", "w"), indent=1, default=str)


def run(out, prompt, n_new, n_layers):
    import qwen4_port as P
    from fxbex.execution_fxb import ExecutionFXB
    from fxbex.checkpoint import SafeTensorWeights
    from safetensors.torch import load_file
    from tokenizers import Tokenizer
    tok = Tokenizer.from_str(P._get("tokenizer-compat/tokenizer.json", "bytes=0-").decode())
    ids = tok.encode(prompt).ids
    host = load_file(out + "/host/host.safetensors")
    embed = host["embed"]
    ple = P.PLE.__new__(P.PLE)
    ple.w = {k: host["ple_" + k].float() for k in ("kp", "vp", "nk", "nq", "nc", "cv")}
    ple.hist = torch.zeros(9, 8192)
    import glob
    files = sorted(glob.glob(out + "/ckpt/*.safetensors"))
    weights = SafeTensorWeights(out + "/ckpt")
    t0 = time.time()
    with ExecutionFXB(f"{out}/qwen4-35b-a3b-42g.fxbx", weights=weights, max_request_states=1) as m:
        LOG("loaded", f"{time.time() - t0:.0f}s", getattr(m, "load_stats", ""))
        toks, outs, tt = [], [], []
        for pos in range(len(ids) + n_new - 1):
            toks.append(ids[pos] if pos < len(ids) else outs[-1])
            t1 = time.time()
            h = embed[toks[-1]][None].repeat(1, 4).to(bf)
            oh = torch.zeros(LMAX, 1, dtype=bf); oh[pos] = 1
            mk = torch.full((1, LMAX), -1e4, dtype=bf); mk[0, :pos + 1] = 0
            f = pos * (1.0 / (1e7 ** (torch.arange(0, 64, 2).float() / 64))); e = torch.cat([f, f])
            c, s = e.cos()[None].to(bf), e.sin()[None].to(bf)
            for i in range(n_layers):
                if i == 1:
                    h = (h.float() + ple(h, toks).float()).to(bf)
                lin = i % 4 != 3
                h = m.run(f"a{i}", (h,) if lin else (h, oh, 1 - oh, mk, c, s))
                h = h[0] if isinstance(h, (list, tuple)) else h
                probs, x, inj = m.run(f"r{i}", (h,))
                v, ix = probs.float().topk(8, -1)
                dense = torch.zeros(1, 256).scatter(1, ix, v / v.sum(-1, keepdim=True)).to(bf)
                h = m.run(f"e{i}", (h, x, inj, dense))
                h = h[0] if isinstance(h, (list, tuple)) else h
            lg = m.run("head", (h,))
            lg = (lg[0] if isinstance(lg, (list, tuple)) else lg).float()[0]
            if pos >= len(ids) - 1:
                outs.append(int(lg.argmax())); tt.append(time.time() - t1)
                LOG("token", outs[-1], repr(tok.decode(outs)), f"{tt[-1] * 1000:.0f}ms")
    print(json.dumps(dict(prompt=prompt, output=tok.decode(outs), ids=outs, ms_per_token=sum(tt) / len(tt) * 1000)), flush=True)


if __name__ == "__main__":
    cmd, out = args[0], os.path.abspath(args[1])
    if cmd == "quantize":
        quantize(out, int(args[2]) if len(args) > 2 else 40, int(args[3]) if len(args) > 3 else 10)
    elif cmd == "export":
        os.makedirs(out, exist_ok=True)
        export(out, int(args[2]) if len(args) > 2 else 40)
    elif cmd == "run":
        run(out, args[2], int(args[3]) if len(args) > 3 else 12, int(args[4]) if len(args) > 4 else 40)
