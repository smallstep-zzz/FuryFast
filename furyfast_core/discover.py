"""Discovery engine: per-op time with provenance + uncertainty, then findings, a measurement plan and an LLM queue.
Rules only; nothing here calls an LLM. Numbers are predicted unless a measurement was given."""
import hashlib

from .ir import load, nbytes
from . import calibrate as C
from .optimize import BASE, PRECISIONS, TILES, compile_risk, ideal_s, op_cost
from .risks import RULES, check

NEGLIGIBLE = 0.02      # share of total below which an unmeasured op is a fixed cost
MEASURE_MIN = 0.05     # share of total that is still uncertain before measuring is worth it
SPREAD = {"matmul": 0.4, "other": 0.25}   # shortcut: assumed prediction error, calibrate from measurements
ELEMENTWISE = ("add", "relu")


def discover(src, hw, meas, tol, decisions=None, ledger=None):
    prog, T = load(src)
    ops = prog["program"]["operations"]
    base = prog.get("strategy", BASE)
    sig = lambda o: (o["op"], tuple(T[i] for i in o["inputs"]))
    groups = {}
    for o in ops:
        groups.setdefault(sig(o), []).append(o)
    gid = {o["id"]: g for g, os_ in enumerate(groups.values()) for o in os_}
    glist = list(groups.values())

    est = {}
    for o in ops:
        i = o["id"]
        pred, _ = op_cost(o, T, base, hw)
        peer = next((meas[x["id"]] for x in glist[gid[i]] if x["id"] in meas), None)
        cal = note = None
        sp = SPREAD["matmul" if o["op"] == "matmul" else "other"]
        if i in meas:
            mid, lo, hi, src_ = meas[i], meas[i] * .97, meas[i] * 1.03, "measured"
        elif peer is not None:
            mid, lo, hi, src_ = peer, peer * .9, peer * 1.1, "inferred"
        else:
            mid, lo, hi, src_ = pred, pred * (1 - sp), pred * (1 + sp), "predicted"
            cal = C.predict(o, T, base, hw, ledger) if o["op"] == "matmul" else None
            if cal:
                mid, lo, hi = cal["mid"], cal["lo"], cal["hi"]
            elif o["op"] == "matmul" and ledger:
                note = C.why(ledger, base["precision"])
        st = C.structure(o, T, base, hw) if o["op"] == "matmul" else None
        est[i] = dict(structure=st, calibration_note=note, calibration=cal if src_ == "predicted" and o["op"] == "matmul" else None, id=i, op=o["op"], shape=list(T[o["output"]][0]), group=gid[i], count=len(glist[gid[i]]),
                      mid=mid, lo=lo, hi=hi, source=src_, pred=pred, ideal=ideal_s(o, T, base, hw))
    tot = sum(e["mid"] for e in est.values())
    for e in est.values():
        if e["source"] == "predicted" and e["count"] * e["hi"] < NEGLIGIBLE * tot:
            e.update(source="fixed", lo=e["mid"], hi=e["mid"])
        e["efficiency"] = min(1.0, e["ideal"] / e["mid"])
    tlo, tmid, thi = (sum(e[k] for e in est.values()) for k in ("lo", "mid", "hi"))
    for e in est.values():
        e["share"] = e["mid"] / tmid

    F = []
    rep = lambda g: est[g[0]["id"]]

    for g in glist:                                    # headroom: slow, or fast but improvable
        e, n = rep(g), len(g)
        lo, hi = n * max(0, e["lo"] - e["ideal"]), n * max(0, e["hi"] - e["ideal"])
        if e["efficiency"] < 0.5 and hi > 0.03 * tmid:
            F.append(dict(type="headroom", nodes=[o["id"] for o in g], save_lo=lo, save_hi=hi, rank=hi,
                          basis="measured" if e["source"] in ("measured", "inferred") else "estimated",
                          title=f"{e['op']} {e['shape']} ×{n}: 이상적 시간 대비 {e['efficiency']:.0%}",
                          detail=f"현재 {e['mid']*1e6:.1f}μs, 롤라인 하한 {e['ideal']*1e6:.1f}μs ({e['source']})"))
        if n >= 2:
            F.append(dict(type="repeat", nodes=[o["id"] for o in g], save_lo=None, save_hi=None, rank=n * e["mid"],
                          basis="proven", title=f"{e['op']} {e['shape']} 동일 모양 ×{n}",
                          detail=f"전체의 {n * e['share']:.0%}. 대표 1개만 측정·최적화하면 {n}개에 적용"))

    users = {}
    for o in ops:
        for i in o["inputs"]:
            users.setdefault(i, []).append(o)
    pairs = {}
    for a in ops:                                      # fuse producer with its only elementwise consumer
        us = users.get(a["output"], [])
        if len(us) == 1 and us[0]["op"] in ELEMENTWISE and a["output"] not in prog["program"]["outputs"]:
            pairs.setdefault((sig(a), sig(us[0])), []).append((a, us[0]))
    for ps in pairs.values():
        a, b = ps[0]
        s = 2 * nbytes(*T[a["output"]]) / hw["hbm_bytes_per_s"] * len(ps)
        F.append(dict(type="replace", nodes=[o["id"] for p in ps for o in p], save_lo=s * .5, save_hi=s, rank=s,
                      basis="estimated", title=f"{a['op']}+{b['op']} 융합 ×{len(ps)}",
                      detail="중간 텐서의 쓰기·읽기를 없앰 (HBM 왕복 제거)"))

    for g in glist:                                    # precision trade-off per group
        o, e, n = g[0], rep(g), len(g)
        if o["op"] != "matmul":
            continue
        opts = []
        for prec in ("bf16_acc32", "bf16"):
            st = dict(base, precision=prec)
            if compile_risk(o, T, st, hw) == "fail":
                continue
            lat, err = op_cost(o, T, st, hw)
            d = (e["pred"] - lat) * (e["mid"] / e["pred"])      # scale by measured/predicted bias
            if d > 0:
                opts.append(dict(prec=prec, err=err, d=d))
        if not opts:
            continue
        ok = [x for x in opts if x["err"] <= tol]
        x = max(ok, key=lambda x: x["d"]) if ok else min(opts, key=lambda x: x["err"])
        s_hi = n * x["d"] * 1.4
        if s_hi > 0.03 * tmid:
            F.append(dict(type="tradeoff", nodes=[q["id"] for q in g], save_lo=n * x["d"] * .6, save_hi=s_hi, rank=s_hi,
                          basis="estimated", blocked=not ok, prec=x["prec"], err=x["err"],
                          title=f"{o['op']} ×{n} → {x['prec']}: {n * x['d'] * 1e6:.1f}μs 절감, 오차 {x['err']:.1e}"
                                + ("" if ok else f" (허용 {tol:.0e} 초과: 차단)"),
                          detail=f"효율 {x['d'] / x['err']:.2e} s/오차" if ok else "허용 오차를 완화해야 적용 가능"))

    for g in glist:                                    # compile-failure forecast with reasons and workarounds
        o = g[0]
        if o["op"] != "matmul":
            continue
        rs = check(o, T, base, hw, tol)
        bad = [f"{p}/{t[0]}x{t[1]}x{t[2]}" for p in PRECISIONS for t in TILES
               if compile_risk(o, T, dict(base, precision=p, tile=list(t)), hw) == "fail"]
        for r in rs:
            F.append(dict(type="compile", nodes=[q["id"] for q in g], save_lo=None, save_hi=None, rule=r["rule"], severity=r["level"],
                          rank={"fail": tmid, "risk": tmid * .5, "info": 1e-9}[r["level"]],
                          basis="proven" if RULES[r["rule"]]["kind"] == "proven" else "documented",
                          title=RULES[r["rule"]]["title"], detail=r["reason"], workaround=r["workaround"], source=RULES[r["rule"]]["source"]))
        if bad and not any(r["level"] == "fail" for r in rs):
            F.append(dict(type="compile", nodes=[q["id"] for q in g], save_lo=None, save_hi=None, rank=1e-9, severity="info", rule="local-mem",
                          basis="proven", title="일부 타일 후보는 컴파일 실패 예상", detail="실패 예상: " + ", ".join(bad),
                          workaround=dict(status="verified", text="후보 생성에서 제외됨", patch=None), source=RULES["local-mem"]["source"]))

    prod = {o["output"]: o["id"] for o in ops}          # dependency schedule (ASAP, unlimited overlap) -- not a measurement
    pos = {o["id"]: i for i, o in enumerate(ops)}
    deps = {o["id"]: sorted({prod[i] for i in o["inputs"] if i in prod}, key=pos.get) for o in ops}
    lanes, edges = [], []
    for o in ops:
        i = o["id"]
        est[i]["start"] = max((est[d]["start"] + est[d]["mid"] for d in deps[i]), default=0.0)
        end = est[i]["start"] + est[i]["mid"]
        lane = next((k for k, e in enumerate(lanes) if e <= est[i]["start"] + 1e-15), len(lanes))
        lanes[lane:lane + 1] = [end]
        est[i]["lane"] = lane
        edges += [dict(src=d, dst=i, skip=pos[i] - pos[d] > 1 and len(users.get(ops[pos[d]]["output"], [])) > 1) for d in deps[i]]  # skip = long-lived fan-out (residual)
    critical = max(e["start"] + e["mid"] for e in est.values())
    last_use = {}
    for o in ops:
        for t in o["inputs"]:
            last_use[t] = pos[o["id"]]
    live = []
    for k, o in enumerate(ops):                          # intermediates alive at step k (outputs stay alive)
        live.append(sum(nbytes(*T[t]) for t, pr in ((t, pos[prod[t]]) for t in prod)
                        if pr <= k <= (len(ops) if t in prog["program"]["outputs"] else last_use.get(t, pr))))
    peak = max(range(len(ops)), key=live.__getitem__)
    if tmid - critical > 0.03 * tmid:
        F.append(dict(type="parallel", nodes=[o["id"] for o in ops if est[o["id"]]["lane"] > 0], save_lo=0.0, save_hi=tmid - critical,
                      rank=tmid - critical, basis="estimated",
                      title=f"독립 가지 {len(lanes)}줄: 직렬 {tmid*1e6:.1f}μs → 임계경로 {critical*1e6:.1f}μs",
                      detail="하드웨어가 겹쳐 실행할 수 있을 때만 이득(하한 0). 컴파일러 스케줄과 측정으로 확인 필요"))

    F.sort(key=lambda f: -f["rank"])
    for k, f in enumerate(F):
        f["id"] = f"F{k + 1}"

    covered = {n for f in F if f["type"] in ("replace", "tradeoff") for n in f["nodes"]}
    Q = []
    for f in F:
        if f["type"] == "tradeoff" and (f["blocked"] or tol / 3 <= f["err"] <= tol * 3):
            Q.append(dict(finding=f["id"], question=f"허용 오차 {tol:.0e} 경계: {f['prec']} 오차 {f['err']:.1e}를 이 노드군({len(f['nodes'])}개)에 허용해도 되는가?",
                          context=f"nodes={f['nodes']} save={f['save_lo']*1e6:.1f}~{f['save_hi']*1e6:.1f}μs err={f['err']:.1e} tol={tol:.0e}"))
        if f["type"] == "headroom" and not covered & set(f["nodes"]) and f["save_hi"] > 0.1 * tmid:
            e = est[f["nodes"][0]]
            Q.append(dict(finding=f["id"], question=f"규칙으로 줄일 수 없는 큰 여유({e['efficiency']:.0%}): 다른 타일·배치·분할 전략이 있는가?",
                          context=f"{e['op']} {e['shape']} ×{len(f['nodes'])} strategy={base} cur={e['mid']*1e6:.1f}μs ideal={e['ideal']*1e6:.1f}μs"))

    for f in F:
        if f["type"] == "compile" and f["severity"] in ("fail", "risk") and f["workaround"]["status"] == "none":
            Q.append(dict(finding=f["id"], question=f"{f['title']}: 등록된 회피법이 없음. 새 전략을 제안할 수 있는가?", context=f"nodes={f['nodes']} reason={f['detail']}"))
    for q in Q:                                        # an LLM gets the mechanical workarounds for the same nodes
        src_f = next(x for x in F if x["id"] == q["finding"])
        w = [f"{f['rule']}: {f['workaround']['text']} patch={f['workaround']['patch']}" for f in F
             if src_f["type"] in ("headroom", "compile") and f["type"] == "compile" and f["workaround"]["patch"] and set(f["nodes"]) & set(src_f["nodes"])]
        if w:
            q["context"] += " | 알려진 회피법: " + "; ".join(w)
    for q in Q:                                        # stable key (finding ids shift as measurements arrive)
        q["key"] = hashlib.sha1(q["question"].encode()).hexdigest()[:8]
        q["decision"] = (decisions or {}).get(q["key"])
    plan, skip = [], []
    for g in glist:
        e, n = rep(g), len(g)
        names = [o["id"] for o in g]
        if e["source"] == "predicted":
            frac = n * (e["hi"] - e["lo"]) / tmid
            (plan if frac >= MEASURE_MIN else skip).append(dict(nodes=names, value=frac, cost_s=hw["measure_overhead_s"],
                reason=f"불확실성이 전체의 {frac:.0%}" + (f", 대표 1개로 {n}개 추론" if n > 1 else "")) if frac >= MEASURE_MIN
                else dict(nodes=names, reason=f"불확실성이 전체의 {frac:.0%}로 작음 → 예측 유지"))
        else:
            skip.append(dict(nodes=names, reason={"measured": "이미 측정됨", "inferred": "대표 측정에서 추론", "fixed": f"전체의 {e['share']*n:.0%}: 고정비용으로 처리"}[e["source"]]))
    plan.sort(key=lambda p: -p["value"])
    return dict(
        summary=dict(total=dict(lo=tlo, mid=tmid, hi=thi), critical_s=critical, peak_live=dict(bytes=live[peak], step=ops[peak]["id"]), n_ops=len(ops), n_findings=len(F), n_llm=sum(q["decision"] is None for q in Q),
                     measured_share=sum(e["mid"] for e in est.values() if e["source"] in ("measured", "inferred")) / tmid,
                     measure_cost_plan_s=len(plan) * hw["measure_overhead_s"], measure_cost_all_s=len(ops) * hw["measure_overhead_s"]),
        ops=list(est.values()), edges=edges, findings=F, llm_queue=Q, measure_plan=plan, skip=skip)
