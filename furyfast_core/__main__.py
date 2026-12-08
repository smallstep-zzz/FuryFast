"""furyfast CLI. `serve` starts the web UI (FHA launches this); the other commands talk to a running server so shell-only agents get the same data as the MCP tools."""
import argparse
import json
import os
import sys
import urllib.request as ur

from .server import serve

URL = os.environ.get("FURYFAST_URL", "http://127.0.0.1:18931")


def call(path, body=None):
    req = ur.Request(URL + path, None if body is None else json.dumps(body).encode(), {"X-FuryFast": "1"})
    try:
        return json.load(ur.urlopen(req, timeout=60))
    except ur.HTTPError as e:
        return json.load(e)


def main(argv=None):
    p = argparse.ArgumentParser(prog="furyfast")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve", help="웹 UI와 에이전트 API 시작"); s.add_argument("--port", type=int, default=18931); s.add_argument("--program")
    c = sub.add_parser("context", help="변경분만 읽기"); c.add_argument("--since", type=int)
    d = sub.add_parser("discover", help="발견 요약"); d.add_argument("--tol", default="1e-4")
    sub.add_parser("llm-queue", help="LLM 판단이 필요한 항목").add_argument("--tol", default="1e-4")
    e = sub.add_parser("experiments"); e.add_argument("--status")
    k = sub.add_parser("claim", help="대기 중인 실험 하나 가져오기"); k.add_argument("--agent", default="cli"); k.add_argument("--id")
    m = sub.add_parser("measure", help="연산별 측정값(μs) 입력: furyfast measure mm_1=80 mm_2=79"); m.add_argument("pairs", nargs="+")
    dc = sub.add_parser("decide", help="llm-queue 항목에 대한 판단 기록"); dc.add_argument("key"); dc.add_argument("decision"); dc.add_argument("--reason", default=""); dc.add_argument("--agent", default="cli")
    lg = sub.add_parser("ledger", help="이전 행렬곱 실측 JSON 목록 등록"); lg.add_argument("file")
    qt = sub.add_parser("quant-table", help="양자화 계획용 텐서 표 적재(공개 HF 저장소의 헤더만 읽음): furyfast quant-table Qwen/Qwen4-35B-A3B"); qt.add_argument("repo", nargs="?"); qt.add_argument("--file")
    qp = sub.add_parser("quant-plan", help="양자화 계획 보기/설정. 예: furyfast quant-plan --target-gib 40 --avail-gib 100")
    for f in ("target-gib", "avail-gib", "card-gib", "reserve-gib"):
        qp.add_argument("--" + f, type=float)
    for f in ("allow-4bit", "allow-host", "drop-mtp", "drop-vision", "shipped-only"):
        qp.add_argument("--" + f, choices=("true", "false"))
    qp.add_argument("--full", action="store_true", help="레이어별 단위 전체 출력")
    sp = sub.add_parser("split-plan", help="큰 어텐션을 질의 묶음으로 나눌 계획(FuryNo5가 캡처 때 적용). 예: furyfast split-plan --calls calls.json --budget-mib 1024 --out split_plan.json")
    sp.add_argument("--calls", required=True); sp.add_argument("--budget-mib", type=float, default=1024); sp.add_argument("--out")
    pf = sub.add_parser("profile", help="FuryNo5 device-profile JSON 등록"); pf.add_argument("target"); pf.add_argument("file")
    r = sub.add_parser("result", help="실험 결과 제출"); r.add_argument("id"); r.add_argument("--agent", default="cli"); r.add_argument("--tol", default="1e-4")
    r.add_argument("--latency-us", type=float); r.add_argument("--rel-error", type=float); r.add_argument("--compile-failed", action="store_true"); r.add_argument("--log", default="")
    a = p.parse_args(argv)
    if a.cmd == "serve":
        srv, url = serve(a.port, a.program)
        print(json.dumps(dict(url=url)), flush=True)      # a launcher reads this line to learn the port
        srv.serve_forever()
        return
    def quant_plan():
        body = {k: (v == "true" if k.startswith(("allow", "drop", "shipped")) else v) for k, v in
                ((f, getattr(a, f.replace("-", "_"))) for f in ("target-gib", "avail-gib", "card-gib", "reserve-gib", "allow-4bit", "allow-host", "drop-mtp", "drop-vision", "shipped-only")) if v is not None}
        r = call("/api/quant/settings", {k.replace("-", "_"): v for k, v in body.items()}) if body else call("/api/quant")
        if r.get("plan") and not a.full:
            r["plan"].pop("units")
        return r

    def quant_table():
        if a.file:
            return call("/api/quant/table", dict(table=json.load(open(a.file)), name=os.path.basename(a.file)))
        return call("/api/quant/table", dict(repo=a.repo))

    if a.cmd == "split-plan":   # offline: reads recorded shapes, needs no server
        from .split import main as split_main
        out = split_main(["--calls", a.calls, "--budget-mib", str(a.budget_mib)] + (["--out", a.out] if a.out else []))
        json.dump(out, sys.stdout, ensure_ascii=False); print()
        return
    out = {"quant-plan": quant_plan, "quant-table": quant_table, "context": lambda: call("/api/context" + (f"?since={a.since}" if a.since is not None else "")),
           "discover": lambda: call(f"/api/discover?tol={a.tol}"), "llm-queue": lambda: call(f"/api/discover?tol={a.tol}").get("llm_queue"),
           "experiments": lambda: call("/api/experiments" + (f"?status={a.status}" if a.status else "")),
           "measure": lambda: call("/api/measure", dict(bulk={k: float(v) / 1e6 for k, v in (x.split("=") for x in a.pairs)})),
           "decide": lambda: call("/api/decisions", dict(key=a.key, decision=a.decision, reason=a.reason, agent=a.agent)),
           "ledger": lambda: call("/api/ledger", dict(records=json.load(open(a.file)))),
           "profile": lambda: call("/api/profile", dict(target=a.target, profile=json.load(open(a.file)))),
           "claim": lambda: call("/api/experiments/claim", dict(agent=a.agent, id=a.id)),
           "result": lambda: call("/api/experiments/result", dict(id=a.id, agent=a.agent, tol=a.tol, result=(
               dict(compile_ok=False, log=a.log) if a.compile_failed else dict(compile_ok=True, latency_s=a.latency_us / 1e6, rel_error=a.rel_error))))}[a.cmd]()
    json.dump(out, sys.stdout, ensure_ascii=False)
    print()


if __name__ == "__main__":
    main()
