"""furyfast CLI. `serve` starts the web UI (FHA launches this); the other commands talk to a running server so shell-only agents get the same data as the MCP tools."""
import argparse
import json
import os
import sys
import urllib.request as ur

from .server import serve

URL = os.environ.get("FURYFAST_URL", "http://127.0.0.1:18931")


def call(path, body=None):
    req = ur.Request(URL + path, None if body is None else json.dumps(body).encode())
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
    r = sub.add_parser("result", help="실험 결과 제출"); r.add_argument("id"); r.add_argument("--agent", default="cli"); r.add_argument("--tol", default="1e-4")
    r.add_argument("--latency-us", type=float); r.add_argument("--rel-error", type=float); r.add_argument("--compile-failed", action="store_true"); r.add_argument("--log", default="")
    a = p.parse_args(argv)
    if a.cmd == "serve":
        srv, url = serve(a.port, a.program)
        print(json.dumps(dict(url=url)), flush=True)      # a launcher reads this line to learn the port
        srv.serve_forever()
        return
    out = {"context": lambda: call("/api/context" + (f"?since={a.since}" if a.since is not None else "")),
           "discover": lambda: call(f"/api/discover?tol={a.tol}"), "llm-queue": lambda: call(f"/api/discover?tol={a.tol}").get("llm_queue"),
           "experiments": lambda: call("/api/experiments" + (f"?status={a.status}" if a.status else "")),
           "claim": lambda: call("/api/experiments/claim", dict(agent=a.agent, id=a.id)),
           "result": lambda: call("/api/experiments/result", dict(id=a.id, agent=a.agent, tol=a.tol, result=(
               dict(compile_ok=False, log=a.log) if a.compile_failed else dict(compile_ok=True, latency_s=a.latency_us / 1e6, rel_error=a.rel_error))))}[a.cmd]()
    json.dump(out, sys.stdout, ensure_ascii=False)
    print()


if __name__ == "__main__":
    main()
