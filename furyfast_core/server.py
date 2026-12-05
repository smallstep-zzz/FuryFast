"""Agent workspace API (stdlib). Small incremental context instead of screenshots; tools found by search."""
import json, time
from http.server import BaseHTTPRequestHandler, HTTPServer
from importlib.resources import files
from urllib.parse import urlparse, parse_qs

from .analyze import analyze
from .discover import discover
from .ir import IRError
from . import experiments as X, models as M
from .optimize import candidates, select

TOOLS = [  # name, summary, needs LLM?
    ("analyze_program", "static findings (proven/estimated) for the loaded program", False),
    ("generate_candidates", "strategies with predicted latency/error", False),
    ("select_candidates", "Pareto front within the accuracy tolerance", False),
    ("choose_strategy", "pick between Pareto points or propose new strategies", True),
]
HW = json.loads(files(__package__).joinpath("hardware.json").read_text())
S = dict(rev=0, prog=None, sel=None, meas={}, agents={})
CONTRACT = dict(
    workflow=["get_context(since) 로 변경만 읽기", "claim_experiment() 로 대기 중인 실험 한 개 가져오기", "요청서의 variant·measure·guardrails 대로 NPU 서버에서 실행", "submit_result() 로 결과 반환(컴파일 실패면 log 포함)", "llm_queue() 의 항목만 판단하고, 규칙으로 풀리는 것은 직접 처리하지 않기"],
    rules=["예측·스케줄 값을 측정값으로 보고하지 않는다", "첫 호출은 통계에서 제외", "공유 서버는 fury run 공유 모드로 한 번에 하나", "수치 검사 실패 시 기존 유지"])


def _bump():
    S["rev"] += 1


def context(since):
    if since is not None and since == S["rev"]:
        return dict(revision=S["rev"], changed=False)
    f = analyze(S["prog"], HW) if S["prog"] else []
    d = discover(S["prog"], HW, S["meas"], 1e-4) if S["prog"] and not any(x["severity"] == "error" for x in f) else None
    return dict(revision=S["rev"], changed=True, selection=S["sel"],
                summary=dict(findings=len(f), errors=sum(x["severity"] == "error" for x in f)),
                discovery=d and dict(top=[x["title"] for x in d["findings"][:3]], llm=len(d["llm_queue"]), measured_share=round(d["summary"]["measured_share"], 2)),
                experiments={k: sum(e["status"] == k for e in X.STORE.values()) for k in ("planned", "claimed", "measured", "failed")},
                agents=sorted(a for a, t in S["agents"].items() if time.time() - t < 300),
                actions=[t[0] for t in TOOLS if t[0] != "choose_strategy"])


class H(BaseHTTPRequestHandler):
    def _send(self, obj, code=200):
        b = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)

    def do_GET(self):
        self._guard(self._get)

    def do_POST(self):
        self._guard(self._post)

    def _guard(self, fn):
        try:
            fn()
        except (KeyError, ValueError, OSError) as e:  # bad request or network/disk problem
            self._send(dict(error=str(e)), 400)

    def _get(self):
        u, q = urlparse(self.path), parse_qs(urlparse(self.path).query)
        if u.path == "/":
            b = files(__package__).joinpath("index.html").read_bytes()
            self.send_response(200); self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
        elif u.path in ("/examples/matmul.json", "/examples/mlp.json", "/examples/residual.json"):  # demo only, fixed names
            self._send(json.loads(files(__package__).joinpath(u.path[1:]).read_text()))
        elif u.path == "/api/discover" and S["prog"]:
            try:
                self._send(dict(discover(S["prog"], HW, S["meas"], float(q.get("tol", ["1e-4"])[0])), revision=S["rev"], selection=S["sel"]))
            except (IRError, KeyError, ValueError) as e:  # invalid program from the editor
                self._send(dict(error=str(e)), 400)
        elif u.path == "/api/context":
            self._send(context(int(q["since"][0]) if "since" in q else None))
        elif u.path == "/api/tools":  # search instead of listing everything
            t = q.get("q", [""])[0].lower()
            self._send([dict(name=n, summary=s, llm_required=l) for n, s, l in TOOLS if t in (n + s).lower()])
        elif u.path == "/api/models":
            self._send([{k: v for k, v in m.items() if k != "url"} for m in M.catalog()])
        elif u.path == "/api/models/size":
            self._send(dict(bytes=M.size(q["sha"][0])))
        elif u.path == "/api/models/status":
            self._send(M.JOBS.get(q["sha"][0], dict(state="idle")))
        elif u.path == "/api/models/inspect":
            self._send(M.inspect(q["sha"][0]))
        elif u.path == "/api/experiments":
            st = q.get("status", [None])[0]
            self._send([e for e in X.STORE.values() if st in (None, e["status"])])
        elif u.path == "/api/agent-contract":
            self._send(CONTRACT)
        elif u.path == "/api/analysis" and S["prog"]:
            self._send(analyze(S["prog"], HW))
        elif u.path == "/api/candidates" and S["prog"]:
            tol = float(q.get("tol", ["1e-4"])[0])
            self._send(select(candidates(S["prog"], HW), tol, q.get("objective", ["latency_s"])[0]))
        else:
            self._send(dict(error="not found or no program loaded"), 404)

    def _post(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        if self.path == "/api/program":
            S["prog"] = body; S["sel"] = None; S["meas"] = {}; _bump(); self._send(dict(revision=S["rev"]))
        elif self.path == "/api/measure":  # {"node": id, "latency_s": x|null} or {"bulk": {id: x}}
            for k, v in (body.get("bulk") or {body.get("node"): body.get("latency_s")}).items():
                if v is None:
                    S["meas"].pop(k, None)
                elif isinstance(v, (int, float)) and v > 0:
                    S["meas"][k] = v
            _bump(); self._send(dict(revision=S["rev"], measured=len(S["meas"])))
        elif self.path == "/api/models/download":
            self._send(M.start_download(body["sha"]))
        elif self.path == "/api/experiments/plan":
            if body.get("package"):
                self._send([X.plan_package(body["package"], body.get("name", ""))])
            else:
                d = discover(S["prog"], HW, S["meas"], float(body.get("tol", 1e-4)))
                f = next(x for x in d["findings"] if x["id"] == body["finding"])
                self._send(X.plan(f, d["ops"]))
        elif self.path == "/api/experiments/claim":
            S["agents"][body.get("agent", "agent")] = time.time()
            self._send(X.claim(body.get("agent", "agent"), body.get("id")) or dict(empty=True))
        elif self.path == "/api/experiments/result":
            S["agents"][body.get("agent", "agent")] = time.time()
            self._send(X.record(body["id"], body["result"], float(body.get("tol", 1e-4))))
        elif self.path == "/api/select":
            S["sel"] = body.get("node"); _bump(); self._send(dict(revision=S["rev"]))
        else:
            self._send(dict(error="not found"), 404)


def serve(port=18931, program=None):
    """Start the web UI + agent API. port=0 picks a free port; returns (server, url). Used by the CLI and by FHA."""
    if program:
        S["prog"] = json.load(open(program)); _bump()
    srv = HTTPServer(("127.0.0.1", port), H)
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"
