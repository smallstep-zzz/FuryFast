"""Agent workspace API (stdlib). Small incremental context instead of screenshots; tools found by search."""
import json, os, re, time
from pathlib import Path
from http.server import BaseHTTPRequestHandler, HTTPServer
from importlib.resources import files
from urllib.parse import urlparse, parse_qs

from .analyze import analyze
from .discover import discover
from .ir import IRError
from . import calibrate as C, experiments as X, models as M, quant as Q, split as SP
from .optimize import candidates, select

TOOLS = [  # name, summary, needs LLM?
    ("analyze_program", "static findings (proven/estimated) for the loaded program", False),
    ("generate_candidates", "strategies with predicted latency/error", False),
    ("select_candidates", "Pareto front within the accuracy tolerance", False),
    ("choose_strategy", "pick between Pareto points or propose new strategies", True),
]
HW = json.loads(files(__package__).joinpath("hardware.json").read_text())
S = dict(rev=0, port_choices={}, prog=None, sel=None, meas={}, agents={}, decisions={}, profiles={}, ledger=[], quant=dict(table=None, name=None, settings=None), split=None, compile=None)
SAVED = ("port_choices", "rev", "prog", "meas", "decisions", "profiles", "ledger", "quant", "split", "compile")
CONTRACT = dict(
    workflow=["get_context(since) 로 변경만 읽기", "claim_experiment() 로 대기 중인 실험 한 개 가져오기", "요청서의 variant·measure·guardrails 대로 NPU 서버에서 실행", "submit_result() 로 결과 반환(컴파일 실패면 log 포함)", "llm_queue() 의 항목만 판단하고, 규칙으로 풀리는 것은 직접 처리하지 않기"],
    rules=["예측·스케줄 값을 측정값으로 보고하지 않는다", "첫 호출은 통계에서 제외", "공유 서버는 FuryFriends(fury run 공유 모드)로 한 번에 하나, 독점 -x 금지", "NPU는 합의된 장치만 쓰고 장치 옵션을 명시해 로그로 확인", "수치 검사 실패 시 기존 유지"],
    playbook={  # which existing tool does what, per experiment kind; entry points are FuryNo5's, not re-implemented here
        "strategy": "변형 전략을 적용해 컴파일·실행하고 제한 시간 내 latency와 rel_error를 submit_result로 보고",
        "compile_options": "request.variant.compiler_options로 단일 커널을 먼저 재현(python -m tplmachine.compile_recipe ... --key K)한 뒤 전체 실행",
        "tcl_partial": "융합 구간만 FuryNo5 TCL 경로로 컴파일. 번역/컴파일 실패 로그는 그대로 submit_result(log=...)",
        "tcl_whole": "해당 구간 전체를 한 TCL로 컴파일·실행. 수치는 독립 CPU 기준과 비교",
        "workaround": "알려진 실패의 문서화된 회피법(request.variant.fix)을 적용해 같은 입력으로 재시도",
        "package_trace": "공식 profiler trace 수집 후 python -m tplmachine.inspector.profiling trace.json --output hotspots.json, 결과를 submit_device_profile(target=package sha256)로 등록",
        "furiosa-opt": "python -m tplmachine capture ... 로 compile 진단·schedule·vISA를 보존하고 로그를 submit_result에 넣는다(신뢰한 프로젝트에만 --allow-build-scripts)"})


def _state_path():
    return Path(os.environ.get("FURYFAST_STATE") or Path.home() / ".cache" / "furyfast" / "state.json")


def _bump():
    S["rev"] += 1
    save()


def save():
    """Atomic write so a crash never leaves a half-written state file."""
    p = _state_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(dict({k: S[k] for k in SAVED}, experiments=X.STORE), ensure_ascii=False))
    tmp.replace(p)


def load_state(keep_program=None):
    """Restore the last session; a different program name starts clean."""
    try:
        d = json.loads(_state_path().read_text())
    except (OSError, ValueError):
        return
    if keep_program and (d.get("prog") or {}).get("program", {}).get("name") != keep_program.get("program", {}).get("name"):
        return
    S.update({k: d[k] for k in SAVED if k in d})
    X.STORE.clear(); X.STORE.update(d.get("experiments", {}))


GIB = 2 ** 30
QDEFAULT = dict(card_gib=48, reserve_gib=6, target_gib=42, avail_gib=100, allow_4bit=False, allow_host=True, drop_mtp=True, drop_vision=True, shipped_only=False)
# shortcut: card 48 GiB is the published RNGD HBM size, not read from the device; reserve 6 GiB for KV cache/activations is a guess


def quant_view():
    """The plan for the current table and settings; the browser slider, the CLI and agents all change the same settings."""
    q = S["quant"]
    if not q.get("table"):
        return dict(empty=True, settings=dict(QDEFAULT, **{k: v for k, v in (q.get("settings") or {}).items() if k in QDEFAULT}))
    st = dict(QDEFAULT, **{k: v for k, v in (q.get("settings") or {}).items() if k in QDEFAULT})   # drop keys from older versions
    pl = Q.plan(q["table"], st["target_gib"] * GIB, st["allow_4bit"], st["allow_host"], st["drop_mtp"], st["drop_vision"], st["shipped_only"])
    return dict(name=q["name"], settings=st, plan=pl, exec=Q.exec_mode(pl["bf16_bytes"], st["avail_gib"] * GIB),
                card_target_gib=st["card_gib"] - st["reserve_gib"])


COMPILE_MODES = ("whole", "split_lossless", "split_saving")   # FuryNo5 coarse_adaptive.COMPILE_MODES


def compile_view():
    d = S.get("compile") or {}
    return dict(mode=d.get("mode") or "whole", chosen=bool(d.get("mode")), part_layers=bool(d.get("part_layers")),
                preview=d.get("preview"))


def set_compile(body):
    """{"mode": one of COMPILE_MODES} and {"part_layers": bool} from the person, {"preview": {...}} from FuryNo5."""
    d = dict(S.get("compile") or {})
    mode, preview, part = body.get("mode"), body.get("preview"), body.get("part_layers")
    if (mode is None and preview is None and part is None or mode is not None and mode not in COMPILE_MODES
            or part is not None and not isinstance(part, bool)):
        raise ValueError("mode는 " + "·".join(COMPILE_MODES) + " 중 하나, part_layers는 true/false")
    if preview is not None:
        if not isinstance(preview, dict) or not all(k in COMPILE_MODES and isinstance(v, dict) and all(
                type(v.get(n)) is int and v[n] >= 0 for n in ("edfs", "boundary_bytes")) for k, v in preview.items()):
            raise ValueError("preview는 {mode: {edfs, boundary_bytes}}")
        d["preview"] = preview
    if mode is not None:
        d["mode"] = mode
    if part is not None:
        d["part_layers"] = part
    S["compile"] = d


def split_plan_file():
    """The plan FuryNo5 reads; the compile choices travel in it, with no split rules if there is no split plan."""
    plan = S["split"]["plan"] if S.get("split") else None
    d = S.get("compile") or {}
    chosen = {key: d[name] for name, key in (("mode", "compile_mode"), ("part_layers", "part_layers")) if d.get(name)}
    if not chosen:
        return plan
    return dict(plan or dict(schema=SP.SCHEMA, budget_bytes=SP.DEFAULT_BUDGET, rules=[]), **chosen)


def split_view():
    """Recorded layer calls grouped by call key, largest first, each with its rule from the split plan."""
    d = S.get("split")
    if not d:
        return dict(empty=True)
    rules = {SP.call_key(r): r for r in d["plan"]["rules"]}
    groups = {}
    for c in d["calls"]:
        c = dict(c, op=c.get("op", SP.SDPA))
        key = SP.call_key(c)
        g = groups.setdefault(key, dict(op=c["op"], shapes=[c[n] for n in SP.OPERANDS[c["op"]]],
                                        extra={n: c[n] for n in SP.EXTRA.get(c["op"], ())}, rows=SP.rows(c),
                                        blocked=SP._splittable(c), calls=0, whole_bytes=SP.chunk_bytes(c), rule=rules.get(key)))
        g["calls"] += 1
    return dict(name=d["name"], budget_bytes=d["plan"]["budget_bytes"], groups=sorted(groups.values(), key=lambda g: -g["whole_bytes"]))


def snapshot():
    """The person's FuryFast settings for reproducing a port: quantization settings and plan, split plan, port choices."""
    q = quant_view()
    return dict(schema="furyfast.settings-snapshot.v1", revision=S["rev"],
                quant=None if q.get("empty") else dict(name=q["name"], settings=q["settings"], plan=q["plan"], exec=q["exec"]),
                split=None if not S.get("split") else dict(name=S["split"]["name"], plan=S["split"]["plan"]),
                compile_mode=compile_view()["mode"], port_choices=S["port_choices"])


def set_split_chunks(op, shapes, chunks, extra=None):
    """Override the chunk count of every recorded call with this key; 1 keeps the layer whole."""
    d = S.get("split")
    if not d:
        raise ValueError("쪼개기 계획이 없습니다")
    if op not in SP.OPERANDS or type(chunks) is not int or chunks < 1:
        raise ValueError("op는 " + "·".join(SP.OPERANDS) + ", chunks는 1 이상 정수")
    want = SP.call_key(dict(op=op, **dict(zip(SP.OPERANDS[op], shapes)), **(extra or {})))
    calls = [dict(c, op=c.get("op", SP.SDPA)) for c in d["calls"]]
    call = next((c for c in calls if SP.call_key(c) == want), None)
    if call is None:
        raise ValueError("기록에 없는 모양")
    blocked, rows = SP._splittable(call), SP.rows(call)
    if chunks > 1 and (blocked or rows % chunks):
        raise ValueError(blocked or f"행 {rows}개는 {chunks}묶음으로 나눠지지 않음")
    why = dict(whole_bytes=SP.chunk_bytes(call), calls=sum(SP.call_key(c) == want for c in calls), set_by="person")
    rule = SP.rule_for(call, chunks, why if chunks > 1 else dict(why, left_whole="사람이 통째로 지정"))
    d["plan"]["rules"] = [r for r in d["plan"]["rules"] if SP.call_key(r) != want] + [rule]


def context(since):
    if since is not None and since == S["rev"]:
        return dict(revision=S["rev"], changed=False)
    f = analyze(S["prog"], HW) if S["prog"] else []
    d = discover(S["prog"], HW, S["meas"], 1e-4, S["decisions"], S["ledger"]) if S["prog"] and not any(x["severity"] == "error" for x in f) else None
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

    def _allowed(self):
        """Local-only API: Host must be loopback (blocks DNS rebinding); POST needs a custom header, which forces a CORS
        preflight that this server never answers (blocks cross-site form/fetch posts)."""
        host = (self.headers.get("Host") or "").rsplit(":", 1)[0]
        origin = self.headers.get("Origin")
        if host not in ("127.0.0.1", "localhost") or (origin and not origin.startswith(("http://127.0.0.1", "http://localhost"))):
            return False
        return self.command == "GET" or self.headers.get("X-FuryFast") == "1"

    def _guard(self, fn):
        if not self._allowed():
            self._send(dict(error="forbidden: local requests only (POST needs X-FuryFast: 1)"), 403)
            return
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
                self._send(dict(discover(S["prog"], HW, S["meas"], float(q.get("tol", ["1e-4"])[0]), S["decisions"], S["ledger"]), revision=S["rev"], selection=S["sel"]))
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
            self._send(dict(M.inspect(q["sha"][0]), profile=S["profiles"].get(q["sha"][0])))
        elif u.path == "/api/experiments":
            st = q.get("status", [None])[0]
            self._send([e for e in X.STORE.values() if st in (None, e["status"])])
        elif u.path == "/api/ledger":
            self._send(S["ledger"])
        elif u.path == "/api/ports":   # port records (before / decisions / measurements), shipped as ports/*.json
            d = files(__package__).joinpath("ports")
            self._send([dict(json.loads(f.read_text()), choices=S["port_choices"].get(json.loads(f.read_text()).get("id"), {}))
                        for f in sorted(d.iterdir(), key=lambda f: f.name) if f.name.endswith(".json") and not f.name.startswith(".")])
        elif u.path == "/api/quant":
            self._send(quant_view())
        elif u.path == "/api/program":
            self._send(S["prog"] or dict(empty=True))
        elif u.path == "/api/split":
            self._send(split_view())
        elif u.path == "/api/compile":
            self._send(compile_view())
        elif u.path == "/api/snapshot":   # what the person set here, stored by FuryNo5 in porting_settings.json (FuryLab keeps it)
            self._send(snapshot())
        elif u.path == "/api/split/plan":   # the plan file FuryNo5 reads (build_whole(split_plan=...)), with the person's changes
            plan = split_plan_file()
            self._send(plan or dict(error="no split plan"), 200 if plan else 404)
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
            S["prog"] = body; S["sel"] = None; S["meas"] = {}; S["decisions"] = {}; _bump(); self._send(dict(revision=S["rev"]))
        elif self.path == "/api/measure":  # {"node": id, "latency_s": x|null} or {"bulk": {id: x}}
            for k, v in (body.get("bulk") or {body.get("node"): body.get("latency_s")}).items():
                if v is None:
                    S["meas"].pop(k, None)
                elif isinstance(v, (int, float)) and v > 0:
                    S["meas"][k] = v
            _bump(); self._send(dict(revision=S["rev"], measured=len(S["meas"])))
        elif self.path == "/api/ledger":     # earlier matmul measurements: {"records":[{m,k,n,precision?,tile?,latency_s,source}]}
            rec = [r for r in body["records"] if C.valid(r)]
            if len(rec) != len(body["records"]):
                raise ValueError("m,k,n 정수, latency_s>0, 알려진 precision 필요")
            S["ledger"].extend(dict(r, at=time.time()) for r in rec)
            del S["ledger"][:-5000]
            _bump(); self._send(dict(records=len(S["ledger"])))
        elif self.path == "/api/quant/table":   # {"repo": "org/name"} (public HF headers only) or {"table": {...}, "name": ...}
            if body.get("repo"):
                if not re.fullmatch(r"[\w.-]+/[\w.-]+", body["repo"]):
                    raise ValueError("repo는 org/name 형식")
                S["quant"] = dict(table=Q.fetch_hf_table(body["repo"]), name=body["repo"], settings=S["quant"].get("settings"))
            else:
                t = body["table"]
                if not isinstance(t, dict) or not all(isinstance(v.get("shape"), list) and v.get("dtype") in Q.DTYPE_BYTES for v in t.values()):
                    raise ValueError("table은 {이름: {shape, dtype}} 형식")
                S["quant"] = dict(table=t, name=str(body.get("name", "table")), settings=S["quant"].get("settings"))
            _bump(); self._send(quant_view())
        elif self.path == "/api/split":   # {"calls": record_layers output, "plan"?: split plan, "budget_mib"?, "name"?}
            calls = body.get("calls")
            if not isinstance(calls, list) or not all(isinstance(c, dict) and c.get("op", SP.SDPA) in SP.OPERANDS for c in calls):
                raise ValueError("calls는 record_layers가 낸 목록")
            plan = body.get("plan") or SP.split_plan(calls, int(float(body.get("budget_mib", SP.DEFAULT_BUDGET / 2**20)) * 2**20))
            if plan.get("schema") != SP.SCHEMA:
                raise ValueError(f"plan schema는 {SP.SCHEMA}")
            S["split"] = dict(calls=calls, plan=plan, name=str(body.get("name", "model")))
            _bump(); self._send(split_view())
        elif self.path == "/api/compile":
            set_compile(body); _bump(); self._send(compile_view())
        elif self.path == "/api/split/rule":   # {"op", "shapes": [left, right], "chunks": n}: the person's chunk count for one layer shape
            set_split_chunks(body["op"], body["shapes"], body["chunks"], body.get("extra"))
            _bump(); self._send(split_view())
        elif self.path == "/api/quant/settings":
            st = dict(S["quant"].get("settings") or {})
            for k, v in body.items():
                ok = k in QDEFAULT and (isinstance(v, bool) if isinstance(QDEFAULT[k], bool) else isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0)
                if not ok:
                    raise ValueError(f"알 수 없거나 형식이 다른 설정: {k}")
                st[k] = v
            if "target_gib" not in body and ("card_gib" in body or "reserve_gib" in body):   # "fit one card" follows the card unless a target was set
                st["target_gib"] = dict(QDEFAULT, **st)["card_gib"] - dict(QDEFAULT, **st)["reserve_gib"]
            S["quant"]["settings"] = st; _bump(); self._send(quant_view())
        elif self.path == "/api/ports/choose":   # {"port": id, "proposal": id, "option": id}: the person's decision; agents read it from GET /api/ports
            rec = json.loads(files(__package__).joinpath("ports", re.sub(r"[^\w.-]", "", body["port"]) + ".json").read_text())
            pr = next((p for p in rec["proposals"] if p["id"] == body["proposal"]), None)
            if pr is None:
                raise ValueError("없는 안건")
            if body["option"] not in [o["id"] for o in pr["options"]]:
                raise ValueError("없는 선택지")
            S["port_choices"].setdefault(body["port"], {})[body["proposal"]] = dict(option=body["option"], at=time.time())
            _bump(); self._send(S["port_choices"][body["port"]])
        elif self.path == "/api/models/download":
            self._send(M.start_download(body["sha"]))
        elif self.path == "/api/experiments/plan":
            if body.get("package"):
                r = [X.plan_package(body["package"], body.get("name", ""))]; save()
                self._send(r)
            else:
                d = discover(S["prog"], HW, S["meas"], float(body.get("tol", 1e-4)), None, S["ledger"])
                f = next(x for x in d["findings"] if x["id"] == body["finding"])
                r = X.plan(f, d["ops"]); save()
                self._send(r)
        elif self.path == "/api/decisions":   # an agent's answer to an llm_queue item
            S["agents"][body.get("agent", "agent")] = time.time()
            S["decisions"][body["key"]] = dict(agent=body.get("agent", "agent"), decision=str(body["decision"])[:200], reason=str(body.get("reason", ""))[:1000], at=time.time())
            _bump(); self._send(S["decisions"][body["key"]])
        elif self.path == "/api/profile":     # FuryNo5 furyfast.device-profile.v1 for a package sha or experiment id
            pr = body["profile"]
            if pr.get("schema") != "furyfast.device-profile.v1" or not isinstance(pr.get("hotspots"), list) or len(json.dumps(pr)) > 1 << 20:
                raise ValueError("furyfast.device-profile.v1 형식(1MB 이하)이 아님")
            S["profiles"][str(body["target"])] = pr; _bump(); self._send(dict(ok=True))
        elif self.path == "/api/experiments/claim":
            S["agents"][body.get("agent", "agent")] = time.time()
            r = X.claim(body.get("agent", "agent"), body.get("id")); save()
            self._send(r or dict(empty=True))
        elif self.path == "/api/experiments/result":
            S["agents"][body.get("agent", "agent")] = time.time()
            r = X.record(body["id"], body["result"], float(body.get("tol", 1e-4))); save()
            self._send(r)
        elif self.path == "/api/select":
            S["sel"] = body.get("node"); _bump(); self._send(dict(revision=S["rev"]))
        else:
            self._send(dict(error="not found"), 404)


def serve(port=18931, program=None):
    """Start the web UI + agent API. port=0 picks a free port; returns (server, url). Used by the CLI and by FHA."""
    if program:
        try:
            src = open(program).read()
        except FileNotFoundError:   # bare name of a packaged example, e.g. residual.json
            src = files(__package__).joinpath("examples", program).read_text()
        new = json.loads(src)
        load_state(new)
        S["prog"] = new; _bump()
    else:
        load_state()
    srv = HTTPServer(("127.0.0.1", port), H)
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"
