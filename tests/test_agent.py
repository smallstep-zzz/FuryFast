"""End to end: web server started like FHA would, agent goes through the MCP server and the CLI."""
import asyncio, json, os, subprocess, sys, threading, urllib.request as ur
import pytest
from furyfast_core.server import serve, S
from furyfast_core import experiments as X

ENV = None


@pytest.fixture(scope="module")
def url():
    X.STORE.clear()
    srv, u = serve(0, "furyfast_core/examples/mlp.json")
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield u
    srv.shutdown()


def post(u, p, b):
    return json.load(ur.urlopen(ur.Request(u + p, json.dumps(b).encode(), {"X-FuryFast": "1"})))


def cli(u, *a):
    r = subprocess.run([sys.executable, "-m", "furyfast_core", *a], capture_output=True, text=True, env={**os.environ, "FURYFAST_URL": u})
    return json.loads(r.stdout)


def test_cli_claim_and_result(url):
    d = json.load(ur.urlopen(url + "/api/discover?tol=0.01"))
    fid = next(f["id"] for f in d["findings"] if f["type"] == "tradeoff")
    e = post(url, "/api/experiments/plan", dict(finding=fid, tol=0.01))[0]
    got = cli(url, "claim", "--agent", "codex")
    assert got["id"] == e["id"] and got["status"] == "claimed" and got["request"]["guardrails"]
    assert cli(url, "claim", "--agent", "other") == dict(empty=True)            # one owner at a time
    r = cli(url, "result", e["id"], "--tol", "0.01", "--latency-us", "10", "--rel-error", "0.001")
    assert r["verdict"] == "승격 후보"
    assert "codex" in cli(url, "context")["agents"]


def test_mcp_tools_over_stdio(url):
    mcp = pytest.importorskip("mcp")
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    async def run():
        p = StdioServerParameters(command=sys.executable, args=["-m", "furyfast_core.mcp_server"], env={**os.environ, "FURYFAST_URL": url})
        async with stdio_client(p) as (r, w), ClientSession(r, w) as s:
            await s.initialize()
            names = {t.name for t in (await s.list_tools()).tools}
            ctx = json.loads((await s.call_tool("get_context", {})).content[0].text)
            q = json.loads((await s.call_tool("llm_queue", {"tol": 0.01})).content[0].text)
            return names, ctx, q
    names, ctx, q = asyncio.run(run())
    assert {"get_context", "discover", "llm_queue", "claim_experiment", "submit_result"} <= names
    assert ctx["revision"] >= 1 and isinstance(q, list)


def test_cross_site_and_rebinding_requests_are_refused(url):
    def code(headers, data=None):
        try:
            return ur.urlopen(ur.Request(url + "/api/select", data, headers)).status
        except ur.HTTPError as e:
            return e.code
    assert code({}, b"{}") == 403                                        # no custom header (plain cross-site form/fetch)
    assert code({"X-FuryFast": "1", "Origin": "https://evil.example"}, b"{}") == 403
    assert code({"X-FuryFast": "1", "Host": "evil.example"}, b"{}") == 403   # DNS rebinding
    assert code({"X-FuryFast": "1"}, b"{}") == 200


def test_state_survives_restart_and_stale_claims_return(url):
    from furyfast_core import server
    d = json.load(ur.urlopen(url + "/api/discover?tol=0.01"))
    q = d["llm_queue"][0]
    post(url, "/api/decisions", dict(key=q["key"], decision="허용", reason="분류기 정확도 영향 작음", agent="codex"))
    post(url, "/api/measure", dict(bulk={"mm_1": 1e-4}))
    e = post(url, "/api/experiments/plan", dict(finding=next(f["id"] for f in d["findings"] if f["type"] == "tradeoff"), tol=0.01))[0]
    assert cli(url, "claim", "--agent", "dead-agent")["id"] == e["id"]
    # restart: wipe memory, reload from disk
    X.STORE.clear(); server.S.update(prog=None, meas={}, decisions={}); server.load_state()
    assert server.S["meas"] == {"mm_1": 1e-4} and X.STORE[e["id"]]["claimed_by"] == "dead-agent"
    assert [x for x in discover_open(url) if x["key"] == q["key"]] == []                 # answered question is closed
    X.STORE[e["id"]]["claimed_at"] -= X.LEASE_S + 1                                       # the agent never came back
    assert cli(url, "claim", "--agent", "codex")["id"] == e["id"]


def discover_open(url):
    return [x for x in json.load(ur.urlopen(url + "/api/discover?tol=0.01"))["llm_queue"] if x["decision"] is None]


def test_device_profile_schema_is_checked(url):
    ok = dict(schema="furyfast.device-profile.v1", hotspots=[], device_busy_us=1)
    assert post(url, "/api/profile", dict(target="abc", profile=ok)) == dict(ok=True)
    try:
        post(url, "/api/profile", dict(target="abc", profile=dict(schema="x", hotspots=[])))
        assert False
    except ur.HTTPError as e:
        assert e.code == 400


def test_program_is_readable_so_a_page_reload_keeps_state(url):
    assert json.load(ur.urlopen(url + "/api/program"))["program"]["name"] == "mlp_4layer"
