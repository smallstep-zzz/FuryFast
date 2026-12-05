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
    return json.load(ur.urlopen(ur.Request(u + p, json.dumps(b).encode())))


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
