"""MCP (stdio) server for Claude Code / Codex. Needs the `mcp` package. It is a thin client of the running FuryFast server,
so the browser, FHA and the agent all see the same state."""
import json

from mcp.server.fastmcp import FastMCP

from .__main__ import call

mcp = FastMCP("furyfast")
tj = lambda o: json.dumps(o, ensure_ascii=False)


@mcp.tool()
def get_context(since: int | None = None) -> str:
    """Current workspace summary (selection, top findings, experiment queue). Pass the last revision to get only 'changed:false' when nothing changed."""
    return tj(call("/api/context" + (f"?since={since}" if since is not None else "")))


@mcp.tool()
def load_program(path: str) -> str:
    """Load a program JSON file (semantic IR) into the workspace; resets measurements."""
    return tj(call("/api/program", json.load(open(path))))


@mcp.tool()
def discover(tol: float = 1e-4, node: str | None = None) -> str:
    """Findings (bottleneck/repeat/replace/tradeoff/compile risk with reasons and workarounds/parallel), measurement plan. Compact; pass node to also get that op's timing."""
    d = call(f"/api/discover?tol={tol}")
    if "error" in d:
        return tj(d)
    out = dict(summary=d["summary"], findings=[{k: f.get(k) for k in ("id", "type", "title", "detail", "save_lo", "save_hi", "basis", "nodes", "workaround", "severity")} for f in d["findings"]],
               measure_plan=d["measure_plan"])
    if node:
        out["op"] = next((o for o in d["ops"] if o["id"] == node), None)
    return tj(out)


@mcp.tool()
def llm_queue(tol: float = 1e-4) -> str:
    """Only the questions rules cannot settle (tolerance borderline, big headroom with no rule, compile risk with no known workaround), each with a small context and the known workarounds."""
    return tj(call(f"/api/discover?tol={tol}").get("llm_queue"))


@mcp.tool()
def plan_experiment(finding: str, tol: float = 1e-4) -> str:
    """Turn a finding id (e.g. 'F3') into experiment request(s) in the queue."""
    return tj(call("/api/experiments/plan", dict(finding=finding, tol=tol)))


@mcp.tool()
def claim_experiment(agent: str, id: str | None = None) -> str:
    """Take the next waiting experiment (or a given id). Returns its request: variant, measure settings, guardrails. {'empty': true} if none."""
    return tj(call("/api/experiments/claim", dict(agent=agent, id=id)))


@mcp.tool()
def submit_result(id: str, agent: str, compile_ok: bool, latency_us: float | None = None, rel_error: float | None = None, log: str = "", tol: float = 1e-4) -> str:
    """Report an experiment. latency_us covers the experiment's nodes (same scope as baseline_s). On compile failure pass the log: known failures chain to the documented workaround as a follow-up experiment."""
    res = dict(compile_ok=True, latency_s=latency_us / 1e6, rel_error=rel_error) if compile_ok else dict(compile_ok=False, log=log)
    return tj(call("/api/experiments/result", dict(id=id, agent=agent, tol=tol, result=res)))


@mcp.tool()
def submit_measurements(latency_us: dict[str, float]) -> str:
    """Per-op measured latencies in microseconds, e.g. {"mm_1": 80.2}. One measured member covers its repeat group; the plan from discover() says which are worth measuring."""
    return tj(call("/api/measure", dict(bulk={k: v / 1e6 for k, v in latency_us.items()})))


@mcp.tool()
def record_decision(key: str, decision: str, agent: str, reason: str = "") -> str:
    """Record your judgement for an llm_queue item (its 'key'). It is shown in the web UI and removed from the open questions."""
    return tj(call("/api/decisions", dict(key=key, decision=decision, reason=reason, agent=agent)))


@mcp.tool()
def submit_device_profile(target: str, path: str) -> str:
    """Attach a FuryNo5 furyfast.device-profile.v1 JSON file (from tplmachine.inspector.profiling) to a package sha256 or an experiment id."""
    return tj(call("/api/profile", dict(target=target, profile=json.load(open(path)))))


@mcp.tool()
def submit_ledger(path: str) -> str:
    """Earlier matmul measurements (JSON list of {m,k,n,precision?,tile?,latency_s,source}). With 8+ rows, unmeasured matmuls are predicted by a fit on them; the interval is the leave-one-out error spread. Optional per-row `cycles` (furiosa-tcc --evaluate-tcl) and `compile_s` are kept."""
    return tj(call("/api/ledger", dict(records=json.load(open(path)))))


@mcp.tool()
def load_model_table(repo: str) -> str:
    """Load the tensor table (names, shapes, dtypes) of a public Hugging Face repo for quantization planning. Only safetensors headers are read; no weights are downloaded."""
    return tj(call("/api/quant/table", dict(repo=repo)))


@mcp.tool()
def quant_plan(target_gib: float | None = None, avail_gib: float | None = None, card_gib: float | None = None, allow_4bit: bool | None = None,
               allow_host: bool | None = None, drop_mtp: bool | None = None, drop_vision: bool | None = None, shipped_only: bool | None = None, full: bool = False) -> str:
    """Quantization plan that reaches the NPU memory target with the least estimated damage. Any argument you pass changes the shared setting (the web slider moves too); with none, it just returns the current plan. `exec.mode` says whether to quantize in memory (model <= half of avail_gib) or stream shards. shipped_only=true limits 8-bit to FP8 (the format SDK kernels exist for) instead of int8 weight-only. Damage is an estimate from priors and a few measurements, not a measured error."""
    body = {k: v for k, v in dict(target_gib=target_gib, avail_gib=avail_gib, card_gib=card_gib, allow_4bit=allow_4bit, allow_host=allow_host,
                                  drop_mtp=drop_mtp, drop_vision=drop_vision, shipped_only=shipped_only).items() if v is not None}
    r = call("/api/quant/settings", body) if body else call("/api/quant")
    if r.get("plan") and not full:
        r["plan"].pop("units")
    return tj(r)


@mcp.tool()
def agent_contract() -> str:
    """Workflow and rules an agent must follow when using FuryFast."""
    return tj(call("/api/agent-contract"))


if __name__ == "__main__":
    mcp.run()
