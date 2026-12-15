"""The spans of an agent run (OpenTelemetry GenAI semantic conventions): one invoke_agent span, a chat span per model call and an execute_tool span
per tool call, each with the conversation and the customer, and failures marked on the span where they happened. No database, no network, no waits."""
import asyncio

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import SpanKind, StatusCode

from fakeco import config, faults, telemetry
from fakeco.agents import loop, tools
from fakeco.agents.loop import ToolResult
from fakeco.model import jd

BASE = {"gen_ai.conversation.id": "conv-0001", "gen_ai.provider.name": "anthropic", "app.customer.id": "CUS-0007", "app.customer.name": "Customer 7"}
ASSETS = [{"asset_id": f"AST-{i:06d}", "symbol": f"SYM{i}", "name": f"Symbol {i} Holdings"} for i in range(3)]
QUESTION = "Value every asset in account ACC-0007, one asset at a time, and report each valuation."
DOWN = ("ServiceUnavailableError", "portfolio-service could not be reached (ConnectError)")


@pytest.fixture
def spans(monkeypatch):
    out, tp = InMemorySpanExporter(), TracerProvider()
    tp.add_span_processor(SimpleSpanProcessor(out))
    monkeypatch.setattr(telemetry, "tracer", lambda: tp.get_tracer("test"))
    monkeypatch.setenv("FAKECO_MODEL_SPEED", "0")

    async def no_faults(name):
        return None
    monkeypatch.setattr(faults, "get", no_faults)
    return out


def backend(broken=None):
    """What portfolio-service answers (the shapes of backends/portfolio.py); the valuation of asset `broken` fails as an unreachable service does."""
    async def answer(name, args):
        if name == "list_assets":
            r = {"account_id": args["account_id"], "assets": ASSETS}
        elif args["asset_id"] == broken:
            return ToolResult(f"{DOWN[0]}: {DOWN[1]}", error=DOWN, outcome="error")
        else:
            r = {**next(a for a in ASSETS if a["asset_id"] == args["asset_id"]), "quantity": 10, "price": 5.0, "market_value": 50.0, "as_of": "2026-11-19"}
        return ToolResult(jd(r), data=r)
    return answer


def turn(monkeypatch, broken=None, **kw):
    monkeypatch.setattr(tools, "backend", backend(broken))
    return asyncio.run(loop.run(tools.specialist("portfolio-specialist"), [{"role": "user", "content": QUESTION}], BASE, **kw))


def by_operation(spans):
    out = {}
    for s in spans.get_finished_spans():
        out.setdefault(s.attributes.get("gen_ai.operation.name"), []).append(s)
    return out


def test_a_run_has_an_agent_span_with_a_chat_span_per_model_call_and_an_execute_tool_span_per_tool_call(monkeypatch, spans):
    res = turn(monkeypatch)
    ops = by_operation(spans)
    (agent,), chats, calls = ops["invoke_agent"], ops["chat"], ops["execute_tool"]
    model = config.model_for("PortfolioSpecialist")
    assert res.outcome == "ok" and res.span_context == agent.context
    assert agent.name == "invoke_agent PortfolioSpecialist" and agent.attributes["gen_ai.agent.name"] == "PortfolioSpecialist"
    assert agent.attributes["app.agent.outcome"] == "ok" and agent.attributes["app.agent.model_calls"] == 3 and agent.attributes["app.agent.tool_calls"] == 4
    assert [s.name for s in chats] == [f"chat {model}"] * 3 and {s.kind for s in chats} == {SpanKind.CLIENT}
    assert [tuple(s.attributes["gen_ai.response.finish_reasons"]) for s in chats] == [("tool_use",), ("tool_use",), ("end_turn",)]
    for s in chats:
        assert s.attributes["gen_ai.request.model"] == s.attributes["gen_ai.response.model"] == model
        assert s.attributes["gen_ai.usage.input_tokens"] > 0 and s.attributes["gen_ai.usage.output_tokens"] > 0
    assert sorted(s.name for s in calls) == ["execute_tool get_asset_valuation"] * 3 + ["execute_tool list_assets"]
    assert sorted(s.attributes["gen_ai.tool.name"] for s in calls) == sorted(res.used)
    assert len({s.attributes["gen_ai.tool.call.id"] for s in calls}) == 4
    for s in chats + calls:
        assert s.parent.span_id == agent.context.span_id
    for s in [agent] + chats + calls:
        assert {k: s.attributes[k] for k in BASE} == BASE
        assert "error.type" not in s.attributes and s.status.status_code != StatusCode.ERROR
    posts = [s for s in spans.get_finished_spans() if s.name == "POST"]
    assert len(posts) == 3 and {s.parent.span_id for s in posts} == {s.context.span_id for s in chats}


def test_a_failed_tool_call_fails_its_own_span_and_the_agent_still_answers(monkeypatch, spans):
    res = turn(monkeypatch, broken=ASSETS[1]["asset_id"])
    ops = by_operation(spans)
    (agent,), calls = ops["invoke_agent"], ops["execute_tool"]
    failed = [s for s in calls if s.status.status_code == StatusCode.ERROR]
    assert res.outcome == "error" and res.answer
    assert len(failed) == 1 and failed[0].attributes["error.type"] == DOWN[0] and failed[0].attributes["app.tool.outcome"] == "error"
    assert failed[0].status.description == DOWN[1]
    assert "error.type" not in agent.attributes and agent.attributes["app.agent.outcome"] == "error"


def test_a_rejected_model_call_fails_its_chat_span_and_the_agent_span(monkeypatch, spans):
    monkeypatch.setattr(config, "CONTEXT_LIMIT_TOKENS", 1)
    res = turn(monkeypatch)
    ops = by_operation(spans)
    (agent,), (chat,) = ops["invoke_agent"], ops["chat"]
    assert res.outcome == "context_overflow"
    assert chat.attributes["error.type"] == agent.attributes["error.type"] == "ContextWindowExceededError"
    assert chat.status.status_code == agent.status.status_code == StatusCode.ERROR
    assert "gen_ai.usage.input_tokens" not in chat.attributes   # a rejected request uses no tokens
    assert agent.attributes["app.agent.outcome"] == "context_overflow"


def test_a_model_call_that_hangs_until_the_caller_gives_up_fails_as_cancelled(monkeypatch, spans):
    monkeypatch.setattr(tools, "backend", backend())

    async def give_up():
        await asyncio.wait_for(loop.run(tools.specialist("portfolio-specialist"), [{"role": "user", "content": QUESTION}], BASE, stall=True), 0.05)
    with pytest.raises(TimeoutError):
        asyncio.run(give_up())
    ops = by_operation(spans)
    (agent,), (chat,) = ops["invoke_agent"], ops["chat"]
    assert chat.attributes["error.type"] == agent.attributes["error.type"] == "CancelledError"
    assert "app.agent.outcome" not in agent.attributes
