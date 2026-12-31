"""Cold-start tool discovery must never hand a turn an incomplete catalogue."""
import asyncio
from types import SimpleNamespace

import pytest

from app import agent, mcp_hub, mcp_tools


@pytest.fixture
def discovery(monkeypatch):
    monkeypatch.setattr(agent, "_specs", None)
    monkeypatch.setattr(agent, "_specs_lock", asyncio.Lock())
    monkeypatch.setattr(mcp_hub, "specs", lambda: {})
    return mcp_tools.mcp


def _tool():
    return SimpleNamespace(
        name="read_example", description="Read an example",
        input_schema={"type": "object"},
        annotations=SimpleNamespace(read_only_hint=True),
    )


def test_concurrent_first_turns_share_complete_catalogue(discovery, monkeypatch):
    async def check():
        started = asyncio.Event()
        resume = asyncio.Event()
        calls = 0
        async def list_tools():
            nonlocal calls
            calls += 1
            started.set()
            await resume.wait()
            return [_tool()]

        monkeypatch.setattr(discovery, "list_tools", list_tools)
        visible = []
        async def chat(messages, tools):
            visible.append({t["function"]["name"] for t in tools})
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
                content="ready", tool_calls=None))])

        # The first caller is startup warmup; a user turn arrives before the MCP call returns.
        warmup = asyncio.create_task(agent.tool_specs())
        await started.wait()
        turns = [asyncio.create_task(agent.run("hello", chat=chat, spoken=True)) for _ in range(5)]
        await asyncio.sleep(0)
        resume.set()
        await asyncio.gather(warmup, *turns)
        assert calls == 1
        assert visible == [{"read_example"}] * 5

    asyncio.run(check())


def test_failed_discovery_does_not_poison_cache(discovery, monkeypatch):
    async def check():
        calls = 0
        async def list_tools():
            nonlocal calls
            calls += 1
            if calls == 1:
                raise ConnectionError("temporary discovery failure")
            return [_tool()]

        monkeypatch.setattr(discovery, "list_tools", list_tools)
        with pytest.raises(ConnectionError):
            await agent.tool_specs()
        assert "read_example" in await agent.tool_specs()
        assert calls == 2

    asyncio.run(check())


def test_cancelled_discovery_can_be_retried(discovery, monkeypatch):
    async def check():
        started = asyncio.Event()
        calls = 0
        async def list_tools():
            nonlocal calls
            calls += 1
            if calls == 1:
                started.set()
                await asyncio.Event().wait()
            return [_tool()]

        monkeypatch.setattr(discovery, "list_tools", list_tools)
        first = asyncio.create_task(agent.tool_specs())
        await started.wait()
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        assert "read_example" in await agent.tool_specs()
        assert calls == 2

    asyncio.run(check())
