"""Building planning context must not stall concurrent voice turns."""
import asyncio
import threading
from types import SimpleNamespace

from app import agent, context, mcp_hub


def test_context_retrieval_does_not_hold_other_turns(monkeypatch):
    monkeypatch.setattr(agent, "_specs", {})
    monkeypatch.setattr(mcp_hub, "specs", lambda: {})
    thread_ids = []
    started = threading.Event()
    release = threading.Event()

    def slow_build(*args, **kwargs):
        thread_ids.append(threading.get_ident())
        started.set()
        # Bound this even against the blocking baseline so a regression cannot hang pytest.
        release.wait(timeout=0.5)
        return {}

    monkeypatch.setattr(context, "build", slow_build)
    async def chat(messages, tools):
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
            content="ready", tool_calls=None))])

    async def check():
        current = threading.get_ident()
        text_turn = asyncio.create_task(agent.run("remember this", chat=chat))
        try:
            await asyncio.wait_for(asyncio.to_thread(started.wait, 1), 2)
            voice_turn = await agent.run("hello", chat=chat, spoken=True)
            assert voice_turn["reply"] == "ready"
            assert not text_turn.done()
            assert thread_ids and thread_ids[0] != current
        finally:
            release.set()
            await text_turn

    asyncio.run(check())


def test_cancelled_context_build_never_publishes(monkeypatch):
    from app.events import bus

    started = threading.Event()
    release = threading.Event()
    calls = []

    def slow_build(*args, **kwargs):
        started.set()
        release.wait(timeout=1)
        return {}

    monkeypatch.setattr(context, "build", slow_build)
    monkeypatch.setattr(bus, "publish", lambda *args, **kwargs: calls.append(args))

    async def check():
        task = asyncio.create_task(context.build_async({"instruction": "test"}, {"people": []}))
        try:
            assert await asyncio.to_thread(started.wait, 1)
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
            else:
                raise AssertionError("cancellation was swallowed")
        finally:
            release.set()

    asyncio.run(check())
    assert calls == []


def test_concurrent_embeddings_do_not_overlap(monkeypatch):
    import concurrent.futures
    import numpy as np
    from app import embeddings

    first_started = threading.Event()
    release = threading.Event()
    second_started = threading.Event()
    calls = []
    class Model:
        def embed(self, texts):
            calls.append(texts)
            if len(calls) == 1:
                first_started.set()
                release.wait(timeout=1)
            else:
                second_started.set()
            return [[3, 4]]

    monkeypatch.setitem(embeddings._state, "model", Model())
    monkeypatch.setitem(embeddings._live, "until", 0)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(embeddings.embed, ["one"])
        assert first_started.wait(timeout=1)
        attempting = threading.Event()
        def second():
            attempting.set()
            return embeddings.embed(["two"])
        next_result = pool.submit(second)
        try:
            assert attempting.wait(timeout=1)
            assert not second_started.wait(timeout=0.1)
        finally:
            release.set()
        np.testing.assert_allclose(first.result(), [[0.6, 0.8]])
        np.testing.assert_allclose(next_result.result(), [[0.6, 0.8]])


def test_async_context_matches_sync_for_empty_snapshot(monkeypatch):
    from app import memory
    from app.events import bus
    monkeypatch.setattr(memory, "context_snapshot", lambda *_: {
        "people": [], "relevant_memories": [], "profile": {}
    })
    calls = []
    monkeypatch.setattr(bus, "publish", lambda *args, **kwargs: calls.append((args, kwargs)))
    task = {"id": "", "instruction": "hello", "session_id": None}
    sync = context.build(task, {}, publish=True)
    async_result = asyncio.run(context.build_async(task, {}, publish=True))
    assert sync == async_result
    assert calls[0] == calls[1]


def test_waiting_embedding_is_skipped_when_live_voice_starts(monkeypatch):
    import concurrent.futures
    from app import embeddings

    first_started = threading.Event()
    release = threading.Event()
    calls = []
    class Model:
        def embed(self, texts):
            calls.append(texts)
            first_started.set()
            release.wait(timeout=1)
            return [[3, 4]]

    monkeypatch.setitem(embeddings._state, "model", Model())
    monkeypatch.setitem(embeddings._live, "until", 0)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(embeddings.embed, ["one"])
        assert first_started.wait(timeout=1)
        attempting = threading.Event()
        def second():
            attempting.set()
            return embeddings.embed(["two"])
        pending = pool.submit(second)
        try:
            assert attempting.wait(timeout=1)
            embeddings.set_live(True)
        finally:
            release.set()
        first.result()
        assert pending.result() is None
        assert calls == [["one"]]
