"""Volume behaviour: no span is dropped, and per-cycle work stays linear.

The OTel BatchSpanProcessor is not back-pressured -- a full queue makes it
discard spans and log a warning -- so a big cycle used to lose most of its
spans (measured: 15% lost at 3000 spans, 70% at 12000, with the SDK's default
queue of 2048).  These tests pin the fix: periodic flushing bounds how many
spans are in flight, whatever the cycle's size.
"""

from __future__ import annotations

import time
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock, patch

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SpanExporter, SpanExportResult

from src.config import BridgeSettings
from src.export.span_builder import SpanBuilder
from src.extraction.models import AppInsightsEvent
from src.main import BridgePipeline
from src.reconstruction.span_models import SpanKind, SpanNode
from src.state.cursor import CursorState

BASE = datetime(2026, 12, 11, 10, 0, tzinfo=timezone.utc)


class SlowCountingExporter(SpanExporter):
    """Counts spans and simulates per-batch network latency."""

    def __init__(self, latency_s: float = 0.05) -> None:
        self.latency = latency_s
        self.count = 0

    def export(self, spans):  # noqa: D102
        self.count += len(spans)
        time.sleep(self.latency)
        return SpanExportResult.SUCCESS

    def shutdown(self):  # noqa: D102
        return None


def _tree(index: int, children: int) -> SpanNode:
    """One root with *children* leaves: 1 + children spans."""
    root = SpanNode(
        name=f"root-{index}",
        span_kind=SpanKind.AGENT,
        start_time=BASE,
        end_time=BASE + timedelta(seconds=1),
        conversation_id=f"conv-{index}",
    )
    for c in range(children):
        root.children.append(
            SpanNode(
                name=f"child-{index}-{c}",
                span_kind=SpanKind.TOOL,
                start_time=BASE,
                end_time=BASE + timedelta(milliseconds=500),
                conversation_id=f"conv-{index}",
            )
        )
    return root


def _event(conv: str, offset_ms: int, name: str = "BotMessageReceived") -> AppInsightsEvent:
    return AppInsightsEvent(
        timestamp=BASE + timedelta(milliseconds=offset_ms),
        name=name,
        conversation_id=conv,
        text="hello",
    )


def _settings(**overrides) -> BridgeSettings:
    defaults = dict(
        appinsights_resource_id=(
            "/subscriptions/t/resourceGroups/t/providers/microsoft.insights/components/t"
        ),
        arize_space_id="space",
        arize_api_key="key",
        buffer_grace_seconds=0,
    )
    defaults.update(overrides)
    return BridgeSettings(**defaults)


def _pipeline(settings: BridgeSettings, provider=None) -> BridgePipeline:
    with (
        patch("src.main.AppInsightsClient") as client_cls,
        patch("src.main.create_tracer_provider") as provider_factory,
        patch("src.main.Cursor") as cursor_cls,
    ):
        if provider is None:
            provider = MagicMock()
            provider.get_tracer.return_value = MagicMock()
            provider.force_flush.return_value = True
        provider_factory.return_value = provider
        cursor = MagicMock()
        cursor.load.return_value = CursorState()
        cursor_cls.return_value = cursor
        pipeline = BridgePipeline(settings)
        pipeline._client = client_cls.return_value
    return pipeline


class TestNoSpansDropped:
    def test_span_builder_reports_how_many_spans_it_emitted(self):
        provider = TracerProvider()
        builder = SpanBuilder(provider.get_tracer("t"))
        assert builder.export_trace_tree(_tree(0, 5), attributes_map=lambda n: {}) == 6

    @pytest.mark.parametrize("trees,children", [(400, 4)])
    def test_large_cycle_delivers_every_span(self, trees, children):
        """2000 spans through a queue of 512: all must arrive."""
        from opentelemetry.sdk.trace.export import BatchSpanProcessor

        exporter = SlowCountingExporter(latency_s=0.02)
        provider = TracerProvider()
        provider.add_span_processor(
            BatchSpanProcessor(exporter, max_queue_size=512, max_export_batch_size=128)
        )
        settings = _settings(span_queue_size=512, flush_every_spans=128)
        pipeline = _pipeline(settings, provider=provider)
        pipeline._span_builder = SpanBuilder(provider.get_tracer("t"))
        pipeline._mapper = MagicMock()
        pipeline._mapper.map_attributes.return_value = {}
        pipeline._mapper.span_name.side_effect = lambda n: n.name

        expected = trees * (1 + children)
        assert pipeline._export_trees([_tree(i, children) for i in range(trees)]) == trees
        provider.force_flush()
        provider.shutdown()
        assert exporter.count == expected

    def test_flush_runs_once_per_batch_of_spans(self):
        settings = _settings(span_queue_size=100, flush_every_spans=10)
        pipeline = _pipeline(settings)
        pipeline._span_builder = MagicMock()
        pipeline._span_builder.export_trace_tree.return_value = 5
        pipeline._mapper = MagicMock()

        pipeline._export_trees([_tree(i, 4) for i in range(10)])

        # 10 trees x 5 spans = 50 spans, flushed every 10 -> 5 flushes.
        assert pipeline._provider.force_flush.call_count == 5

    def test_flush_failure_does_not_abort_the_cycle(self):
        settings = _settings(flush_every_spans=1)
        pipeline = _pipeline(settings)
        pipeline._provider.force_flush.side_effect = RuntimeError("backend down")
        pipeline._span_builder = MagicMock()
        pipeline._span_builder.export_trace_tree.return_value = 3
        pipeline._mapper = MagicMock()

        assert pipeline._export_trees([_tree(0, 2), _tree(1, 2)]) == 2


class TestQueueSettings:
    def test_queue_size_reaches_the_processor(self):
        from src.export.otel_exporter import ExportTarget, create_tracer_provider

        target = ExportTarget(name="otlp", endpoint="http://localhost:4318/v1/traces",
                              protocol="http")
        provider = create_tracer_provider([target], max_queue_size=4242)
        processor = provider._active_span_processor._span_processors[0]
        assert processor._batch_processor._max_queue_size == 4242
        provider.shutdown()

    def test_flush_threshold_must_stay_below_the_queue(self):
        with pytest.raises(ValueError, match="below BRIDGE_SPAN_QUEUE_SIZE"):
            _settings(span_queue_size=1000, flush_every_spans=1000)

    def test_sizes_must_be_positive(self):
        with pytest.raises(ValueError, match="must be positive"):
            _settings(flush_every_spans=0)


class TestDedupBookkeeping:
    def test_exported_conversations_leave_no_keys_behind(self):
        """The cleanup must drop exactly the exported conversations' keys."""
        settings = _settings()
        pipeline = _pipeline(settings)
        events = [_event(f"conv-{c}", c * 10 + i) for c in range(25) for i in range(4)]
        pipeline._client.query_events.return_value = events
        pipeline._tree_builder = MagicMock()
        pipeline._tree_builder.build_trees.return_value = []

        assert pipeline.run_once() == len(events)
        assert pipeline._seen_event_keys == set()
        assert pipeline._event_buffer == {}

    def test_keys_of_still_buffered_conversations_survive(self):
        settings = _settings(buffer_grace_seconds=600)
        pipeline = _pipeline(settings)
        pipeline._client.query_events.return_value = [_event("conv-new", 0)]
        pipeline._tree_builder = MagicMock()
        pipeline._tree_builder.build_trees.return_value = []

        # Nothing is mature yet, so the key must stay for the next cycle's dedup.
        assert pipeline.run_once() == 0
        assert len(pipeline._seen_event_keys) == 1
        assert "conv-new" in pipeline._event_buffer

    def test_cleanup_is_linear_not_quadratic(self):
        """Doubling the events must not quadruple the cleanup time."""
        settings = _settings()

        def cleanup_seconds(conversations: int) -> float:
            pipeline = _pipeline(settings)
            events = [
                _event(f"conv-{c}", c * 100 + i) for c in range(conversations) for i in range(6)
            ]
            pipeline._client.query_events.return_value = events
            pipeline._tree_builder = MagicMock()
            pipeline._tree_builder.build_trees.return_value = []
            start = time.perf_counter()
            pipeline.run_once()
            return time.perf_counter() - start

        small = cleanup_seconds(400)
        large = cleanup_seconds(1600)
        # Quadratic would be ~16x for 4x the events; linear is ~4x.  Allow ample
        # slack for a loaded CI machine, but 16x must not pass.
        assert large < small * 10, f"cleanup looks superlinear: {small:.3f}s -> {large:.3f}s"


class TestRootSpanKind:
    """Dynatrace lists a trace under Distributed Traces only if its root is an
    entry point (SERVER/CONSUMER); an all-INTERNAL trace is stored but invisible."""

    @staticmethod
    def _export(root_kind=None):
        from opentelemetry.sdk.trace.export import SimpleSpanProcessor
        from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
            InMemorySpanExporter,
        )
        from opentelemetry.trace import SpanKind

        memory = InMemorySpanExporter()
        provider = TracerProvider()
        provider.add_span_processor(SimpleSpanProcessor(memory))
        kwargs = {} if root_kind is None else {"root_kind": root_kind}
        SpanBuilder(provider.get_tracer("t"), **kwargs).export_trace_tree(
            _tree(0, 2), attributes_map=lambda n: {}
        )
        return {s.name: s.kind for s in memory.get_finished_spans()}, SpanKind

    def test_default_keeps_every_span_internal(self):
        kinds, span_kind = self._export()
        assert set(kinds.values()) == {span_kind.INTERNAL}

    def test_server_root_only_the_root_is_an_entry_point(self):
        from opentelemetry.trace import SpanKind

        kinds, _ = self._export(SpanKind.SERVER)
        assert kinds["root-0"] == SpanKind.SERVER
        assert kinds["child-0-0"] == SpanKind.INTERNAL
        assert kinds["child-0-1"] == SpanKind.INTERNAL

    def test_setting_defaults_to_server(self):
        assert _settings().root_span_kind == "server"
        assert _settings(root_span_kind="internal").root_span_kind == "internal"


class TestIngestionCursor:
    """In ingestion mode the held-back cursor must use the ingestion clock."""

    def test_buffered_events_hold_cursor_at_ingestion_time(self) -> None:
        from datetime import datetime, timedelta, timezone
        from unittest.mock import MagicMock, patch

        from src.config import BridgeSettings
        from src.extraction.models import AppInsightsEvent
        from src.main import BridgePipeline

        settings = BridgeSettings(
            appinsights_resource_id="r", otlp_endpoint="http://127.0.0.1:1",
            cursor_path="/nonexistent/x.json", buffer_grace_seconds=600,
        )
        with patch("src.main.AppInsightsClient") as cls:
            p = BridgePipeline(settings)
        now = datetime.now(timezone.utc)
        ev = AppInsightsEvent(
            timestamp=now - timedelta(minutes=10),          # old event ...
            ingested_at=now - timedelta(seconds=45),        # ... ingested just now
            name="BotMessageReceived", conversation_id="c1",
        )
        other = AppInsightsEvent(
            timestamp=now - timedelta(minutes=20), ingested_at=now - timedelta(minutes=19),
            name="BotMessageReceived", conversation_id="c2",
        )
        cls.return_value.query_events.return_value = [ev, other]
        p._cursor = MagicMock()
        state = MagicMock()
        state.last_processed_timestamp = None
        p._cursor.load.return_value = state
        p._buffer_first_seen["c2"] = now - timedelta(hours=1)  # c2 matured, c1 still held
        p._event_buffer["c2"] = [other]
        p._seen_event_keys.add((other.timestamp.isoformat(), other.name, "c2"))
        cls.return_value.query_events.return_value = [ev]
        p.run_once()
        held = state.last_processed_timestamp
        assert held == ev.ingested_at - timedelta(microseconds=1)
        p._provider.shutdown()


class TestPerAgentServices:
    """service.name is a Resource attribute, so each agent needs its own provider."""

    def _root(self, agent):
        node = _tree(0, 1)
        node.agent_name = agent
        return node

    def _pipe(self, **overrides):
        return _pipeline(_settings(**overrides))

    def _spy(self):
        created = []

        def fake(targets, *, service_name, **kw):
            provider = MagicMock()
            provider.service = service_name
            provider.force_flush.return_value = True
            created.append(provider)
            return provider

        return created, fake

    def test_each_agent_gets_its_own_service(self):
        pipe = self._pipe()
        created, fake = self._spy()
        with patch("src.main.create_tracer_provider", side_effect=fake):
            a1 = pipe._builder_for(self._root("Agent A"))
            a2 = pipe._builder_for(self._root("Agent A"))
            b = pipe._builder_for(self._root("Agent B"))
        assert a1 is a2 and a1 is not b
        assert [p.service for p in created] == ["Agent A", "Agent B"]

    def test_missing_agent_name_uses_default_service(self):
        pipe = self._pipe()
        assert pipe._builder_for(self._root(None)) is pipe._span_builder
        assert pipe._builder_for(self._root("  ")) is pipe._span_builder

    def test_fixed_mode_never_splits(self):
        pipe = self._pipe(service_name_mode="fixed")
        assert pipe._builder_for(self._root("Agent A")) is pipe._span_builder
        assert pipe._agent_routes == {}

    def test_cap_falls_back_to_default_service(self):
        pipe = self._pipe(max_agent_services=1)
        created, fake = self._spy()
        with patch("src.main.create_tracer_provider", side_effect=fake):
            first = pipe._builder_for(self._root("A"))
            over = pipe._builder_for(self._root("B"))
        assert first is not pipe._span_builder
        assert over is pipe._span_builder
        assert len(created) == 1

    def test_flush_and_shutdown_cover_every_provider(self):
        pipe = self._pipe()
        created, fake = self._spy()
        with patch("src.main.create_tracer_provider", side_effect=fake):
            pipe._builder_for(self._root("A"))
            pipe._builder_for(self._root("B"))
        assert pipe._flush() is True
        for p in created:
            p.force_flush.assert_called()
        created[0].force_flush.return_value = False
        assert pipe._flush() is False
        with patch("src.main.shutdown_tracer_provider") as shutdown:
            pipe._shutdown_providers()
        assert shutdown.call_count == 3  # default + two agents

    def test_default_mode_is_agent(self):
        assert _settings().service_name_mode == "agent"


class TestIdleCursor:
    def test_empty_cycle_advances_cursor(self):
        pipe = _pipeline(_settings())
        pipe._client.query_events.return_value = []
        store = {}
        pipe._cursor.load.side_effect = lambda: store.get("s", CursorState())
        pipe._cursor.save.side_effect = lambda st: store.__setitem__("s", st)
        pipe.run_once()
        advanced = store["s"].last_processed_timestamp
        assert advanced is not None
        pipe.run_once()
        start = pipe._client.query_events.call_args.kwargs["start_time"]
        assert start == advanced
