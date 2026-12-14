"""Tests for span-drop protection, the ingestion-time window and cursor handling."""

from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock, patch

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SpanExporter, SpanExportResult

from src.config import BridgeSettings
from src.export.span_builder import SpanBuilder
from src.extraction.models import AppInsightsEvent
from src.extraction.queries import build_custom_events_query
from src.main import BridgePipeline
from src.reconstruction.span_models import SpanKind, SpanNode
from src.state.cursor import CursorState

T0 = datetime(2026, 3, 4, 12, 0, 0, tzinfo=timezone.utc)


def _settings(**overrides) -> BridgeSettings:
    base = dict(
        appinsights_resource_id="r",
        arize_space_id="s",
        arize_api_key="k",
        cursor_path="/nonexistent/should-not-be-written.json",
    )
    base.update(overrides)
    return BridgeSettings(**base)


def _node(i: int, children: int) -> SpanNode:
    kids = [
        SpanNode(
            name=f"child-{i}-{j}", span_kind=SpanKind.CHAIN, start_time=T0,
            end_time=T0 + timedelta(seconds=1), conversation_id=f"c{i}",
        )
        for j in range(children)
    ]
    return SpanNode(
        name=f"root-{i}", span_kind=SpanKind.AGENT, start_time=T0,
        end_time=T0 + timedelta(seconds=2), conversation_id=f"c{i}", children=kids,
    )


def _pipeline(settings: BridgeSettings, provider=None) -> BridgePipeline:
    with (
        patch("src.main.AppInsightsClient") as client_cls,
        patch("src.main.create_tracer_provider") as factory,
        patch("src.main.Cursor") as cursor_cls,
    ):
        if provider is None:
            provider = MagicMock()
            provider.force_flush.return_value = True
        factory.return_value = provider
        cursor = MagicMock()
        cursor.load.return_value = CursorState()
        cursor_cls.return_value = cursor
        pipeline = BridgePipeline(settings)
        pipeline._client = client_cls.return_value
    return pipeline


class _SlowExporter(SpanExporter):
    def __init__(self) -> None:
        self.count = 0

    def export(self, spans):
        import time

        time.sleep(0.02)
        self.count += len(spans)
        return SpanExportResult.SUCCESS

    def shutdown(self) -> None:
        pass


class TestNoSpansDropped:
    def test_builder_reports_spans_emitted(self):
        builder = SpanBuilder(TracerProvider().get_tracer("t"))
        assert builder.export_trace_tree(_node(0, 5), attributes_map=lambda n: {}) == 6

    def test_large_cycle_delivers_every_span(self):
        """2000 spans through a queue of 512 must all arrive."""
        exporter = _SlowExporter()
        provider = TracerProvider()
        provider.add_span_processor(
            BatchSpanProcessor(exporter, max_queue_size=512, max_export_batch_size=128)
        )
        pipeline = _pipeline(_settings(span_queue_size=512, flush_every_spans=128), provider)
        pipeline._span_builder = SpanBuilder(provider.get_tracer("t"))
        pipeline._mapper = MagicMock()
        pipeline._mapper.map_attributes.return_value = {}
        assert pipeline._export_trees([_node(i, 4) for i in range(400)]) == 400
        provider.force_flush()
        assert exporter.count == 2000

    def test_flush_failure_does_not_raise(self):
        pipeline = _pipeline(_settings())
        pipeline._provider.force_flush.side_effect = RuntimeError("backend down")
        assert pipeline._flush() is False

    def test_flush_must_fit_in_queue(self):
        with pytest.raises(ValueError):
            _settings(span_queue_size=100, flush_every_spans=100)


class TestDedupBookkeeping:
    def test_cleanup_scans_only_own_events(self):
        pipeline = _pipeline(_settings())
        events = [
            AppInsightsEvent(
                timestamp=T0 + timedelta(milliseconds=i), name="BotMessageReceived",
                conversation_id=f"conv-{i % 50}",
            )
            for i in range(2000)
        ]
        pipeline._client.query_events.return_value = events
        pipeline._tree_builder = MagicMock()
        pipeline._tree_builder.build_trees.return_value = []
        pipeline.run_once()
        assert pipeline._seen_event_keys == set()


class TestIngestionWindow:
    START = datetime(2025, 1, 15, 10, 0, 0, tzinfo=timezone.utc)
    END = datetime(2025, 1, 15, 10, 1, 0, tzinfo=timezone.utc)

    def test_bounds_ingestion_time(self):
        q = build_custom_events_query(self.START, self.END, False, window_by="ingestion")
        assert f"ingested_at >= datetime({self.START.isoformat()})" in q
        assert f"ingested_at < datetime({self.END.isoformat()})" in q
        assert "timestamp < datetime" not in q

    def test_event_window_is_unchanged(self):
        q = build_custom_events_query(self.START, self.END, False)
        assert "ingested_at" not in q
        assert f"timestamp < datetime({self.END.isoformat()})" in q

    def test_unknown_mode_rejected(self):
        with pytest.raises(ValueError):
            build_custom_events_query(self.START, self.END, False, window_by="bogus")

    def test_row_parses_ingested_at(self):
        ev = AppInsightsEvent.from_query_row({
            "timestamp": "2025-01-15T10:00:00Z", "ingested_at": "2025-01-15T10:00:40Z",
            "name": "BotMessageReceived", "customDimensions": {"conversationId": "c"},
        })
        assert (ev.ingested_at - ev.timestamp).total_seconds() == 40

    def test_default_lag_depends_on_window(self):
        assert _settings().effective_ingestion_lag_seconds == 30
        assert _settings(window_by="event").effective_ingestion_lag_seconds == 300
        assert _settings(ingestion_lag_seconds=7).effective_ingestion_lag_seconds == 7

    def test_buffered_events_hold_cursor_at_ingestion_time(self):
        pipeline = _pipeline(_settings(buffer_grace_seconds=600))
        now = datetime.now(timezone.utc)
        held = AppInsightsEvent(
            timestamp=now - timedelta(minutes=10), ingested_at=now - timedelta(seconds=45),
            name="BotMessageReceived", conversation_id="c1",
        )
        old = AppInsightsEvent(
            timestamp=now - timedelta(minutes=20), ingested_at=now - timedelta(minutes=19),
            name="BotMessageReceived", conversation_id="c2",
        )
        pipeline._buffer_first_seen["c2"] = now - timedelta(hours=1)
        pipeline._event_buffer["c2"] = [old]
        pipeline._seen_event_keys.add((old.timestamp.isoformat(), old.name, "c2"))
        pipeline._client.query_events.return_value = [held]
        state = MagicMock()
        state.last_processed_timestamp = None
        pipeline._cursor.load.return_value = state
        pipeline._tree_builder = MagicMock()
        pipeline._tree_builder.build_trees.return_value = []
        pipeline.run_once()
        assert state.last_processed_timestamp == held.ingested_at - timedelta(microseconds=1)


class TestIdleCursor:
    def test_empty_cycle_advances_cursor(self):
        pipeline = _pipeline(_settings())
        pipeline._client.query_events.return_value = []
        store = {}
        pipeline._cursor.load.side_effect = lambda: store.get("s", CursorState())
        pipeline._cursor.save.side_effect = lambda st: store.__setitem__("s", st)
        pipeline.run_once()
        advanced = store["s"].last_processed_timestamp
        assert advanced is not None
        pipeline.run_once()
        start = pipeline._client.query_events.call_args.kwargs["start_time"]
        assert start == advanced
