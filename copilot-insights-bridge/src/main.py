"""Pipeline orchestration for the Copilot Studio bridge (Dynatrace / Arize AX / OTLP)."""

import argparse
import logging
import math
import sys
import time
from datetime import datetime, timedelta, timezone

from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.trace import SpanKind

from src.config import BridgeSettings
from src.export.otel_exporter import (
    build_targets,
    create_tracer_provider,
    shutdown_tracer_provider,
)
from src.export.span_builder import SpanBuilder
from src.extraction.client import AppInsightsClient
from src.extraction.models import AppInsightsEvent
from src.health import HealthState, start_health_server
from src.logging_config import configure_logging
from src.reconstruction.span_models import SpanNode
from src.reconstruction.tree_builder import TraceTreeBuilder
from src.state.cursor import Cursor
from src.transformation.factory import build_mapper

logger = logging.getLogger(__name__)

_ROOT_KINDS = {"server": SpanKind.SERVER, "internal": SpanKind.INTERNAL}


def _event_dedup_key(event: AppInsightsEvent) -> tuple[str, str, str]:
    """Return a deduplication key for an event."""
    return (event.timestamp.isoformat(), event.name, event.conversation_id)


class BridgePipeline:
    """Wires together extraction, reconstruction, transformation, and export."""

    def __init__(self, settings: BridgeSettings) -> None:
        self._settings = settings
        self._client = AppInsightsClient(resource_id=settings.appinsights_resource_id)
        self._tree_builder = TraceTreeBuilder()
        self._mapper = build_mapper(settings)
        self._provider = create_tracer_provider(
            build_targets(settings),
            service_name=settings.service_name,
            arize_project_name=(
                settings.arize_project_name if "arize" in settings.targets else None
            ),
            max_queue_size=settings.span_queue_size,
        )
        self._warn_if_window_exceeds_age_limit()
        self._span_builder = SpanBuilder(
            self._provider.get_tracer("copilot-bridge"),
            root_kind=_ROOT_KINDS[settings.root_span_kind],
        )
        self._cursor = Cursor(cursor_path=settings.cursor_path)
        # service.name is a Resource attribute, so "agent" mode keeps one
        # provider + span builder per agent next to the default (fallback) one.
        self._agent_routes: dict[str, tuple[TracerProvider, SpanBuilder]] = {}
        self._cap_warned = False

        # Event buffer: accumulate events per conversation_id until grace period elapses
        self._event_buffer: dict[str, list[AppInsightsEvent]] = {}
        self._buffer_first_seen: dict[str, datetime] = {}
        self._seen_event_keys: set[tuple[str, str, str]] = set()

    def _warn_if_window_exceeds_age_limit(self) -> None:
        s = self._settings
        max_age = s.effective_max_span_age_minutes
        if not max_age:
            return
        lag = s.effective_ingestion_lag_seconds + s.buffer_grace_seconds
        worst = lag / 60 + s.poll_interval_minutes
        if worst >= max_age:
            logger.warning(
                "Ingestion lag + grace + poll interval (~%.0f min) is not under the "
                "%d-minute span age limit; some spans may be dropped by the backend.",
                worst,
                max_age,
            )

    def _warn_on_stale_events(self, events: list[AppInsightsEvent], now: datetime) -> None:
        """Warn about late events whose own timestamp the backend will discard.

        An ingestion window picks up late events, but Dynatrace still drops
        spans whose start time is older than its age limit (HTTP 200, no error).
        """
        max_age = self._settings.effective_max_span_age_minutes
        if not max_age or self._settings.window_by != "ingestion":
            return
        floor = now - timedelta(minutes=max_age)
        stale = sum(1 for e in events if e.timestamp < floor)
        if stale:
            logger.warning(
                "%d of %d events are older than the %d-minute span age limit and "
                "will likely be dropped by the backend",
                stale, len(events), max_age,
            )

    def _flush(self) -> bool:
        """Drain the exporter queues.  Never raises: spans are already queued."""
        flushed = True
        for provider in self._all_providers():
            try:
                ok = provider.force_flush()
            except Exception:
                logger.warning("force_flush() failed; spans may be delayed", exc_info=True)
                flushed = False
                continue
            if not ok:
                logger.warning("force_flush() timed out; spans may be delayed")
                flushed = False
        return flushed

    def _all_providers(self) -> list[TracerProvider]:
        return [self._provider, *(p for p, _ in self._agent_routes.values())]

    def _builder_for(self, root: SpanNode) -> SpanBuilder:
        """Pick the span builder (and so the service) for one trace tree."""
        if self._settings.service_name_mode != "agent":
            return self._span_builder
        agent = (root.agent_name or "").strip()
        if not agent or agent == self._settings.service_name:
            return self._span_builder
        route = self._agent_routes.get(agent)
        if route is None:
            if len(self._agent_routes) >= self._settings.max_agent_services:
                if not self._cap_warned:
                    self._cap_warned = True
                    logger.warning(
                        "More than %d agents seen; further agents are exported under "
                        "service %r (raise BRIDGE_MAX_AGENT_SERVICES to change)",
                        self._settings.max_agent_services,
                        self._settings.service_name,
                    )
                return self._span_builder
            provider = create_tracer_provider(
                build_targets(self._settings),
                service_name=agent,
                arize_project_name=(
                    self._settings.arize_project_name
                    if "arize" in self._settings.targets
                    else None
                ),
                max_queue_size=self._settings.span_queue_size,
            )
            builder = SpanBuilder(
                provider.get_tracer("copilot-bridge"),
                root_kind=_ROOT_KINDS[self._settings.root_span_kind],
            )
            route = self._agent_routes[agent] = (provider, builder)
            logger.info("Created service %r for agent", agent)
        return route[1]

    def _shutdown_providers(self) -> None:
        for provider in self._all_providers():
            try:
                shutdown_tracer_provider(provider)
            except Exception:
                logger.warning("Shutdown tracer provider failed", exc_info=True)

    def _export_trees(self, trees: list[SpanNode]) -> int:
        """Emit every tree, flushing often enough that no span is dropped.

        The OTel BatchSpanProcessor is not back-pressured: once its queue is
        full it discards spans and only logs a warning, and this loop emits
        far faster than OTLP export drains.  Flushing every
        ``flush_every_spans`` spans bounds how many are ever in flight, so a
        cycle of any size is delivered whole.
        """
        exported = 0
        pending = 0
        limit = self._settings.flush_every_spans
        for root in trees:
            try:
                pending += self._builder_for(root).export_trace_tree(
                    root,
                    attributes_map=self._mapper.map_attributes,
                    name_map=self._mapper.span_name,
                )
                exported += 1
            except Exception:
                logger.exception("Failed to export tree rooted at %s", root)
            if pending >= limit:
                self._flush()
                pending = 0
        return exported

    def run_once(self) -> int:
        """Execute a single poll cycle. Returns the number of events exported."""
        state = self._cursor.load()
        now = datetime.now(timezone.utc)
        grace = self._settings.buffer_grace_seconds

        start_time = state.last_processed_timestamp or (
            now - timedelta(hours=self._settings.initial_lookback_hours)
        )
        end_time = now - timedelta(seconds=self._settings.effective_ingestion_lag_seconds)

        # Dynatrace answers HTTP 200 for spans older than ~30-60 min but silently
        # drops them, so never query further back than the backend will keep.
        max_age = self._settings.effective_max_span_age_minutes
        if max_age:
            floor = now - timedelta(minutes=max_age)
            if start_time < floor:
                logger.warning(
                    "Skipping %s -> %s: older than the %d-minute span age limit "
                    "(the backend would drop it without an error)",
                    start_time,
                    floor,
                    max_age,
                )
                start_time = floor

        if start_time >= end_time:
            logger.debug("Time window is empty, skipping cycle")
            return 0

        # query_events: let Azure errors propagate so run_loop() can track failures
        events = self._client.query_events(
            start_time=start_time,
            end_time=end_time,
            exclude_design_mode=self._settings.exclude_design_mode,
            window_by=self._settings.window_by,
            event_time_margin=timedelta(
                minutes=self._settings.event_time_margin_minutes
            ),
        )
        self._warn_on_stale_events(events, now)

        # Dedup against already-buffered events (overlapping query window)
        new_events: list[AppInsightsEvent] = []
        for event in events:
            key = _event_dedup_key(event)
            if key not in self._seen_event_keys:
                self._seen_event_keys.add(key)
                new_events.append(event)

        # Buffer new events by conversation_id
        for event in new_events:
            conv_id = event.conversation_id
            if conv_id not in self._event_buffer:
                self._event_buffer[conv_id] = []
                self._buffer_first_seen[conv_id] = now
            self._event_buffer[conv_id].append(event)

        if not self._event_buffer:
            if not events:
                logger.info("No new events in window %s -> %s", start_time, end_time)
                # Nothing buffered and nothing returned: the window is fully
                # covered, so move the cursor.  Otherwise every empty cycle
                # re-queries (and re-warns about) the same stretch.
                state.last_processed_timestamp = end_time
                state.last_run_at = now
                try:
                    self._cursor.save(state)
                except OSError:
                    logger.warning("Failed to save cursor", exc_info=True)
            return 0

        # Determine mature conversations
        if grace == 0:
            mature_conv_ids = set(self._event_buffer.keys())
        else:
            mature_conv_ids = {
                conv_id
                for conv_id, first_seen in self._buffer_first_seen.items()
                if (now - first_seen).total_seconds() >= grace
            }

        if not mature_conv_ids:
            logger.info(
                "All %d buffered conversations still within grace period",
                len(self._event_buffer),
            )
            return 0

        # Collect events from mature conversations
        mature_events: list[AppInsightsEvent] = []
        for conv_id in mature_conv_ids:
            conv_events = self._event_buffer.pop(conv_id)
            self._buffer_first_seen.pop(conv_id, None)
            # Forget this conversation's keys so memory doesn't grow unbounded.
            # Scan only its own events: re-filtering the accumulated list once
            # per conversation made this quadratic (7.7 s for 48k events).
            self._seen_event_keys.difference_update(
                _event_dedup_key(e) for e in conv_events
            )
            mature_events.extend(conv_events)

        logger.info(
            "Exporting %d events from %d mature conversations (%d conversations still buffered)",
            len(mature_events),
            len(mature_conv_ids),
            len(self._event_buffer),
        )
        trees = self._tree_builder.build_trees(mature_events)

        exported = self._export_trees(trees)

        # Final flush: swallow errors -- spans are queued in BatchSpanProcessor
        # which has its own retry. Don't block cursor advancement.
        self._flush()

        # Advance cursor: don't move past events still in the buffer
        if self._event_buffer:
            # The cursor is in the same clock as the query window.
            oldest_buffered = min(
                (e.ingested_at or e.timestamp)
                for events_list in self._event_buffer.values()
                for e in events_list
            )
            state.last_processed_timestamp = oldest_buffered - timedelta(microseconds=1)
        else:
            state.last_processed_timestamp = end_time

        state.last_run_at = now
        state.events_processed_count += len(mature_events)
        try:
            self._cursor.save(state)
        except OSError:
            logger.warning("Failed to save cursor; duplicates possible next cycle", exc_info=True)

        logger.info(
            "Cycle complete: %d events, %d trees exported", len(mature_events), exported
        )
        return len(mature_events)

    def _flush_buffer(self) -> int:
        """Export ALL buffered events regardless of grace period.

        Called during shutdown to avoid losing buffered data.
        Returns the number of events flushed.
        """
        if not self._event_buffer:
            return 0

        all_events: list[AppInsightsEvent] = []
        for events_list in self._event_buffer.values():
            all_events.extend(events_list)

        self._event_buffer.clear()
        self._buffer_first_seen.clear()
        self._seen_event_keys.clear()

        if not all_events:
            return 0

        logger.info("Flushing %d buffered events on shutdown", len(all_events))
        trees = self._tree_builder.build_trees(all_events)

        self._export_trees(trees)

        return len(all_events)

    def _backoff_seconds(self, consecutive_failures: int) -> float:
        """Compute exponential backoff sleep duration."""
        raw = self._settings.backoff_base_seconds * math.pow(
            2, consecutive_failures - 1
        )
        return min(raw, self._settings.backoff_max_seconds)

    def run_loop(self, health_state: HealthState | None = None) -> None:
        """Continuously poll until interrupted, with exponential backoff on failures."""
        interval = self._settings.poll_interval_minutes * 60
        consecutive_failures = 0
        logger.info(
            "Starting bridge loop (poll every %d min)", self._settings.poll_interval_minutes
        )
        try:
            while True:
                try:
                    self.run_once()
                    consecutive_failures = 0
                    if health_state is not None:
                        health_state.record_success(self._cursor.load())
                    time.sleep(interval)
                except KeyboardInterrupt:
                    raise
                except Exception as exc:
                    consecutive_failures += 1
                    if health_state is not None:
                        health_state.record_failure(exc)
                    backoff = self._backoff_seconds(consecutive_failures)
                    if consecutive_failures >= self._settings.max_consecutive_failures:
                        logger.error(
                            "ALERT: %d consecutive failures (backoff %.0fs)",
                            consecutive_failures,
                            backoff,
                            exc_info=True,
                        )
                    else:
                        logger.warning(
                            "Cycle failed (%d consecutive, backoff %.0fs)",
                            consecutive_failures,
                            backoff,
                            exc_info=True,
                        )
                    time.sleep(backoff)
        except KeyboardInterrupt:
            logger.info("Shutting down bridge")
        finally:
            self._flush_buffer()
            self._flush()
            self._shutdown_providers()


def run_single_cycle(pipeline: BridgePipeline) -> int:
    """Run exactly one cycle, flush and shut down.  Returns a process exit code.

    For scheduled runs (Container Apps Job, cron).  The cursor file carries
    state between runs, so it must live on persistent storage.
    """
    try:
        count = pipeline.run_once()
        pipeline._flush_buffer()
        flushed = pipeline._flush()
        if not flushed:
            logger.warning("force_flush() timed out; some spans may not have been delivered")
        logger.info("Single cycle complete: %d events", count)
        return 0
    except Exception:
        logger.exception("Single cycle failed")
        return 1
    finally:
        pipeline._shutdown_providers()


def main(argv: list[str] | None = None) -> None:
    """Entry point: load settings and start the polling loop (or one cycle)."""
    parser = argparse.ArgumentParser(description="Copilot Studio telemetry bridge")
    parser.add_argument(
        "--once",
        action="store_true",
        help="Run a single poll cycle and exit (for scheduled jobs)",
    )
    args = parser.parse_args(argv)

    settings = BridgeSettings()  # type: ignore[call-arg]
    configure_logging(fmt=settings.log_format)

    if args.once:
        if settings.buffer_grace_seconds:
            logger.info("--once: ignoring BRIDGE_BUFFER_GRACE_SECONDS (buffer is in memory)")
            settings.buffer_grace_seconds = 0
        sys.exit(run_single_cycle(BridgePipeline(settings)))

    health_state = HealthState(
        poll_interval_seconds=settings.poll_interval_minutes * 60,
        max_consecutive_failures=settings.max_consecutive_failures,
    )
    if settings.health_check_enabled:
        start_health_server(health_state, port=settings.health_check_port)

    pipeline = BridgePipeline(settings)
    pipeline.run_loop(health_state=health_state)


if __name__ == "__main__":
    main()
