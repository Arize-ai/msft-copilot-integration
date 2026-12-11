"""Bridge configuration via environment variables (prefix ``BRIDGE_``)."""

from __future__ import annotations

from typing import Literal

from pydantic import SecretStr, model_validator
from pydantic_settings import BaseSettings

TARGET_NAMES = ("dynatrace", "arize", "otlp")

# Measured on a Dynatrace sprint tenant (2026-12-11): a span 30 min old was
# stored, spans 1 h old and older got HTTP 200 and were silently dropped.
# Stay safely under the lower bound.
_DEFAULT_DT_MAX_SPAN_AGE_MINUTES = 25


class ExportSettings(BaseSettings):
    """Export-side settings shared by the bridge service and the import script.

    Targets are inferred from the credentials present unless
    ``BRIDGE_EXPORT_TARGETS`` (comma-separated: dynatrace, arize, otlp) is set.
    """

    model_config = {"env_prefix": "BRIDGE_"}

    export_targets: str | None = None
    semconv: Literal["genai", "openinference", "both"] | None = None
    capture_content: bool = True

    # Resource / agent identity
    service_name: str = "copilot-studio"
    agent_name: str | None = None  # fallback when App Insights gives none
    model_name: str | None = None  # opt-in; Copilot Studio telemetry has no model

    # Dynatrace (OTLP/HTTP, protobuf)
    dt_endpoint: str | None = None  # https://<env>.live.dynatrace.com
    dt_api_token: SecretStr | None = None
    dt_auth_scheme: Literal["auto", "api-token", "bearer"] = "auto"
    max_span_age_minutes: int | None = None  # None = 25 with Dynatrace, else off

    # Arize AX
    arize_space_id: str | None = None
    arize_api_key: SecretStr | None = None
    arize_project_name: str = "copilot-studio"
    arize_protocol: Literal["grpc", "http"] = "grpc"

    # Generic OTLP/HTTP target, e.g. an OpenTelemetry Collector
    otlp_endpoint: str | None = None  # base URL; /v1/traces is appended
    otlp_headers: SecretStr | None = None  # "k1=v1,k2=v2"

    # Export back-pressure.  The OTel BatchSpanProcessor drops spans, with only
    # a library warning, once its queue is full: the builder emits far faster
    # than OTLP export drains.  Measured with the SDK default queue of 2048,
    # one cycle of 3000 spans lost 15% and one of 12000 lost 70%.  So size the
    # queue generously AND flush every ``flush_every_spans`` spans, which caps
    # how many can be in flight whatever the cycle's volume.
    # Span kind of each turn's root (invoke_agent) span.  "server" makes it an
    # entry point, so Dynatrace creates a service and lists it in Distributed
    # Traces; with "internal" the spans are stored but those views stay empty.
    root_span_kind: Literal["server", "internal"] = "server"
    # "fixed": every span goes to one service (service_name).  "agent": one
    # Dynatrace service per Copilot Studio agent, named after the agent;
    # service_name is the fallback when a trace has no agent name.  service.name
    # is a Resource attribute (a span-level one is ignored by Dynatrace), so
    # each agent gets its own tracer provider.
    service_name_mode: Literal["fixed", "agent"] = "agent"
    # In "agent" mode, at most this many agent services are created; further
    # agents fall back to service_name so a bad name cannot make unbounded services.
    max_agent_services: int = 20

    span_queue_size: int = 8192
    flush_every_spans: int = 2000

    @model_validator(mode="after")
    def _check_targets(self) -> ExportSettings:
        targets = self.targets  # raises on unknown names / nothing configured
        missing: list[str] = []
        if "dynatrace" in targets:
            if not self.dt_endpoint:
                missing.append("BRIDGE_DT_ENDPOINT")
            if self.dt_api_token is None:
                missing.append("BRIDGE_DT_API_TOKEN")
        if "arize" in targets:
            if not self.arize_space_id:
                missing.append("BRIDGE_ARIZE_SPACE_ID")
            if self.arize_api_key is None:
                missing.append("BRIDGE_ARIZE_API_KEY")
        if "otlp" in targets and not self.otlp_endpoint:
            missing.append("BRIDGE_OTLP_ENDPOINT")
        if missing:
            raise ValueError(
                f"Export target(s) {sorted(targets)} need: {', '.join(missing)}"
            )
        return self

    @model_validator(mode="after")
    def _check_flush_fits_queue(self) -> ExportSettings:
        if self.span_queue_size < 1 or self.flush_every_spans < 1:
            raise ValueError(
                "BRIDGE_SPAN_QUEUE_SIZE and BRIDGE_FLUSH_EVERY_SPANS must be positive"
            )
        if self.flush_every_spans >= self.span_queue_size:
            raise ValueError(
                "BRIDGE_FLUSH_EVERY_SPANS must be below BRIDGE_SPAN_QUEUE_SIZE "
                f"({self.flush_every_spans} >= {self.span_queue_size}); otherwise the "
                "exporter queue can overflow and spans are dropped silently."
            )
        return self

    @property
    def targets(self) -> list[str]:
        if self.export_targets:
            names = [t.strip().lower() for t in self.export_targets.split(",") if t.strip()]
            unknown = [n for n in names if n not in TARGET_NAMES]
            if unknown:
                raise ValueError(
                    f"Unknown BRIDGE_EXPORT_TARGETS entries {unknown}; use {TARGET_NAMES}"
                )
            return list(dict.fromkeys(names))
        inferred = []
        if self.dt_endpoint or self.dt_api_token:
            inferred.append("dynatrace")
        if self.arize_space_id or self.arize_api_key:
            inferred.append("arize")
        if self.otlp_endpoint:
            inferred.append("otlp")
        if not inferred:
            raise ValueError(
                "No export target configured. Set BRIDGE_DT_ENDPOINT + BRIDGE_DT_API_TOKEN "
                "and/or BRIDGE_ARIZE_SPACE_ID + BRIDGE_ARIZE_API_KEY and/or BRIDGE_OTLP_ENDPOINT."
            )
        return inferred

    @property
    def effective_semconv(self) -> str:
        """Which attribute conventions to write.

        Arize-only keeps OpenInference so existing users see no change; any
        other target gets ``gen_ai.*``, plus OpenInference when Arize is also a
        target.  An explicit ``BRIDGE_SEMCONV`` always wins.
        """
        if self.semconv:
            return self.semconv
        targets = set(self.targets)
        if targets == {"arize"}:
            return "openinference"
        return "both" if "arize" in targets else "genai"

    @property
    def effective_max_span_age_minutes(self) -> int:
        """Spans older than this are not exported (0 = no limit)."""
        if self.max_span_age_minutes is not None:
            return self.max_span_age_minutes
        return _DEFAULT_DT_MAX_SPAN_AGE_MINUTES if "dynatrace" in self.targets else 0


# Backwards-compatible name used by older scripts.
ArizeSettings = ExportSettings


class BridgeSettings(ExportSettings):
    """Full settings for the continuous bridge service (adds Azure + polling config)."""

    # Azure Application Insights
    appinsights_resource_id: str

    # Polling
    poll_interval_minutes: int = 5
    initial_lookback_hours: int = 24
    # What the query window is measured against.  "ingestion" (default) uses
    # App Insights' own ingestion_time(), so a late-arriving event is picked up
    # by the cycle after it lands and needs almost no lag.  "event" uses the
    # event timestamp and needs a long lag (p95/max ingestion delay ~200 s).
    window_by: Literal["ingestion", "event"] = "ingestion"
    # Safety margin before "now".  None = 30 s for "ingestion", 300 s for "event".
    ingestion_lag_seconds: int | None = None
    # In "ingestion" mode: how far an event's timestamp may trail its ingestion
    # time.  Bounds the table scan; older stragglers are not exported.
    event_time_margin_minutes: int = 60

    @property
    def effective_ingestion_lag_seconds(self) -> int:
        """Seconds before now at which the query window ends."""
        if self.ingestion_lag_seconds is not None:
            return self.ingestion_lag_seconds
        return 30 if self.window_by == "ingestion" else 300

    # Filtering
    exclude_design_mode: bool = True

    # State
    cursor_path: str = ".bridge_cursor.json"

    # Logging
    log_format: str = "text"  # "text" or "json"

    # Resilience
    max_consecutive_failures: int = 5
    backoff_base_seconds: float = 60.0
    backoff_max_seconds: float = 900.0  # 15 minutes

    # Event buffer
    buffer_grace_seconds: int = 0  # 0 = disabled (immediate export)

    # Health check
    health_check_enabled: bool = True
    health_check_port: int = 8080
