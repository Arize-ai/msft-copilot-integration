"""Bridge configuration via environment variables."""

from typing import Literal

from pydantic import model_validator
from pydantic_settings import BaseSettings


class ArizeSettings(BaseSettings):
    """Arize-only settings used by both the bridge service and import script.

    All settings are loaded from environment variables with the ``BRIDGE_`` prefix.
    """

    model_config = {"env_prefix": "BRIDGE_"}

    # Arize AX OTLP destination
    arize_space_id: str
    arize_api_key: str
    arize_project_name: str = "copilot-studio"


class BridgeSettings(ArizeSettings):
    """Full settings for the continuous bridge service (adds Azure + polling config).

    Inherits Arize credentials from :class:`ArizeSettings`.
    """

    # Azure Application Insights
    appinsights_resource_id: str

    # Polling
    poll_interval_minutes: int = 5
    initial_lookback_hours: int = 24

    # What the query window is measured against.  "ingestion" (default) uses
    # App Insights' own ingestion_time(), so a late-arriving event is picked up
    # by the cycle after it lands and needs almost no lag.  "event" uses the
    # event timestamp and needs a long lag (ingestion delay p95/max ~200 s).
    window_by: Literal["ingestion", "event"] = "ingestion"
    # Safety margin before "now".  None = 30 s for "ingestion", 300 s for "event".
    ingestion_lag_seconds: int | None = None
    # In "ingestion" mode: how far an event's timestamp may trail its ingestion
    # time.  Bounds the table scan; older stragglers are not exported.
    event_time_margin_minutes: int = 60

    # Export queue.  The OTel BatchSpanProcessor discards spans silently when its
    # queue is full, so the pipeline flushes every ``flush_every_spans`` spans.
    span_queue_size: int = 8192
    flush_every_spans: int = 2000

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

    @model_validator(mode="after")
    def _check_flush_fits_queue(self) -> "BridgeSettings":
        if self.span_queue_size < 1 or self.flush_every_spans < 1:
            raise ValueError("span_queue_size and flush_every_spans must be positive")
        if self.flush_every_spans >= self.span_queue_size:
            raise ValueError("flush_every_spans must be smaller than span_queue_size")
        return self

    @property
    def effective_ingestion_lag_seconds(self) -> int:
        """Seconds before now at which the query window ends."""
        if self.ingestion_lag_seconds is not None:
            return self.ingestion_lag_seconds
        return 30 if self.window_by == "ingestion" else 300
