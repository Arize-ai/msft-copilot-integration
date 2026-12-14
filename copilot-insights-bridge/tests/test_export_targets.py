"""Tests for export settings, targets, the HTTP exporter and the pipeline wiring."""

import threading
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer
from unittest.mock import MagicMock, patch

import pytest
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest

from src.config import BridgeSettings, ExportSettings
from src.export.otel_exporter import (
    ConfigError,
    build_targets,
    create_tracer_provider,
    dynatrace_auth_header,
    dynatrace_traces_url,
)
from src.export.span_builder import SpanBuilder
from src.extraction.loader import load_events_from_file
from src.reconstruction.tree_builder import TraceTreeBuilder
from src.transformation.factory import build_mapper

PLATFORM_TOKEN = "dt0s16.AAAA.BBBB"
CLASSIC_TOKEN = "dt0c01.AAAA.BBBB"


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    import os

    for k in list(os.environ):
        if k.startswith("BRIDGE_"):
            monkeypatch.delenv(k, raising=False)


def _dt(**kw) -> ExportSettings:
    return ExportSettings(
        dt_endpoint="https://abc12345.live.dynatrace.com", dt_api_token=PLATFORM_TOKEN, **kw
    )


# -- settings -------------------------------------------------------------


class TestSettings:
    def test_no_target_is_an_error(self) -> None:
        with pytest.raises(ValueError, match="No export target"):
            ExportSettings()

    def test_arize_only_keeps_openinference_and_old_defaults(self) -> None:
        s = ExportSettings(arize_space_id="sp", arize_api_key="k")
        assert s.targets == ["arize"]
        assert s.effective_semconv == "openinference"
        assert s.effective_max_span_age_minutes == 0
        assert s.capture_content is True

    def test_dynatrace_only_defaults(self) -> None:
        s = _dt()
        assert s.targets == ["dynatrace"]
        assert s.effective_semconv == "genai"
        assert s.effective_max_span_age_minutes == 25

    def test_both_targets_write_both_conventions(self) -> None:
        s = _dt(arize_space_id="sp", arize_api_key="k")
        assert s.targets == ["dynatrace", "arize"]
        assert s.effective_semconv == "both"

    def test_explicit_semconv_wins(self) -> None:
        assert _dt(semconv="both").effective_semconv == "both"

    def test_missing_credentials_are_named(self) -> None:
        with pytest.raises(ValueError, match="BRIDGE_DT_API_TOKEN"):
            ExportSettings(dt_endpoint="https://x.live.dynatrace.com")
        with pytest.raises(ValueError, match="BRIDGE_ARIZE_API_KEY"):
            ExportSettings(export_targets="arize", arize_space_id="sp")

    def test_unknown_target(self) -> None:
        with pytest.raises(ValueError, match="Unknown"):
            ExportSettings(export_targets="splunk")

    def test_secrets_not_in_repr(self) -> None:
        text = repr(_dt()) + repr(build_targets(_dt()))
        assert PLATFORM_TOKEN not in text

    def test_bridge_settings_defaults(self) -> None:
        s = BridgeSettings(appinsights_resource_id="r", **_dt().model_dump(exclude_none=True))
        assert s.window_by == "ingestion"
        assert s.effective_ingestion_lag_seconds == 30
        assert s.exclude_design_mode is True

    def test_env_loading(self, monkeypatch) -> None:
        monkeypatch.setenv("BRIDGE_DT_ENDPOINT", "https://x.live.dynatrace.com")
        monkeypatch.setenv("BRIDGE_DT_API_TOKEN", CLASSIC_TOKEN)
        monkeypatch.setenv("BRIDGE_CAPTURE_CONTENT", "false")
        s = ExportSettings()
        assert s.capture_content is False
        assert build_targets(s)[0].headers["Authorization"] == f"Api-Token {CLASSIC_TOKEN}"


# -- Dynatrace URL and auth -------------------------------------------------


class TestDynatrace:
    @pytest.mark.parametrize(
        "given",
        [
            "https://abc.live.dynatrace.com",
            "https://abc.live.dynatrace.com/",
            "https://abc.live.dynatrace.com/api/v2/otlp",
            "https://abc.live.dynatrace.com/api/v2/otlp/v1/traces",
        ],
    )
    def test_url_forms(self, given: str) -> None:
        assert dynatrace_traces_url(given) == "https://abc.live.dynatrace.com/api/v2/otlp/v1/traces"

    def test_apps_host_rejected(self) -> None:
        with pytest.raises(ConfigError, match=r"\.apps\."):
            dynatrace_traces_url("https://abc.apps.dynatrace.com")

    def test_stray_path_rejected(self) -> None:
        with pytest.raises(ConfigError):
            dynatrace_traces_url("https://abc.live.dynatrace.com/e/xyz")

    def test_auth_scheme_from_token_prefix(self) -> None:
        assert dynatrace_auth_header(PLATFORM_TOKEN) == f"Bearer {PLATFORM_TOKEN}"
        assert dynatrace_auth_header(CLASSIC_TOKEN) == f"Api-Token {CLASSIC_TOKEN}"

    def test_unknown_prefix_needs_explicit_scheme(self) -> None:
        with pytest.raises(ConfigError, match="BRIDGE_DT_AUTH_SCHEME"):
            dynatrace_auth_header("abc")
        assert dynatrace_auth_header("abc", "bearer") == "Bearer abc"


# -- other targets -----------------------------------------------------------


class TestTargets:
    def test_arize_grpc_is_default(self) -> None:
        t = build_targets(ExportSettings(arize_space_id="sp", arize_api_key="k"))[0]
        assert (t.protocol, t.endpoint) == ("grpc", "otlp.arize.com:443")
        assert t.headers == {"space_id": "sp", "api_key": "k"}

    def test_arize_http_sends_both_header_spellings(self) -> None:
        s = ExportSettings(arize_space_id="sp", arize_api_key="k", arize_protocol="http")
        t = build_targets(s)[0]
        assert t.endpoint == "https://otlp.arize.com/v1/traces"
        assert {"space_id", "api_key", "arize-space-id", "authorization"} <= set(t.headers)

    def test_generic_otlp(self) -> None:
        s = ExportSettings(otlp_endpoint="http://collector:4318/", otlp_headers="a=1, b=2")
        t = build_targets(s)[0]
        assert t.endpoint == "http://collector:4318/v1/traces"
        assert t.headers == {"a": "1", "b": "2"}

    def test_bad_otlp_headers(self) -> None:
        with pytest.raises(ConfigError):
            build_targets(ExportSettings(otlp_endpoint="http://c", otlp_headers="nope"))

    def test_provider_needs_a_target(self) -> None:
        with pytest.raises(ConfigError):
            create_tracer_provider([])

    def test_resource_attributes(self) -> None:
        p = create_tracer_provider(
            build_targets(ExportSettings(otlp_endpoint="http://127.0.0.1:1")),
            service_name="svc",
        )
        attrs = p.resource.attributes
        assert attrs["service.name"] == "svc"
        assert "model_id" not in attrs  # Arize-only attributes stay off other targets
        p.shutdown()


# -- mapper selection ----------------------------------------------------------


class TestFactory:
    def test_selection(self) -> None:
        from src.transformation.base import CompositeMapper
        from src.transformation.genai_mapper import GenAIMapper
        from src.transformation.mapper import OpenInferenceMapper

        assert isinstance(build_mapper(ExportSettings(arize_space_id="s", arize_api_key="k")),
                          OpenInferenceMapper)
        assert isinstance(build_mapper(_dt()), GenAIMapper)
        assert isinstance(build_mapper(_dt(semconv="both")), CompositeMapper)

    def test_capture_content_flows_through(self) -> None:
        events = load_events_from_file("tests/fixtures/single_conversation.json")
        root = TraceTreeBuilder().build_trees(events)[0]
        off = build_mapper(_dt(capture_content=False)).map_attributes(root)
        on = build_mapper(_dt()).map_attributes(root)
        assert "gen_ai.input.messages" in on
        assert "gen_ai.input.messages" not in off


# -- wire test: real HTTP exporter against a local receiver -----------------------


class _Receiver:
    def __init__(self) -> None:
        self.requests: list[tuple[str, dict, bytes]] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
                outer.requests.append(
                    (self.path, {k.lower(): v for k, v in self.headers.items()}, body)
                )
                self.send_response(200)
                self.send_header("Content-Type", "application/x-protobuf")
                self.end_headers()

            def log_message(self, *a) -> None:
                pass

        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self) -> None:
        self.server.shutdown()


def _export_fixture(settings: ExportSettings) -> list:
    provider = create_tracer_provider(build_targets(settings), service_name="wire-test")
    builder = SpanBuilder(provider.get_tracer("t"))
    mapper = build_mapper(settings)
    events = load_events_from_file("tests/fixtures/single_conversation.json")
    for root in TraceTreeBuilder().build_trees(events):
        builder.export_trace_tree(root, attributes_map=mapper.map_attributes,
                                  name_map=mapper.span_name)
    provider.force_flush()
    provider.shutdown()


def _spans(req_body: bytes):
    msg = ExportTraceServiceRequest()
    msg.ParseFromString(req_body)
    return [s for rs in msg.resource_spans for ss in rs.scope_spans for s in ss.spans]


class TestWire:
    def test_dynatrace_target_sends_protobuf_with_bearer(self) -> None:
        rx = _Receiver()
        try:
            _export_fixture(
                ExportSettings(dt_endpoint=rx.url, dt_api_token=PLATFORM_TOKEN)
            )
        finally:
            rx.close()
        assert rx.requests, "no request reached the receiver"
        path, headers, body = rx.requests[0]
        assert path == "/api/v2/otlp/v1/traces"
        assert headers["authorization"] == f"Bearer {PLATFORM_TOKEN}"
        assert headers["content-type"] == "application/x-protobuf"
        assert "content-encoding" not in headers
        names = {s.name for r in rx.requests for s in _spans(r[2])}
        assert any(n.startswith("invoke_agent") for n in names)
        assert any(n.startswith("invoke_workflow") for n in names)
        attrs = {a.key for r in rx.requests for s in _spans(r[2]) for a in s.attributes}
        assert "gen_ai.operation.name" in attrs
        assert not [a for a in attrs if a.startswith(("llm.", "openinference."))]

    def test_both_targets_get_the_same_spans(self) -> None:
        dt, ot = _Receiver(), _Receiver()
        try:
            _export_fixture(
                ExportSettings(
                    dt_endpoint=dt.url, dt_api_token=CLASSIC_TOKEN, otlp_endpoint=ot.url,
                    semconv="both",
                )
            )
        finally:
            dt.close()
            ot.close()
        assert dt.requests[0][1]["authorization"] == f"Api-Token {CLASSIC_TOKEN}"
        a = sorted(s.name for r in dt.requests for s in _spans(r[2]))
        b = sorted(s.name for r in ot.requests for s in _spans(r[2]))
        assert a == b and a
        keys = {x.key for r in ot.requests for s in _spans(r[2]) for x in s.attributes}
        assert {"gen_ai.operation.name", "openinference.span.kind"} <= keys


# -- pipeline: lag, age clamp, --once ---------------------------------------------


def _pipeline(**overrides):
    from src.main import BridgePipeline

    base = dict(
        appinsights_resource_id="r",
        otlp_endpoint="http://127.0.0.1:1",
        cursor_path="/nonexistent/should-not-be-written.json",
    )
    base.update(overrides)
    settings = BridgeSettings(**base)
    with patch("src.main.AppInsightsClient") as client_cls:
        pipeline = BridgePipeline(settings)
    client = client_cls.return_value
    client.query_events.return_value = []
    pipeline._cursor = MagicMock()
    state = MagicMock()
    state.last_processed_timestamp = None
    pipeline._cursor.load.return_value = state
    return pipeline, client, state


def _window(client) -> tuple[datetime, datetime]:
    kwargs = client.query_events.call_args.kwargs
    return kwargs["start_time"], kwargs["end_time"]


class TestPipelineWindow:
    def test_ingestion_lag_is_configurable(self) -> None:
        p, client, _ = _pipeline(ingestion_lag_seconds=600, initial_lookback_hours=1)
        before = datetime.now(timezone.utc)
        p.run_once()
        _, end = _window(client)
        assert before - timedelta(seconds=601) <= end <= before - timedelta(seconds=599) \
            + timedelta(seconds=5)
        p._provider.shutdown()

    def test_event_window_lag_covers_observed_p95(self) -> None:
        p, client, _ = _pipeline(window_by="event", initial_lookback_hours=1)
        p.run_once()
        start, end = _window(client)
        assert (datetime.now(timezone.utc) - end) >= timedelta(seconds=299)
        p._provider.shutdown()

    def test_ingestion_window_needs_only_a_small_lag(self) -> None:
        p, client, _ = _pipeline(initial_lookback_hours=1)
        p.run_once()
        _, end = _window(client)
        lag = datetime.now(timezone.utc) - end
        assert timedelta(seconds=29) <= lag <= timedelta(seconds=40)
        assert client.query_events.call_args.kwargs["window_by"] == "ingestion"
        p._provider.shutdown()

    def test_dynatrace_clamps_a_long_lookback(self) -> None:
        p, client, _ = _pipeline(
            export_targets="dynatrace", dt_endpoint="https://x.live.dynatrace.com",
            dt_api_token=PLATFORM_TOKEN, initial_lookback_hours=24, otlp_endpoint=None,
        )
        p.run_once()
        start, _ = _window(client)
        age = datetime.now(timezone.utc) - start
        assert timedelta(minutes=24) < age < timedelta(minutes=26)
        p._provider.shutdown()

    def test_clamp_applies_to_a_stale_cursor(self) -> None:
        p, client, state = _pipeline(
            export_targets="dynatrace", dt_endpoint="https://x.live.dynatrace.com",
            dt_api_token=PLATFORM_TOKEN, otlp_endpoint=None,
        )
        state.last_processed_timestamp = datetime.now(timezone.utc) - timedelta(hours=6)
        p.run_once()
        start, _ = _window(client)
        assert datetime.now(timezone.utc) - start < timedelta(minutes=26)
        p._provider.shutdown()

    def test_no_clamp_without_dynatrace(self) -> None:
        p, client, _ = _pipeline(initial_lookback_hours=24)
        p.run_once()
        start, _ = _window(client)
        assert datetime.now(timezone.utc) - start > timedelta(hours=23)
        p._provider.shutdown()


class TestOnce:
    def test_single_cycle_exit_codes(self) -> None:
        from src.main import run_single_cycle

        p, client, _ = _pipeline(initial_lookback_hours=1)
        assert run_single_cycle(p) == 0

        p2, client2, _ = _pipeline(initial_lookback_hours=1)
        client2.query_events.side_effect = RuntimeError("boom")
        assert run_single_cycle(p2) == 1

    def test_main_once_sets_up_and_exits(self, monkeypatch) -> None:
        from src import main as main_mod

        monkeypatch.setenv("BRIDGE_APPINSIGHTS_RESOURCE_ID", "r")
        monkeypatch.setenv("BRIDGE_OTLP_ENDPOINT", "http://127.0.0.1:1")
        monkeypatch.setenv("BRIDGE_BUFFER_GRACE_SECONDS", "30")
        seen = {}
        with patch.object(main_mod, "BridgePipeline") as pipeline_cls, \
                patch.object(main_mod, "run_single_cycle", return_value=0) as run:
            with pytest.raises(SystemExit) as exc:
                main_mod.main(["--once"])
        assert exc.value.code == 0
        settings = pipeline_cls.call_args.args[0]
        assert settings.buffer_grace_seconds == 0
        run.assert_called_once()
        assert seen == {}


# -- import script guard -------------------------------------------------------------


class TestImportStaleGuard:
    def test_dynatrace_refuses_stale_traces_without_shift(self, monkeypatch) -> None:
        import importlib.util
        import pathlib

        spec = importlib.util.spec_from_file_location(
            "import_file", pathlib.Path("scripts/import_file.py")
        )
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        monkeypatch.setenv("BRIDGE_DT_ENDPOINT", "https://x.live.dynatrace.com")
        monkeypatch.setenv("BRIDGE_DT_API_TOKEN", PLATFORM_TOKEN)
        events = load_events_from_file("tests/fixtures/single_conversation.json")
        trees = TraceTreeBuilder().build_trees(events)  # dated 2025: far too old
        with pytest.raises(SystemExit) as exc:
            mod.export_trees(trees, shift_to_now=False)
        assert exc.value.code == 2
