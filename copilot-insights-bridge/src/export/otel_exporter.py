"""Export targets and TracerProvider setup (Dynatrace, Arize AX, generic OTLP)."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from urllib.parse import urlparse

from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SpanExporter

from src.config import ExportSettings

logger = logging.getLogger(__name__)

_ARIZE_GRPC_ENDPOINT = "otlp.arize.com:443"
_ARIZE_HTTP_ENDPOINT = "https://otlp.arize.com/v1/traces"
_DT_TRACES_PATH = "/api/v2/otlp/v1/traces"


class ConfigError(ValueError):
    """Invalid export configuration."""


@dataclass(frozen=True)
class ExportTarget:
    """One OTLP destination.  ``headers`` carry secrets and are never printed."""

    name: str
    endpoint: str
    protocol: str  # "http" or "grpc"
    headers: dict[str, str] = field(default_factory=dict, repr=False)


def dynatrace_traces_url(endpoint: str) -> str:
    """Normalise a Dynatrace environment URL to the OTLP traces ingest URL.

    Accepts ``https://<env>.live.dynatrace.com`` or a URL already ending in
    ``/api/v2/otlp`` or ``/api/v2/otlp/v1/traces``.  The ingest API is served
    on the ``.live.`` host; the ``.apps.`` UI host returns 404.
    """
    url = endpoint.strip().rstrip("/")
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ConfigError(f"BRIDGE_DT_ENDPOINT is not a valid URL: {endpoint!r}")
    if ".apps." in parsed.netloc:
        raise ConfigError(
            "BRIDGE_DT_ENDPOINT points at the .apps. UI host; OTLP ingest is on the "
            ".live. host (https://<env>.live.dynatrace.com)."
        )
    if url.endswith("/v1/traces"):
        return url
    if url.endswith("/api/v2/otlp"):
        return url + "/v1/traces"
    if parsed.path not in ("", "/"):
        raise ConfigError(
            "BRIDGE_DT_ENDPOINT should be the environment URL without a path, "
            f"got {endpoint!r}"
        )
    return url + _DT_TRACES_PATH


def dynatrace_auth_header(token: str, scheme: str = "auto") -> str:
    """Return the ``Authorization`` value for a Dynatrace ingest token.

    Platform tokens (``dt0s16.``) use ``Bearer``; classic access tokens
    (``dt0c01.``) use ``Api-Token``.
    """
    token = token.strip()
    if scheme == "auto":
        if token.startswith("dt0s"):
            scheme = "bearer"
        elif token.startswith("dt0c"):
            scheme = "api-token"
        else:
            raise ConfigError(
                "Cannot tell the Dynatrace token type from its prefix; set "
                "BRIDGE_DT_AUTH_SCHEME to 'bearer' (dt0s16.*) or 'api-token' (dt0c01.*)."
            )
    return f"Bearer {token}" if scheme == "bearer" else f"Api-Token {token}"


def _parse_header_pairs(raw: str) -> dict[str, str]:
    headers: dict[str, str] = {}
    for pair in raw.split(","):
        if not pair.strip():
            continue
        key, sep, value = pair.partition("=")
        if not sep or not key.strip():
            raise ConfigError("BRIDGE_OTLP_HEADERS must look like 'key1=value1,key2=value2'")
        headers[key.strip()] = value.strip()
    return headers


def build_targets(settings: ExportSettings) -> list[ExportTarget]:
    """Turn settings into concrete export targets."""
    targets: list[ExportTarget] = []
    for name in settings.targets:
        if name == "dynatrace":
            assert settings.dt_endpoint and settings.dt_api_token
            auth = dynatrace_auth_header(
                settings.dt_api_token.get_secret_value(), settings.dt_auth_scheme
            )
            targets.append(
                ExportTarget(
                    name="dynatrace",
                    endpoint=dynatrace_traces_url(settings.dt_endpoint),
                    protocol="http",
                    headers={"Authorization": auth},
                )
            )
        elif name == "arize":
            assert settings.arize_space_id and settings.arize_api_key
            key = settings.arize_api_key.get_secret_value()
            if settings.arize_protocol == "grpc":
                # Live-validated path, and the one Arize's own dual-export cookbook uses.
                targets.append(
                    ExportTarget(
                        name="arize",
                        endpoint=_ARIZE_GRPC_ENDPOINT,
                        protocol="grpc",
                        headers={"space_id": settings.arize_space_id, "api_key": key},
                    )
                )
            else:
                # Arize's docs disagree on header names for HTTP and a wrong one
                # fails silently, so send both spellings.  Verify spans arrive.
                targets.append(
                    ExportTarget(
                        name="arize",
                        endpoint=_ARIZE_HTTP_ENDPOINT,
                        protocol="http",
                        headers={
                            "space_id": settings.arize_space_id,
                            "api_key": key,
                            "arize-space-id": settings.arize_space_id,
                            "authorization": key,
                        },
                    )
                )
        elif name == "otlp":
            assert settings.otlp_endpoint
            base = settings.otlp_endpoint.strip().rstrip("/")
            endpoint = base if base.endswith("/v1/traces") else base + "/v1/traces"
            headers = (
                _parse_header_pairs(settings.otlp_headers.get_secret_value())
                if settings.otlp_headers
                else {}
            )
            targets.append(
                ExportTarget(name="otlp", endpoint=endpoint, protocol="http", headers=headers)
            )
    return targets


def _make_exporter(target: ExportTarget) -> SpanExporter:
    if target.protocol == "grpc":
        from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter

        return OTLPSpanExporter(endpoint=target.endpoint, headers=target.headers, insecure=False)

    from opentelemetry.exporter.otlp.proto.http import Compression
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter as Http

    # Dynatrace accepts protobuf only; Arize's HTTP endpoint rejects gzip.  No
    # compression everywhere, set explicitly so OTEL_EXPORTER_OTLP_COMPRESSION
    # cannot switch it on.
    return Http(
        endpoint=target.endpoint,
        headers=target.headers,
        compression=Compression.NoCompression,
    )


def create_tracer_provider(
    targets: list[ExportTarget],
    *,
    service_name: str = "copilot-studio",
    arize_project_name: str | None = None,
    max_queue_size: int = 8192,
) -> TracerProvider:
    """One TracerProvider, one BatchSpanProcessor per target.

    ``arize_project_name`` adds the Arize project resource attributes; pass it
    only when Arize is a target.

    ``max_queue_size`` overrides the SDK's default of 2048.  A full queue is
    not back-pressure: the processor discards the overflow and logs a warning,
    so a cycle bigger than the queue loses spans without failing.  The caller
    must still flush periodically (see ``BridgePipeline._export_trees``); the
    queue only provides headroom between flushes.
    """
    if not targets:
        raise ConfigError("At least one export target is required")
    attrs: dict[str, str] = {"service.name": service_name}
    if arize_project_name:
        attrs["model_id"] = arize_project_name
        attrs["model_version"] = "1.0"
        attrs["openinference.project.name"] = arize_project_name
    provider = TracerProvider(resource=Resource.create(attrs))
    for target in targets:
        provider.add_span_processor(
            BatchSpanProcessor(_make_exporter(target), max_queue_size=max_queue_size)
        )
        logger.info(
            "Exporting spans to %s (%s) at %s", target.name, target.protocol, target.endpoint
        )
    return provider


def shutdown_tracer_provider(provider: TracerProvider) -> None:
    """Flush pending spans and shut down the provider."""
    provider.force_flush()
    provider.shutdown()
