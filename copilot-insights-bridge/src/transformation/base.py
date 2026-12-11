"""Mapper interface and composition for multiple attribute conventions."""

from __future__ import annotations

from typing import Any, Protocol

from src.reconstruction.span_models import SpanNode


class BaseMapper(Protocol):
    """Turns a ``SpanNode`` into span attributes and a span name."""

    def map_attributes(self, node: SpanNode) -> dict[str, Any]: ...

    def span_name(self, node: SpanNode) -> str: ...


class CompositeMapper:
    """Merge several mappers onto one span (``BRIDGE_SEMCONV=both``).

    Attributes are merged in order, later mappers winning on a key clash (the
    two conventions use disjoint namespaces, so clashes are not expected).
    The span name comes from the first mapper, which should be the primary
    convention for the span-name field.
    """

    def __init__(self, *mappers: BaseMapper) -> None:
        if not mappers:
            raise ValueError("CompositeMapper needs at least one mapper")
        self._mappers = mappers

    def map_attributes(self, node: SpanNode) -> dict[str, Any]:
        attrs: dict[str, Any] = {}
        for mapper in self._mappers:
            attrs.update(mapper.map_attributes(node))
        return attrs

    def span_name(self, node: SpanNode) -> str:
        return self._mappers[0].span_name(node)
