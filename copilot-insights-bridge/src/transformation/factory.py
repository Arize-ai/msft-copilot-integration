"""Pick the attribute mapper(s) for the configured conventions."""

from __future__ import annotations

from src.config import ExportSettings
from src.transformation.base import BaseMapper, CompositeMapper
from src.transformation.genai_mapper import GenAIMapper
from src.transformation.mapper import OpenInferenceMapper


def build_mapper(settings: ExportSettings) -> BaseMapper:
    semconv = settings.effective_semconv
    if semconv == "openinference":
        return OpenInferenceMapper()
    genai = GenAIMapper(
        capture_content=settings.capture_content,
        default_agent_name=settings.agent_name,
        model_name=settings.model_name,
    )
    if semconv == "genai":
        return genai
    # "both": gen_ai names first so span names follow the OTel convention.
    return CompositeMapper(genai, OpenInferenceMapper())
