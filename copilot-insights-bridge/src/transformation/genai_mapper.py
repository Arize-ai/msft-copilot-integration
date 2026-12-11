"""Map reconstructed SpanNode trees to OpenTelemetry ``gen_ai.*`` attributes.

Follows the GenAI semantic conventions (status: Development).  Attribute names
are pinned in this module only, so a convention change is a one-file edit.

Honest gaps: Copilot Studio telemetry has no model name and no token counts, so
``gen_ai.request.model`` and ``gen_ai.usage.*`` are never set unless an operator
supplies ``model_name``.  Nothing is fabricated.
"""

from __future__ import annotations

import json
from typing import Any

from src.reconstruction.span_models import SpanKind, SpanNode

# -- gen_ai.* attribute names (pinned here) ---------------------------------
OPERATION_NAME = "gen_ai.operation.name"
PROVIDER_NAME = "gen_ai.provider.name"
CONVERSATION_ID = "gen_ai.conversation.id"
AGENT_NAME = "gen_ai.agent.name"
AGENT_ID = "gen_ai.agent.id"
AGENT_VERSION = "gen_ai.agent.version"
AGENT_INVOCATION_ROOT = "gen_ai.agent.invocation.root"
TOOL_NAME = "gen_ai.tool.name"
TOOL_CALL_ID = "gen_ai.tool.call.id"
TOOL_CALL_ARGUMENTS = "gen_ai.tool.call.arguments"
INPUT_MESSAGES = "gen_ai.input.messages"
OUTPUT_MESSAGES = "gen_ai.output.messages"
REQUEST_MODEL = "gen_ai.request.model"
ERROR_TYPE = "error.type"

# Operation names
OP_INVOKE_AGENT = "invoke_agent"
OP_INVOKE_WORKFLOW = "invoke_workflow"
OP_EXECUTE_TOOL = "execute_tool"
OP_CHAT = "chat"

# No well-known value exists for Copilot Studio.  Deliberately not
# ``azure.ai.openai``, which would pull in that provider's requirements.
DEFAULT_PROVIDER = "microsoft.copilot_studio"


# TopicAction kinds that call something outside the topic (connector, flow,
# HTTP, AI Builder model, external agent...).  Everything else under TopicAction
# is dialog flow control (Question, SendActivity, ConditionGroup, BeginDialog...).
_TOOL_KIND_PREFIXES = ("Invoke", "HttpRequest")


def is_tool_call(node: SpanNode) -> bool:
    """True if a TOOL node is a real tool call rather than dialog flow control.

    ``Action`` events are tool calls.  ``TopicAction`` nodes are only tool calls
    for the invoke-style kinds above.  Nodes with no recorded provenance (built
    by hand, e.g. in tests) are treated as tool calls.
    """
    if node.span_kind != SpanKind.TOOL:
        return False
    if node.action_event is None or node.action_event == "Action":
        return True
    return (node.action_kind or "").startswith(_TOOL_KIND_PREFIXES)


def _is_sub_agent(node: SpanNode) -> bool:
    return node.span_kind == SpanKind.LLM and (
        node.agent_type is not None or node.name == "AgentCall"
    )


def _messages(role: str, texts: list[str]) -> str:
    """Spec message shape: ``[{role, parts: [{type, content}]}]`` as JSON."""
    return json.dumps(
        [{"role": role, "parts": [{"type": "text", "content": t}]} for t in texts],
        ensure_ascii=False,
    )


class GenAIMapper:
    """Convert a ``SpanNode`` into ``gen_ai.*`` attributes and a span name."""

    def __init__(
        self,
        *,
        capture_content: bool = True,
        provider_name: str = DEFAULT_PROVIDER,
        default_agent_name: str | None = None,
        model_name: str | None = None,
    ) -> None:
        self._capture_content = capture_content
        self._provider = provider_name
        self._default_agent_name = default_agent_name
        self._model_name = model_name

    # ------------------------------------------------------------------
    def operation(self, node: SpanNode) -> str | None:
        """The ``gen_ai.operation.name`` for *node*, or ``None`` for plain spans."""
        if node.span_kind == SpanKind.AGENT:
            return OP_INVOKE_AGENT
        if node.span_kind == SpanKind.TOOL:
            # Dialog flow control stays a plain span (no operation name).
            return OP_EXECUTE_TOOL if is_tool_call(node) else None
        if node.span_kind == SpanKind.LLM:
            return OP_INVOKE_AGENT if _is_sub_agent(node) else OP_CHAT
        if node.span_kind == SpanKind.CHAIN and node.topic_name is not None:
            # Topics are author-defined control flow: the spec's invoke_workflow.
            return OP_INVOKE_WORKFLOW
        return None  # BotMessageReceived / BotMessageSend envelopes

    def _agent_name(self, node: SpanNode) -> str | None:
        return node.agent_name or self._default_agent_name

    def span_name(self, node: SpanNode) -> str:
        op = self.operation(node)
        if op == OP_INVOKE_AGENT:
            name = self._agent_name(node) if node.span_kind == SpanKind.AGENT else None
            return f"{op} {name}" if name else op
        if op == OP_EXECUTE_TOOL:
            return f"{op} {node.tool_name}" if node.tool_name else op
        if op == OP_INVOKE_WORKFLOW:
            return f"{op} {node.topic_name}"
        if op == OP_CHAT:
            return f"{op} {self._model_name}" if self._model_name else op
        return node.name

    # ------------------------------------------------------------------
    def map_attributes(self, node: SpanNode) -> dict[str, Any]:
        attrs: dict[str, Any] = {}
        op = self.operation(node)

        if op is not None:
            attrs[OPERATION_NAME] = op
            attrs[PROVIDER_NAME] = self._provider
        if node.conversation_id:
            attrs[CONVERSATION_ID] = node.conversation_id

        # -- Agent identity (never set on sub-agent invocations) --
        if not _is_sub_agent(node):
            name = self._agent_name(node)
            if name:
                attrs[AGENT_NAME] = name
            if node.agent_id:
                attrs[AGENT_ID] = node.agent_id
            if node.agent_version:
                attrs[AGENT_VERSION] = node.agent_version
        if node.span_kind == SpanKind.AGENT:
            attrs[AGENT_INVOCATION_ROOT] = True

        if self._model_name and op == OP_CHAT:
            attrs[REQUEST_MODEL] = self._model_name

        # -- Tool --
        if op == OP_EXECUTE_TOOL:
            if node.tool_name:
                attrs[TOOL_NAME] = node.tool_name
            if node.action_id:
                attrs[TOOL_CALL_ID] = node.action_id

        # -- Content (opt-in in the spec; ON by default here, filtered downstream) --
        # Plain spans (message envelopes, flow-control steps) carry no content:
        # the turn's input and output live on the invoke_agent root.
        if self._capture_content and op is not None:
            self._add_content(attrs, node, op)

        # -- Errors --
        if node.errors:
            attrs[ERROR_TYPE] = node.errors[0]

        # -- Copilot-specific, never under gen_ai.* --
        attrs.update(self._copilot_attrs(node))
        return attrs

    # ------------------------------------------------------------------
    def _add_content(self, attrs: dict[str, Any], node: SpanNode, op: str | None) -> None:
        inputs = list(node.input_messages)
        outputs = list(node.output_messages)
        if op in (OP_CHAT, OP_INVOKE_AGENT) and node.span_kind == SpanKind.LLM:
            if node.llm_input is not None:
                inputs = [node.llm_input]
            if node.llm_output is not None:
                outputs = [node.llm_output]

        if op == OP_EXECUTE_TOOL:
            args = inputs or ([node.llm_input] if node.llm_input is not None else [])
            if args:
                attrs[TOOL_CALL_ARGUMENTS] = "\n".join(args)
            return
        if inputs:
            attrs[INPUT_MESSAGES] = _messages("user", inputs)
        if outputs:
            attrs[OUTPUT_MESSAGES] = _messages("assistant", outputs)

    @staticmethod
    def _copilot_attrs(node: SpanNode) -> dict[str, Any]:
        out: dict[str, Any] = {}
        optional = {
            "copilot.channel_id": node.channel_id,
            "copilot.session_id": node.session_id,
            "copilot.locale": node.locale,
            "copilot.topic_name": node.topic_name,
            "copilot.topic_id": node.topic_id,
            "copilot.action_id": node.action_id,
            "copilot.action_kind": node.action_kind,
            "copilot.agent_type": node.agent_type,
            "copilot.agent.recipient_name": node.agent_recipient_name,
            "copilot.summary": node.summary,
        }
        for key, value in optional.items():
            if value:
                out[key] = value
        out["copilot.design_mode"] = node.design_mode
        if node.is_system_topic:
            out["copilot.is_system_topic"] = True
        if node.knowledge_search_detected:
            out["copilot.knowledge_search_detected"] = True
        return out
