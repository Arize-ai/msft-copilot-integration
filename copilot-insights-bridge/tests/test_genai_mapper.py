"""Tests for the gen_ai.* mapper, composite mapper and agent attribution."""

import json
from datetime import datetime, timedelta, timezone

from src.extraction.models import AppInsightsEvent
from src.reconstruction.span_models import SpanKind, SpanNode
from src.reconstruction.tree_builder import TraceTreeBuilder
from src.transformation.base import CompositeMapper
from src.transformation.genai_mapper import GenAIMapper
from src.transformation.mapper import OpenInferenceMapper

T0 = datetime(2026, 12, 10, 18, 0, 0, tzinfo=timezone.utc)
GUID = "aa8553e9-c1f4-f111-84ec-3833c5eecd70"


def _node(**kw) -> SpanNode:
    d = dict(
        name="n", span_kind=SpanKind.AGENT, start_time=T0,
        end_time=T0 + timedelta(seconds=1), conversation_id="conv-1",
        session_id="s", user_id="u", channel_id="msteams",
    )
    d.update(kw)
    return SpanNode(**d)


def _walk(node: SpanNode):
    yield node
    for c in node.children:
        yield from _walk(c)


# -- operation names, span names ------------------------------------------


class TestOperationsAndNames:
    def setup_method(self) -> None:
        self.m = GenAIMapper()

    def test_agent_root(self) -> None:
        n = _node(agent_name="Demo Agent")
        a = self.m.map_attributes(n)
        assert a["gen_ai.operation.name"] == "invoke_agent"
        assert a["gen_ai.agent.invocation.root"] is True
        assert self.m.span_name(n) == "invoke_agent Demo Agent"

    def test_agent_root_without_name_omits_name(self) -> None:
        n = _node()
        a = self.m.map_attributes(n)
        assert "gen_ai.agent.name" not in a
        assert self.m.span_name(n) == "invoke_agent"

    def test_tool(self) -> None:
        n = _node(span_kind=SpanKind.TOOL, tool_name="SendEmail", action_id="act-1")
        a = self.m.map_attributes(n)
        assert a["gen_ai.operation.name"] == "execute_tool"
        assert a["gen_ai.tool.name"] == "SendEmail"
        assert a["gen_ai.tool.call.id"] == "act-1"
        assert self.m.span_name(n) == "execute_tool SendEmail"

    def test_generative_answers_is_chat_without_model(self) -> None:
        n = _node(span_kind=SpanKind.LLM, name="GenerativeAnswers")
        a = self.m.map_attributes(n)
        assert a["gen_ai.operation.name"] == "chat"
        assert "gen_ai.request.model" not in a
        assert not [k for k in a if k.startswith("gen_ai.usage")]
        assert self.m.span_name(n) == "chat"

    def test_model_name_is_opt_in(self) -> None:
        m = GenAIMapper(model_name="gpt-4o")
        n = _node(span_kind=SpanKind.LLM, name="GenerativeAnswers")
        assert m.map_attributes(n)["gen_ai.request.model"] == "gpt-4o"
        assert m.span_name(n) == "chat gpt-4o"

    def test_subagent_is_nested_invoke_agent_without_name(self) -> None:
        n = _node(span_kind=SpanKind.LLM, name="AgentCall", agent_type="SubAgent",
                  agent_name="Parent", agent_id="x")
        a = self.m.map_attributes(n)
        assert a["gen_ai.operation.name"] == "invoke_agent"
        assert "gen_ai.agent.invocation.root" not in a
        assert "gen_ai.agent.name" not in a and "gen_ai.agent.id" not in a
        assert self.m.span_name(n) == "invoke_agent"

    def test_topic_is_workflow(self) -> None:
        n = _node(span_kind=SpanKind.CHAIN, name="Greeting", topic_name="Greeting")
        assert self.m.map_attributes(n)["gen_ai.operation.name"] == "invoke_workflow"
        assert self.m.span_name(n) == "invoke_workflow Greeting"

    def test_message_envelope_is_plain_span(self) -> None:
        n = _node(span_kind=SpanKind.CHAIN, name="BotMessageSend")
        a = self.m.map_attributes(n)
        assert "gen_ai.operation.name" not in a and "gen_ai.provider.name" not in a
        assert self.m.span_name(n) == "BotMessageSend"

    def test_provider_and_conversation(self) -> None:
        a = self.m.map_attributes(_node())
        assert a["gen_ai.provider.name"] == "microsoft.copilot_studio"
        assert a["gen_ai.conversation.id"] == "conv-1"

    def test_long_conversation_id_is_not_hashed(self) -> None:
        cid = "c" * 300
        assert self.m.map_attributes(_node(conversation_id=cid))["gen_ai.conversation.id"] == cid


# -- content ---------------------------------------------------------------


class TestContent:
    def test_messages_shape(self) -> None:
        n = _node(input_messages=["hi"], output_messages=["hello"])
        a = GenAIMapper().map_attributes(n)
        assert json.loads(a["gen_ai.input.messages"]) == [
            {"role": "user", "parts": [{"type": "text", "content": "hi"}]}
        ]
        assert json.loads(a["gen_ai.output.messages"])[0]["role"] == "assistant"

    def test_content_off(self) -> None:
        n = _node(input_messages=["hi"], output_messages=["hello"], llm_input="q")
        a = GenAIMapper(capture_content=False).map_attributes(n)
        assert not [k for k in a if "messages" in k or "arguments" in k]

    def test_tool_arguments(self) -> None:
        n = _node(span_kind=SpanKind.TOOL, tool_name="T", input_messages=["x=1"])
        assert GenAIMapper().map_attributes(n)["gen_ai.tool.call.arguments"] == "x=1"

    def test_chat_content_from_llm_fields(self) -> None:
        n = _node(span_kind=SpanKind.LLM, llm_input="q", llm_output="a")
        a = GenAIMapper().map_attributes(n)
        assert json.loads(a["gen_ai.input.messages"])[0]["parts"][0]["content"] == "q"
        assert json.loads(a["gen_ai.output.messages"])[0]["parts"][0]["content"] == "a"


# -- errors, copilot namespace ---------------------------------------------


class TestErrorsAndNamespaces:
    def test_error_type(self) -> None:
        a = GenAIMapper().map_attributes(_node(errors=["ContentFiltered"]))
        assert a["error.type"] == "ContentFiltered"

    def test_copilot_attrs_stay_out_of_gen_ai(self) -> None:
        n = _node(topic_name="T", locale="en-US", design_mode=True, is_system_topic=True,
                  agent_recipient_name="cr689_Demo")
        a = GenAIMapper().map_attributes(n)
        assert a["copilot.topic_name"] == "T"
        assert a["copilot.design_mode"] is True
        assert a["copilot.agent.recipient_name"] == "cr689_Demo"
        assert not [k for k in a if k.startswith("gen_ai.") and "topic" in k]

    def test_only_spec_gen_ai_keys(self) -> None:
        allowed = {
            "gen_ai.operation.name", "gen_ai.provider.name", "gen_ai.conversation.id",
            "gen_ai.agent.name", "gen_ai.agent.id", "gen_ai.agent.version",
            "gen_ai.agent.invocation.root", "gen_ai.tool.name", "gen_ai.tool.call.id",
            "gen_ai.tool.call.arguments", "gen_ai.input.messages",
            "gen_ai.output.messages", "gen_ai.request.model",
        }
        m = GenAIMapper(model_name="x")
        for kind in SpanKind:
            n = _node(span_kind=kind, tool_name="t", action_id="a", agent_name="n",
                      agent_id="i", agent_version="1", topic_name="tp",
                      input_messages=["i"], output_messages=["o"])
            keys = {k for k in m.map_attributes(n) if k.startswith("gen_ai.")}
            assert keys <= allowed, keys - allowed

    def test_attribute_values_are_otel_primitives(self) -> None:
        a = GenAIMapper().map_attributes(_node(errors=["e"], input_messages=["i"]))
        assert all(isinstance(v, (str, bool, int, float)) for v in a.values())


# -- composite -------------------------------------------------------------


class TestComposite:
    def test_both_conventions_on_one_span(self) -> None:
        mapper = CompositeMapper(GenAIMapper(), OpenInferenceMapper())
        n = _node(input_messages=["hi"], agent_name="A")
        a = mapper.map_attributes(n)
        assert a["gen_ai.operation.name"] == "invoke_agent"
        assert a["openinference.span.kind"] == "AGENT"
        assert a["session.id"] == "conv-1"
        assert mapper.span_name(n) == "invoke_agent A"


# -- agent attribution through reconstruction ------------------------------


def _ev(offset: int, name: str, conv: str, agent_display: str | None, agent_guid: str,
        **dims) -> AppInsightsEvent:
    d = {"conversationId": conv, "channelId": "pva-studio", **dims}
    row = {
        "timestamp": (T0 + timedelta(seconds=offset)).isoformat(),
        "name": name, "operation_Id": conv, "session_Id": "s-" + conv,
        "customDimensions": d,
    }
    if agent_display:
        row["cloud_RoleInstance"] = agent_display
        row["cloud_RoleName"] = "Microsoft Copilot Studio"
        row["application_Version"] = "64137129"
    return AppInsightsEvent.from_query_row(row)


def _conversation(conv: str, display: str | None, schema: str, guid: str, start: int,
                  drop_first: bool = False) -> list[AppInsightsEvent]:
    recipient = {"recipientName": schema, "recipientId": f"Default-env/{guid}"}
    evs = [
        _ev(start, "BotMessageReceived", conv, display, guid, text="hi", type="message",
            fromId="user-1", **recipient),
        _ev(start + 1, "TopicStart", conv, display, guid, TopicName="Greeting", TopicId="t1"),
        _ev(start + 2, "BotMessageSend", conv, display, guid, text="hello", type="message"),
        _ev(start + 3, "TopicEnd", conv, display, guid, TopicName="Greeting", TopicId="t1"),
    ]
    return evs[1:] if drop_first else evs


class TestAgentAttribution:
    def test_two_agents_interleaved(self) -> None:
        events = (
            _conversation("conv-a", "Agent Alpha", "cr1_alpha", "g-alpha", 0)
            + _conversation("conv-b", "Agent Beta", "cr1_beta", "g-beta", 1)
        )
        events.sort(key=lambda e: e.timestamp)
        roots = TraceTreeBuilder().build_trees(events)
        mapper = GenAIMapper()
        by_conv = {r.conversation_id: r for r in roots}
        assert len(roots) == 2
        for conv, (name, gid) in {
            "conv-a": ("Agent Alpha", "g-alpha"), "conv-b": ("Agent Beta", "g-beta")
        }.items():
            for node in _walk(by_conv[conv]):
                a = mapper.map_attributes(node)
                assert a["gen_ai.agent.name"] == name
                assert a["gen_ai.agent.id"] == gid
                assert a["gen_ai.agent.version"] == "64137129"
        assert by_conv["conv-a"].agent_recipient_name == "cr1_alpha"
        assert by_conv["conv-b"].agent_recipient_name == "cr1_beta"

    def test_missing_first_event_still_named_from_role_instance(self) -> None:
        events = _conversation("conv-a", "Agent Alpha", "cr1_alpha", "g-alpha", 0,
                               drop_first=True)
        root = TraceTreeBuilder().build_trees(events)[0]
        assert root.agent_name == "Agent Alpha"
        assert root.agent_id is None  # no BotMessageReceived, so no recipientId
        assert root.agent_recipient_name is None

    def test_fallback_to_recipient_name_without_role_instance(self) -> None:
        events = _conversation("conv-a", None, "cr1_alpha", "g-alpha", 0)
        root = TraceTreeBuilder().build_trees(events)[0]
        assert root.agent_name == "cr1_alpha"
        assert root.agent_id == "g-alpha"
        assert root.agent_version is None

    def test_default_agent_name_used_when_nothing_resolved(self) -> None:
        events = _conversation("conv-a", None, "", "", 0)
        for e in events:
            e.recipient_name = None
            e.recipient_id = None
        root = TraceTreeBuilder().build_trees(events)[0]
        assert root.agent_name is None
        a = GenAIMapper(default_agent_name="Fixed").map_attributes(root)
        assert a["gen_ai.agent.name"] == "Fixed"

    def test_real_dump_fixture_still_builds_and_maps(self, fixture_dir) -> None:
        from src.extraction.loader import load_events_from_file

        events = load_events_from_file(fixture_dir / "live_data_dump.json")
        roots = TraceTreeBuilder().build_trees(events)
        assert roots
        mapper = GenAIMapper()
        for root in roots:
            for node in _walk(root):
                a = mapper.map_attributes(node)
                assert all(isinstance(v, (str, bool, int, float)) for v in a.values())


class TestSubAgentPropagation:
    def test_subagent_node_does_not_inherit_parent_identity(self) -> None:
        events = _conversation("conv-a", "Agent Alpha", "cr1_alpha", "g-alpha", 0)
        events.insert(
            2,
            _ev(2, "AgentStarted", "conv-a", "Agent Alpha", "g-alpha",
                TopicName="Greeting", TopicId="t1", AgentType="SubAgent",
                AgentInputs=json.dumps({"Task": "do it"})),
        )
        root = TraceTreeBuilder().build_trees(events)[0]
        subs = [n for n in _walk(root) if n.agent_type == "SubAgent"]
        assert subs, "expected a sub-agent node"
        mapper = GenAIMapper()
        for n in subs:
            assert n.agent_name is None
            assert "gen_ai.agent.name" not in mapper.map_attributes(n)


class TestQueryProjectsAgentColumns:
    def test_kql_projects_role_columns(self) -> None:
        from src.extraction.queries import build_custom_events_query

        q = build_custom_events_query(T0, T0 + timedelta(minutes=5))
        for col in ("cloud_RoleName", "cloud_RoleInstance", "application_Version"):
            assert col in q


class TestToolVersusFlowControl:
    def setup_method(self) -> None:
        self.m = GenAIMapper()

    @staticmethod
    def _tool(event: str, kind: str | None) -> SpanNode:
        return _node(span_kind=SpanKind.TOOL, name=kind or "x", tool_name=kind,
                     action_event=event, action_kind=kind, input_messages=["text"])

    def test_topic_flow_control_is_not_a_tool(self) -> None:
        for kind in ("Question", "SendActivity", "ConditionGroup", "CSATQuestion",
                     "BeginDialog", "CancelAllDialogs", "EndConversation"):
            n = self._tool("TopicAction", kind)
            a = self.m.map_attributes(n)
            assert "gen_ai.operation.name" not in a, kind
            assert "gen_ai.tool.name" not in a, kind
            assert not [k for k in a if "messages" in k or "arguments" in k], kind
            assert a["copilot.action_kind"] == kind
            assert self.m.span_name(n) == kind

    def test_action_event_is_a_tool(self) -> None:
        n = self._tool("Action", "BookMeetingRoom")
        assert self.m.map_attributes(n)["gen_ai.operation.name"] == "execute_tool"
        assert self.m.span_name(n) == "execute_tool BookMeetingRoom"

    def test_invoke_style_topic_actions_are_tools(self) -> None:
        for kind in ("InvokeFlowAction", "InvokeConnectorAction", "HttpRequestAction",
                     "InvokeAIBuilderModelAction"):
            a = self.m.map_attributes(self._tool("TopicAction", kind))
            assert a["gen_ai.operation.name"] == "execute_tool", kind
            assert a["gen_ai.tool.name"] == kind

    def test_plain_spans_keep_agent_attribution(self) -> None:
        n = self._tool("TopicAction", "Question")
        n.agent_name = "A"
        assert self.m.map_attributes(n)["gen_ai.agent.name"] == "A"

    def test_openinference_still_marks_all_as_tool(self) -> None:
        # No behaviour change for existing Arize users.
        n = self._tool("TopicAction", "Question")
        assert OpenInferenceMapper().map_attributes(n)["openinference.span.kind"] == "TOOL"

    def test_reconstruction_records_provenance(self, fixture_dir) -> None:
        from src.extraction.loader import load_events_from_file

        events = load_events_from_file(fixture_dir / "live_data_dump.json")
        tools = [n for r in TraceTreeBuilder().build_trees(events) for n in _walk(r)
                 if n.span_kind == SpanKind.TOOL]
        assert tools and all(n.action_event == "TopicAction" for n in tools)
        ops = [self.m.map_attributes(n).get("gen_ai.operation.name") for n in tools]
        assert "execute_tool" not in ops  # this dump has only flow-control actions

        events = load_events_from_file(fixture_dir / "multi_topic_conversation.json")
        tools = [n for r in TraceTreeBuilder().build_trees(events) for n in _walk(r)
                 if n.span_kind == SpanKind.TOOL]
        names = {n.tool_name for n in tools
                 if self.m.map_attributes(n).get("gen_ai.operation.name") == "execute_tool"}
        assert {"GetCalendarEvents", "BookMeetingRoom"} <= names


class TestAgentIdNormalisation:
    def test_direct_line_suffix_is_dropped(self) -> None:
        raw = "60427a23-899e-4597-cfe2-990f958f5a17@FHvqu6ZiuhHlX7zKO4sQZm9f9VY5TBhpOeLhcRH"
        evs = _conversation("c", "A", "A", "x", 0)
        evs[0].recipient_id = raw
        agent_id = TraceTreeBuilder().build_trees(evs)[0].agent_id
        assert agent_id == "60427a23-899e-4597-cfe2-990f958f5a17"

    def test_test_canvas_form(self) -> None:
        evs = _conversation("c", "A", "A", "x", 0)
        evs[0].recipient_id = "Default-env/aa8553e9"
        assert TraceTreeBuilder().build_trees(evs)[0].agent_id == "aa8553e9"

    def test_azure_sdk_logging_is_quiet(self) -> None:
        import logging

        from src.logging_config import configure_logging

        configure_logging()
        assert logging.getLogger("azure.core.pipeline.policies.http_logging_policy") \
            .getEffectiveLevel() == logging.WARNING
