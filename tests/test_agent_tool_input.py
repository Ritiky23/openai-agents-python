from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import BaseModel, ValidationError

from agents import Agent, Runner, RunState, function_tool
from agents.agent_tool_input import (
    AgentAsToolInput,
    StructuredInputSchemaInfo,
    StructuredToolInputBuilderOptions,
    _build_schema_summary,
    _describe_json_schema_field,
    _format_enum_label,
    _format_literal_label,
    _read_schema_description,
    build_structured_input_schema_info,
    resolve_agent_tool_input,
)
from agents.testing import ScriptedModel, assistant_message, function_call


@pytest.mark.asyncio
async def test_agent_as_tool_input_schema_accepts_string() -> None:
    AgentAsToolInput.model_validate({"input": "hi"})
    with pytest.raises(ValidationError):
        AgentAsToolInput.model_validate({"input": []})


@pytest.mark.asyncio
async def test_resolve_agent_tool_input_returns_string_input() -> None:
    result = await resolve_agent_tool_input(params={"input": "hello"})
    assert result == "hello"


@pytest.mark.asyncio
async def test_resolve_agent_tool_input_falls_back_to_json() -> None:
    result = await resolve_agent_tool_input(params={"foo": "bar"})
    assert result == json.dumps({"foo": "bar"})


@pytest.mark.asyncio
async def test_resolve_agent_tool_input_preserves_non_ascii() -> None:
    result = await resolve_agent_tool_input(params={"city": "Москва 東京"})
    assert result == '{"city": "Москва 東京"}'
    assert "\\u" not in result


@pytest.mark.asyncio
async def test_default_builder_preserves_non_ascii() -> None:
    from agents.agent_tool_input import default_tool_input_builder

    result = default_tool_input_builder(
        {
            "params": {"city": "Москва 東京"},
            "summary": None,
            "json_schema": {
                "type": "object",
                "properties": {"city": {"type": "string", "description": "Город"}},
            },
        }
    )
    assert "Москва 東京" in result
    assert "Город" in result
    assert "\\u" not in result


def test_schema_summary_labels_preserve_non_ascii() -> None:
    assert _format_enum_label(["Москва", "東京"]) == 'enum("Москва" | "東京")'
    assert _format_literal_label({"const": "Москва"}) == 'literal("Москва")'


@pytest.mark.asyncio
async def test_resolve_agent_tool_input_preserves_input_with_extra_fields() -> None:
    result = await resolve_agent_tool_input(params={"input": "hello", "target": "world"})
    assert result == json.dumps({"input": "hello", "target": "world"})


@pytest.mark.asyncio
async def test_resolve_agent_tool_input_uses_default_builder_when_schema_info_exists() -> None:
    result = await resolve_agent_tool_input(
        params={"foo": "bar"},
        schema_info=StructuredInputSchemaInfo(summary="Summary"),
    )
    assert isinstance(result, str)
    assert "Input Schema Summary:" in result
    assert "Summary" in result


@pytest.mark.asyncio
async def test_resolve_agent_tool_input_returns_builder_items() -> None:
    items = [{"role": "user", "content": "custom input"}]

    async def builder(_options):
        return items

    result = await resolve_agent_tool_input(params={"input": "ignored"}, input_builder=builder)
    assert result == items


def test_build_structured_input_schema_info_handles_empty_schema() -> None:
    info = build_structured_input_schema_info(None, include_json_schema=False)
    assert info.summary is None
    assert info.json_schema is None


def test_build_structured_input_schema_info_generates_summary_for_simple_fields() -> None:
    schema = {
        "type": "object",
        "description": "Tool arguments.",
        "properties": {
            "mode": {"enum": ["fast", "safe"], "description": "Execution mode."},
            "status": {"const": "ok", "description": "Status marker."},
            "count": {"type": ["integer", "null"], "description": "Optional count."},
            "enabled": {"type": "boolean", "description": "Feature toggle."},
        },
        "required": ["mode", "status"],
    }

    info = build_structured_input_schema_info(schema, include_json_schema=True)

    assert info.summary is not None
    assert "Description: Tool arguments." in info.summary
    assert '- mode (enum("fast" | "safe"), required) - Execution mode.' in info.summary
    assert '- status (literal("ok"), required) - Status marker.' in info.summary
    assert "- count (integer | null, optional) - Optional count." in info.summary
    assert "- enabled (boolean, optional) - Feature toggle." in info.summary
    assert info.json_schema == schema


def test_schema_summary_returns_none_for_unsupported_shapes() -> None:
    assert _build_schema_summary({"type": "array"}) is None
    assert _build_schema_summary({"type": "object", "properties": []}) is None
    assert (
        _build_schema_summary(
            {
                "type": "object",
                "properties": {
                    "nested": {
                        "type": "object",
                        "properties": {"x": {"type": "string"}},
                    }
                },
            }
        )
        is None
    )


def test_private_schema_helper_edge_cases() -> None:
    assert _describe_json_schema_field("not-a-dict") is None
    assert _describe_json_schema_field({"type": ["integer", "string"]}) is None
    assert _describe_json_schema_field({"type": "array"}) is None
    assert _describe_json_schema_field({}) is None

    assert _read_schema_description("not-a-dict") is None

    assert _format_enum_label([]) == "enum"
    assert "..." in _format_enum_label([1, 2, 3, 4, 5, 6])
    assert _format_literal_label({}) == "literal"


def test_unicode_preview_limits() -> None:
    values = ["一", "二", "三", "四", "五", "六"]
    five = 'enum("一" | "二" | "三" | "四" | "五")'
    assert _format_enum_label(values[:5]) == five
    assert _format_enum_label(values) == five[:-1] + " | ...)"


class _ReportInput(BaseModel):
    key: str


@pytest.mark.asyncio
@pytest.mark.parametrize("use_stream", [False, True])
async def test_agent_as_tool_resume_skips_input_builder_when_source_removed(
    tmp_path: Path, use_stream: bool
) -> None:
    report_path = tmp_path / "A.txt"
    report_path.write_text("Original report", encoding="utf-8")
    events: list[str] = []
    stream_events: list[object] = []

    async def build(data: StructuredToolInputBuilderOptions) -> str:
        events.append("build")
        return (tmp_path / f"{data['params']['key']}.txt").read_text(encoding="utf-8")

    @function_tool(needs_approval=True)
    async def finalize() -> str:
        events.append("finalize")
        return "ok"

    child = Agent(
        name="Reviewer",
        tools=[finalize],
        model=ScriptedModel(
            [
                [function_call("finalize", {}, call_id="inner")],
                [assistant_message("reviewed")],
            ]
        ),
    )

    async def on_stream(payload: object) -> None:
        stream_events.append(payload)

    review = child.as_tool(
        "review",
        "Review",
        parameters=_ReportInput,
        input_builder=build,
        on_stream=on_stream if use_stream else None,
    )
    parent = Agent(
        name="Parent",
        tools=[review],
        tool_use_behavior="stop_on_first_tool",
        model=ScriptedModel([[function_call("review", {"key": "A"}, call_id="outer")]]),
    )

    first = await Runner.run(parent, "Review A")
    assert [getattr(i.raw_item, "call_id", None) for i in first.interruptions] == ["inner"]
    saved = first.to_state().to_string()
    assert "Original report" in saved

    # Simulate the temporary source file being archived/removed before resume.
    report_path.rename(tmp_path / "archived.txt")

    resumed_state = await RunState.from_string(parent, saved)
    resumed_state.approve(resumed_state.get_interruptions()[0])
    result = await Runner.run(parent, resumed_state)

    assert events == ["build", "finalize"]
    assert result.final_output == "reviewed"
    assert result.interruptions == []
    if use_stream:
        assert stream_events
