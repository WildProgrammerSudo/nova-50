import pytest

from nova.api import make_prompt, normalize_tools, parse_tool_calls


def tools():
    return normalize_tools([{
        "type": "function",
        "function": {
            "name": "calculator",
            "description": "Evaluate a simple expression",
            "parameters": {
                "type": "object",
                "properties": {"expression": {"type": "string"}},
                "required": ["expression"],
                "additionalProperties": False,
            },
        },
    }, {
        "type": "function",
        "function": {
            "name": "clock",
            "description": "Get local time",
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        },
    }])


def test_parse_single_tool_call_and_validate_arguments():
    calls = parse_tool_calls(
        '{"name":"calculator","arguments":{"expression":"2+2"}}',
        tools(),
    )
    assert calls and len(calls) == 1
    assert calls[0]["function"]["name"] == "calculator"
    assert '"expression": "2+2"' in calls[0]["function"]["arguments"]


def test_parse_multiple_tool_calls():
    calls = parse_tool_calls(
        '{"tool_calls":[{"name":"calculator","arguments":{"expression":"2+2"}},'
        '{"name":"clock","arguments":{}}]}',
        tools(),
    )
    assert calls and len(calls) == 2


@pytest.mark.parametrize("output", [
    "not json",
    '{"name":"unknown","arguments":{}}',
    '{"name":"calculator","arguments":{"wrong":"x"}}',
])
def test_reject_invalid_tool_calls(output):
    assert parse_tool_calls(output, tools()) is None


def test_named_tool_choice_is_enforced():
    output = '{"name":"calculator","arguments":{"expression":"1+1"}}'
    assert parse_tool_calls(output, tools(), {"type": "function", "function": {"name": "calculator"}})
    assert parse_tool_calls(output, tools(), {"type": "function", "function": {"name": "clock"}}) is None


def test_prompt_includes_tool_protocol():
    prompt = make_prompt([{"role": "user", "content": "calculate"}], tools(), "required")
    assert "tool_calls" in prompt
    assert "MUST call" in prompt
