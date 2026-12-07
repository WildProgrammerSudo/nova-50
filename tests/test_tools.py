import pytest
from nova.tools.registry import ToolRegistry

def test_schema_validation():
    r = ToolRegistry()
    r.register("sum", "Add two numbers", {
        "type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
        "required": ["a", "b"], "additionalProperties": False
    }, lambda a, b: a + b)
    assert r.execute("sum", '{"a":2,"b":3}') == 5
    with pytest.raises(Exception):
        r.validate_call("sum", {"a": "2", "b": 3})
