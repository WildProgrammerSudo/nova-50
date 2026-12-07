"""Helpers for OpenAI-compatible function tool declarations."""
def function_tool(name, description, parameters):
    return {"type":"function","function":{"name":name,"description":description,"parameters":parameters}}
