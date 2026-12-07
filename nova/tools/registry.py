import json
from jsonschema import Draft202012Validator

class ToolRegistry:
    def __init__(self):
        self._tools = {}

    def register(self, name, description, parameters, handler):
        if name in self._tools:
            raise ValueError(f"tool already registered: {name}")
        Draft202012Validator.check_schema(parameters)
        self._tools[name] = {"name": name, "description": description,
                             "parameters": parameters, "handler": handler}

    def definitions(self):
        return [{"type": "function", "function": {
            "name": t["name"], "description": t["description"],
            "parameters": t["parameters"]}} for t in self._tools.values()]

    def validate_call(self, name, arguments):
        if name not in self._tools:
            raise KeyError(f"unknown tool: {name}")
        if isinstance(arguments, str):
            arguments = json.loads(arguments)
        Draft202012Validator(self._tools[name]["parameters"]).validate(arguments)
        return arguments

    def execute(self, name, arguments):
        args = self.validate_call(name, arguments)
        return self._tools[name]["handler"](**args)
