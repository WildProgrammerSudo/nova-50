"""OpenAI-compatible API for a local NOVA GGUF model.

The model proposes tool calls; the client/application executes them. This API
never executes arbitrary model-generated tools itself.
"""
import json
import os
import threading
import time
import uuid
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import StreamingResponse
from jsonschema import Draft202012Validator, ValidationError
from pydantic import BaseModel, ConfigDict, Field

app = FastAPI(title="NOVA Edge API", version="0.2.0")
_model = None
_model_error = None
_load_lock = threading.Lock()
_inference_lock = threading.Lock()


def require_api_key(authorization: str | None = Header(default=None)):
    expected = os.getenv("NOVA_API_KEY")
    if not expected:
        if os.getenv("NOVA_ALLOW_UNAUTHENTICATED", "0") == "1":
            return
        raise HTTPException(
            status_code=503,
            detail="Set NOVA_API_KEY, or explicitly set NOVA_ALLOW_UNAUTHENTICATED=1 for a trusted local-only deployment",
        )
    if authorization != f"Bearer {expected}":
        raise HTTPException(status_code=401, detail="invalid or missing bearer token")


def ensure_context(llm, prompt, max_tokens):
    context_size = int(os.getenv("NOVA_CONTEXT", "1024"))
    try:
        prompt_tokens = len(llm.tokenize(prompt.encode("utf-8"), add_bos=False))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"prompt tokenization failed: {exc}") from exc
    if prompt_tokens + max_tokens > context_size:
        raise HTTPException(
            status_code=400,
            detail=f"prompt ({prompt_tokens} tokens) plus max_tokens ({max_tokens}) exceeds context ({context_size}); shorten history or max_tokens",
        )


def get_model():
    global _model, _model_error
    if _model is not None:
        return _model
    with _load_lock:
        if _model is not None:
            return _model
        path = os.getenv("NOVA_MODEL_PATH", "models/nova-edge-q4_0.gguf")
        if not os.path.isfile(path):
            _model_error = f"GGUF model not found: {path}"
            return None
        try:
            from llama_cpp import Llama
            _model = Llama(
                model_path=path,
                n_ctx=int(os.getenv("NOVA_CONTEXT", "1024")),
                n_threads=int(os.getenv("NOVA_THREADS", "1")),
                n_threads_batch=int(os.getenv("NOVA_THREADS_BATCH", os.getenv("NOVA_THREADS", "1"))),
                n_batch=int(os.getenv("NOVA_BATCH", "64")),
                use_mmap=True,
                use_mlock=False,
                verbose=False,
            )
            _model_error = None
        except Exception as exc:
            _model_error = str(exc)
        return _model


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")
    model: str = "nova-edge"
    messages: list[dict[str, Any]] = Field(min_length=1)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    top_p: float = Field(default=0.9, gt=0.0, le=1.0)
    max_tokens: int = Field(default=256, ge=1, le=2048)
    stream: bool = False
    tools: list[dict[str, Any]] | None = None
    tool_choice: Any = "auto"
    response_format: dict[str, Any] | None = None


def validate_messages(messages):
    allowed = {"system", "user", "assistant", "tool"}
    for index, message in enumerate(messages):
        if not isinstance(message, dict) or message.get("role") not in allowed:
            raise HTTPException(status_code=400, detail=f"messages[{index}] has an unsupported role")
        content = message.get("content")
        if content is not None and not isinstance(content, (str, list)):
            raise HTTPException(status_code=400, detail=f"messages[{index}].content must be a string or content array")


def normalize_tools(tools):
    normalized = []
    names = set()
    for index, item in enumerate(tools or []):
        if not isinstance(item, dict):
            raise HTTPException(status_code=400, detail=f"tools[{index}] must be an object")
        fn = item.get("function", item)
        if not isinstance(fn, dict) or not isinstance(fn.get("name"), str) or not fn["name"]:
            raise HTTPException(status_code=400, detail=f"tools[{index}] has no function name")
        name = fn["name"]
        if name in names:
            raise HTTPException(status_code=400, detail=f"duplicate tool name: {name}")
        names.add(name)
        schema = fn.get("parameters", {"type": "object"})
        try:
            Draft202012Validator.check_schema(schema)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"invalid schema for tool {name}: {exc}") from exc
        normalized.append({
            "name": name,
            "description": fn.get("description", ""),
            "parameters": schema,
        })
    return normalized


def make_prompt(messages, tools=None, tool_choice="none", response_format=None):
    prompt = (
        "You are NOVA, a concise and helpful Persian-English assistant. "
        "Answer in the user's language. Follow the conversation format exactly.\n"
    )
    if tools and tool_choice != "none":
        prompt += (
            "You may call only the tools listed below. Do not invent tools. "
            "For one call, output only JSON: "
            '{"name":"tool_name","arguments":{"key":"value"}}. '
            "For multiple calls, output only JSON: "
            '{"tool_calls":[{"name":"tool_name","arguments":{}},...]} . '
            "Do not add Markdown or explanatory text around a tool-call JSON object.\n"
            "Available tools:\n" + json.dumps(tools, ensure_ascii=False) + "\n"
        )
        if tool_choice == "required":
            prompt += "You MUST call at least one available tool.\n"
        elif isinstance(tool_choice, dict):
            selector = tool_choice.get("function")
            name = selector.get("name") if isinstance(selector, dict) else None
            prompt += f"If calling a tool, you MUST use {name}.\n"

    if response_format:
        if response_format.get("type") == "json_object":
            prompt += "Return only one valid JSON object.\n"
        elif response_format.get("type") == "json_schema":
            spec = response_format.get("json_schema", {})
            prompt += "Return only JSON matching this schema:\n"
            prompt += json.dumps(spec.get("schema", {}), ensure_ascii=False) + "\n"

    for message in messages:
        role = message["role"].capitalize()
        content = message.get("content", "")
        if isinstance(content, list):
            content = " ".join(
                str(part.get("text", "")) for part in content if isinstance(part, dict)
            )
        prompt += f"{role}: {content or ''}\n"
    return prompt + "Assistant: "


def parse_tool_calls(output, tools, tool_choice="auto"):
    try:
        payload = json.loads(output.strip())
    except (TypeError, json.JSONDecodeError):
        return None

    if isinstance(payload, dict) and isinstance(payload.get("tool_calls"), list):
        candidates = payload["tool_calls"]
    elif isinstance(payload, dict) and isinstance(payload.get("name"), str):
        candidates = [payload]
    else:
        return None
    if not candidates:
        return None

    definitions = {tool["name"]: tool for tool in tools}
    calls = []
    for candidate in candidates:
        if not isinstance(candidate, dict) or not isinstance(candidate.get("name"), str):
            return None
        name = candidate["name"]
        definition = definitions.get(name)
        if definition is None:
            return None
        arguments = candidate.get("arguments", {})
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except json.JSONDecodeError:
                return None
        try:
            Draft202012Validator(definition["parameters"]).validate(arguments)
        except Exception:
            return None
        calls.append({
            "id": "call_" + uuid.uuid4().hex[:24],
            "type": "function",
            "function": {
                "name": name,
                "arguments": json.dumps(arguments, ensure_ascii=False),
            },
        })

    if isinstance(tool_choice, dict):
        selector = tool_choice.get("function")
        required_name = selector.get("name") if isinstance(selector, dict) else None
        if len(calls) != 1 or calls[0]["function"]["name"] != required_name:
            return None
    return calls


def validate_response_format(output, response_format):
    if not response_format:
        return
    kind = response_format.get("type")
    if kind not in {"json_object", "json_schema"}:
        raise HTTPException(status_code=400, detail="response_format must be json_object or json_schema")
    try:
        parsed = json.loads(output)
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=502, detail="model returned invalid JSON") from exc
    if not isinstance(parsed, dict):
        raise HTTPException(status_code=502, detail="model did not return a JSON object")
    if kind == "json_schema":
        schema = response_format.get("json_schema", {}).get("schema")
        if not isinstance(schema, dict):
            raise HTTPException(status_code=400, detail="json_schema.schema is required")
        try:
            Draft202012Validator.check_schema(schema)
            Draft202012Validator(schema).validate(parsed)
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"model output did not match JSON Schema: {exc}") from exc


@app.get("/health")
def health():
    loaded = get_model() is not None
    return {
        "status": "ok" if loaded else "model_unavailable",
        "model_loaded": loaded,
        "error": _model_error,
    }


@app.get("/v1/models")
def models():
    return {
        "object": "list",
        "data": [{
            "id": os.getenv("NOVA_MODEL_NAME", "nova-edge"),
            "object": "model",
            "created": int(time.time()),
            "owned_by": "WildProgrammerSudo",
        }],
    }


@app.post("/v1/chat/completions")
def chat(req: ChatRequest, _auth: None = Depends(require_api_key)):
    validate_messages(req.messages)
    tools = normalize_tools(req.tools)
    if not isinstance(req.tool_choice, (str, dict)) or (
        isinstance(req.tool_choice, str) and req.tool_choice not in {"auto", "none", "required"}
    ):
        raise HTTPException(status_code=400, detail="tool_choice must be auto, none, required or a function selector")
    if isinstance(req.tool_choice, dict):
        selector = req.tool_choice.get("function")
        name = selector.get("name") if isinstance(selector, dict) else None
        if not name or name not in {tool["name"] for tool in tools}:
            raise HTTPException(status_code=400, detail="tool_choice references an unknown function")
    if req.response_format and req.response_format.get("type") not in {"json_object", "json_schema"}:
        raise HTTPException(status_code=400, detail="unsupported response_format")
    if req.stream and tools and req.tool_choice != "none":
        raise HTTPException(status_code=400, detail="streaming tool calls are not supported by this model adapter yet")
    if req.stream and req.response_format:
        raise HTTPException(status_code=400, detail="streaming with response_format is not supported")

    llm = get_model()
    if llm is None:
        raise HTTPException(status_code=503, detail={"error": "model_not_loaded", "message": _model_error})

    prompt = make_prompt(req.messages, tools, req.tool_choice, req.response_format)
    ensure_context(llm, prompt, req.max_tokens)
    stop = ["\nUser:", "\nSystem:", "\nTool:"]
    completion_id = "chatcmpl-" + uuid.uuid4().hex[:16]
    created = int(time.time())

    if req.stream:
        def events():
            with _inference_lock:
                stream = llm(
                    prompt,
                    max_tokens=req.max_tokens,
                    temperature=req.temperature,
                    top_p=req.top_p,
                    stop=stop,
                    stream=True,
                )
                for part in stream:
                    delta = part["choices"][0].get("text", "")
                    payload = {
                        "id": completion_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": req.model,
                        "choices": [{"index": 0, "delta": {"content": delta}, "finish_reason": None}],
                    }
                    yield "data: " + json.dumps(payload, ensure_ascii=False) + "\n\n"
            final = {
                "id": completion_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": req.model,
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            }
            yield "data: " + json.dumps(final, ensure_ascii=False) + "\n\n"
            yield "data: [DONE]\n\n"
        return StreamingResponse(events(), media_type="text/event-stream")

    with _inference_lock:
        result = llm(
            prompt,
            max_tokens=req.max_tokens,
            temperature=req.temperature,
            top_p=req.top_p,
            stop=stop,
        )
    output = result["choices"][0]["text"].strip()
    validate_response_format(output, req.response_format)
    calls = parse_tool_calls(output, tools, req.tool_choice) if tools and req.tool_choice != "none" else None

    if req.tool_choice == "required" and not calls:
        raise HTTPException(status_code=502, detail="model failed to produce a valid tool call")
    if isinstance(req.tool_choice, dict) and not calls:
        raise HTTPException(status_code=502, detail="model failed to call the required function")

    if calls:
        message = {"role": "assistant", "content": None, "tool_calls": calls}
        finish = "tool_calls"
    else:
        message = {"role": "assistant", "content": output}
        finish = "stop"

    return {
        "id": completion_id,
        "object": "chat.completion",
        "created": created,
        "model": req.model,
        "choices": [{"index": 0, "message": message, "finish_reason": finish}],
        "usage": result.get("usage", {}),
    }


@app.post("/v1/completions")
def completions(body: dict[str, Any], _auth: None = Depends(require_api_key)):
    prompt = body.get("prompt", "")
    if not isinstance(prompt, str):
        raise HTTPException(status_code=400, detail="prompt must be a string")
    try:
        max_tokens = int(body.get("max_tokens", 128))
        temperature = float(body.get("temperature", 0.7))
        top_p = float(body.get("top_p", 0.9))
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail="invalid generation parameters") from exc
    if not 1 <= max_tokens <= 2048 or not 0 <= temperature <= 2 or not 0 < top_p <= 1:
        raise HTTPException(status_code=400, detail="invalid generation parameters")
    llm = get_model()
    if llm is None:
        raise HTTPException(status_code=503, detail={"error": "model_not_loaded", "message": _model_error})
    ensure_context(llm, prompt, max_tokens)
    with _inference_lock:
        result = llm(prompt, max_tokens=max_tokens, temperature=temperature, top_p=top_p)
    return {
        "id": "cmpl-" + uuid.uuid4().hex[:16],
        "object": "text_completion",
        "created": int(time.time()),
        "model": body.get("model", "nova-edge"),
        "choices": [{"text": result["choices"][0]["text"], "index": 0, "finish_reason": "stop"}],
        "usage": result.get("usage", {}),
    }
