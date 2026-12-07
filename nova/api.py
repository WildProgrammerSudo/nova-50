import json, os, time, uuid
from typing import Any
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from jsonschema import Draft202012Validator

app = FastAPI(title="NOVA-50 API", version="0.1.0")
_model = None
_model_error = None

def get_model():
    global _model, _model_error
    if _model is not None:
        return _model
    path = os.getenv("NOVA_MODEL_PATH", "models/nova-50-q4_k_m.gguf")
    if not os.path.isfile(path):
        _model_error = f"GGUF model not found: {path}"
        return None
    try:
        from llama_cpp import Llama
        _model = Llama(model_path=path, n_ctx=int(os.getenv("NOVA_CONTEXT", "2048")),
                       n_threads=int(os.getenv("NOVA_THREADS", "2")), verbose=False)
        _model_error = None
    except Exception as exc:
        _model_error = str(exc)
    return _model

class ChatRequest(BaseModel):
    model: str = "nova-50"
    messages: list[dict[str, Any]]
    temperature: float = 0.7
    top_p: float = 0.9
    max_tokens: int = 256
    stream: bool = False
    tools: list[dict[str, Any]] | None = None
    tool_choice: Any = "auto"
    response_format: dict[str, Any] | None = None

def make_prompt(messages, tools=None, tool_choice="none", response_format=None):
    prompt = ""
    if tools and tool_choice != "none":
        available = []
        for item in tools:
            fn = item.get("function", item)
            available.append({"name": fn.get("name"), "description": fn.get("description", ""),
                              "parameters": fn.get("parameters", {"type": "object"})})
        prompt += ("You are NOVA-50. Answer in the user's language.\n"
                   "If a tool is needed, output ONLY one JSON object: "
                   '{"name":"tool_name","arguments":{...}}. Never invent tools. '
                   "Available tools:\n" + json.dumps(available, ensure_ascii=False) + "\n")
        if tool_choice == "required":
            prompt += "You MUST call one available tool.\n"
        elif isinstance(tool_choice, dict):
            fn = tool_choice.get("function", {}).get("name")
            prompt += f"If calling a tool, you MUST use {fn}.\n"
    if response_format and response_format.get("type") == "json_object":
        prompt += "Return only a valid JSON object.\n"
    for m in messages:
        role = str(m.get("role", "user")).capitalize()
        content = m.get("content", "")
        if isinstance(content, list):
            content = " ".join(str(x.get("text", "")) for x in content if isinstance(x, dict))
        prompt += f"{role}: {content}\n"
    return prompt + "Assistant:"

def parse_tool_call(text, tools):
    try:
        obj = json.loads(text.strip())
    except Exception:
        return None
    if not isinstance(obj, dict) or not isinstance(obj.get("name"), str):
        return None
    fn = next((t.get("function", t) for t in tools or []
               if (t.get("function", t).get("name") == obj["name"])), None)
    if fn is None:
        return None
    args = obj.get("arguments", {})
    if isinstance(args, str):
        try: args = json.loads(args)
        except Exception: return None
    schema = fn.get("parameters", {"type": "object"})
    try:
        Draft202012Validator(schema).validate(args)
    except Exception:
        return None
    return {"id": "call_" + uuid.uuid4().hex[:24], "type": "function",
            "function": {"name": obj["name"], "arguments": json.dumps(args, ensure_ascii=False)}}

@app.get("/health")
def health():
    loaded = get_model() is not None
    return {"status": "ok" if loaded else "model_unavailable",
            "model_loaded": loaded, "error": _model_error}

@app.get("/v1/models")
def models():
    return {"object": "list", "data": [{"id": "nova-50", "object": "model",
            "created": int(time.time()), "owned_by": "WildProgrammerSudo"}]}

@app.post("/v1/chat/completions")
def chat(req: ChatRequest):
    llm = get_model()
    if llm is None:
        raise HTTPException(status_code=503, detail={"error": "model_not_loaded", "message": _model_error})
    if req.stream and req.tools and req.tool_choice != "none":
        raise HTTPException(status_code=400, detail="Streaming tool calls are not implemented yet")
    prompt = make_prompt(req.messages, req.tools, req.tool_choice, req.response_format)
    stop = ["\nUser:", "\nSystem:", "\nTool:"]
    if req.stream:
        def events():
            stream = llm(prompt, max_tokens=req.max_tokens, temperature=req.temperature,
                         top_p=req.top_p, stop=stop, stream=True)
            for part in stream:
                delta = part["choices"][0].get("text", "")
                payload = {"id": "chatcmpl-" + uuid.uuid4().hex[:16], "object": "chat.completion.chunk",
                           "created": int(time.time()), "model": req.model,
                           "choices": [{"index": 0, "delta": {"content": delta}, "finish_reason": None}]}
                yield "data: " + json.dumps(payload, ensure_ascii=False) + "\n\n"
            yield "data: [DONE]\n\n"
        return StreamingResponse(events(), media_type="text/event-stream")
    result = llm(prompt, max_tokens=req.max_tokens, temperature=req.temperature,
                 top_p=req.top_p, stop=stop)
    output = result["choices"][0]["text"].strip()
    call = parse_tool_call(output, req.tools) if req.tools and req.tool_choice != "none" else None
    if call:
        message = {"role": "assistant", "content": None, "tool_calls": [call]}
        finish = "tool_calls"
    else:
        message = {"role": "assistant", "content": output}
        finish = "stop"
    return {"id": "chatcmpl-" + uuid.uuid4().hex[:16], "object": "chat.completion",
            "created": int(time.time()), "model": req.model,
            "choices": [{"index": 0, "message": message, "finish_reason": finish}],
            "usage": result.get("usage", {})}

@app.post("/v1/completions")
def completions(body: dict[str, Any]):
    llm = get_model()
    if llm is None:
        raise HTTPException(status_code=503, detail={"error": "model_not_loaded", "message": _model_error})
    prompt = body.get("prompt", "")
    result = llm(prompt, max_tokens=int(body.get("max_tokens", 128)),
                 temperature=float(body.get("temperature", 0.7)),
                 top_p=float(body.get("top_p", 0.9)))
    return {"id": "cmpl-" + uuid.uuid4().hex[:16], "object": "text_completion",
            "created": int(time.time()), "model": body.get("model", "nova-50"),
            "choices": [{"text": result["choices"][0]["text"], "index": 0,
                         "finish_reason": "stop"}], "usage": result.get("usage", {})}
