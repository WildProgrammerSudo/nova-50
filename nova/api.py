"""OpenAI-compatible API for a local NOVA GGUF model.

The model proposes tool calls; the client/application executes them. This API
never executes arbitrary model-generated tools itself.
"""
import json
import os
import time
import uuid
import threading
from typing import Any

from fastapi import FastAPI, HTTPException, Header, Depends
from fastapi.responses import StreamingResponse
from jsonschema import Draft202012Validator, ValidationError
from pydantic import BaseModel, Field, ConfigDict

app = FastAPI(title="NOVA Edge API", version="0.2.0")
_model = None
_model_error = None
_inference_lock = threading.Lock()
_load_lock = threading.Lock()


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

