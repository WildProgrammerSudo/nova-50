# API and tool runtime

The service exposes OpenAI-style chat completions. Set `NOVA_MODEL_PATH` to a GGUF file and install `llama-cpp-python`.

## Endpoints

- `GET /health`
- `GET /v1/models`
- `POST /v1/chat/completions`

The chat endpoint accepts `messages`, `temperature`, `top_p`, `max_tokens`, `stream`, `tools` and `tool_choice`. Tool definitions use OpenAI's function-tool shape. The current adapter can validate and represent function-call requests, but model-driven tool selection must be trained and evaluated separately. Tool execution is deliberately not automatic: applications should execute calls in a trusted environment and send results back as `role: "tool"` messages.

Do not expose arbitrary host functions as tools. Validate arguments, apply authorization and timeouts, and audit side effects.
