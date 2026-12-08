# NOVA-50

**Fast Persian-English bilingual language model research project** with an OpenAI-compatible inference API and JSON-Schema tool-calling runtime.

> Status: early implementation. The repository contains an experimental model definition, training utilities, API/runtime scaffolding and tests. **No trained checkpoint is included yet.** The 60 tokens/s target on a 2-core CPU is a benchmark goal, not a measured or guaranteed result.

## Design targets

- Persian and English at equal priority; answer in the user's language and support code-switching.
- Approximately 45M parameters, decoder-only Transformer, tied embeddings, RMSNorm, RoPE and SwiGLU.
- CPU-first inference; GGUF/llama.cpp is the intended deployment path.
- OpenAI-style `/v1/chat/completions`, SSE streaming, JSON output and tool-call message format.
- Runtime features (tool registry, schema validation and SQLite memory) remain separate from model weights.

## Current implementation status

| Component | Status |
|---|---|
| PyTorch model/config/parameter counter | Experimental implementation |
| Training loop and checkpoint resume | Minimal implementation |
| Tokenizer training | SentencePiece BPE utility |
| OpenAI-compatible API | llama-cpp-python backend adapter (non-streaming tool calls in experimental format) |
| Tool registry/schema validation | Implemented runtime foundation |
| SQLite conversation memory | Implemented basic store |
| Colab notebook | Starter notebook; not a completed training run |
| GGUF export | Requires llama.cpp conversion tooling |
| Quality and speed targets | Not yet benchmarked |

## Quick start (API)

Python 3.10+ is recommended. For a CPU build, install the package dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install llama-cpp-python
```

Place a compatible GGUF model at `models/nova-50-q4_k_m.gguf` (or set `NOVA_MODEL_PATH`), then:

```bash
export NOVA_MODEL_PATH=models/nova-50-q4_k_m.gguf
uvicorn nova.api:app --host 0.0.0.0 --port 8000
```

Check `GET /health`, list models with `GET /v1/models`, and send an OpenAI-compatible request:

```bash
curl http://localhost:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"nova-50","messages":[{"role":"user","content":"سلام! خودت را معرفی کن."}]}'
```

If no GGUF file is configured, the server starts in unavailable-backend mode and returns HTTP 503 for generation rather than fabricating model output.

## Persian instruction dataset\n\nNOVA-50 includes an importer for the [Persian Instruct Dataset](https://github.com/mostafaamiri/Persian_instruct_dataset). It is used for Persian SFT, not as the only pretraining source. The upstream repository does not specify an explicit dataset license in its README; verify permission before training or redistributing derived weights. See [docs/PERSIAN_DATASET.md](docs/PERSIAN_DATASET.md).\n\nDownload and normalize it (raw data stays outside Git):\n\n```bash\npython scripts/import_persian_instruct.py\n```\n\nThis creates `data/processed/persian_instruct.jsonl` for training and `data/processed/persian_instruct.txt` for tokenizer training.\n\n## Train a tokenizer

Prepare a UTF-8 text file with one training sample per line. Only use data you have the right to use.

```bash
python scripts/train_tokenizer.py --input data/processed/persian_instruct.txt --prefix artifacts/nova_tokenizer --vocab-size 32000
```

The tokenizer utility requires SentencePiece. Review the vocabulary and inspect Persian/English fertility (tokens per word) before training the model.

## Model configuration and parameter count

```bash
python -m nova.count_params --config configs/model.yaml
```

The initial configuration is designed to land near 45M parameters with a 32K vocabulary and tied token embeddings. Treat the printed count as authoritative if the config changes.

## Training

The initial trainer is a research baseline, not a complete large-scale pretraining system. It supports causal language-model loss, gradient accumulation, periodic checkpoints and resume. Supply a JSONL file containing a `text` field per line:

```bash
python -m nova.train \
  --config configs/model.yaml \
  --data data/train.jsonl \
  --tokenizer artifacts/nova_tokenizer.model \
  --output checkpoints/nova-50 \
  --steps 1000
```

Checkpoint files include model, optimizer, scheduler, step and RNG state. Start with a tiny dataset to verify the pipeline before any expensive run.

### Google Colab

Open `notebooks/NOVA_50_Colab.ipynb` in Google Colab. The notebook installs dependencies, checks runtime hardware, explains data preparation and runs a small smoke-test. It does not download proprietary datasets or claim that a trained NOVA checkpoint already exists.

## Tool calling

The API accepts standard OpenAI-style `tools` definitions and validates tool arguments against their JSON Schema before returning a tool call. Model-side tool selection still requires dedicated supervised training and evaluation; the runtime cannot guarantee correct tool selection from an untrained checkpoint. See [docs/API.md](docs/API.md).

## Data policy

Do not scrape or redistribute datasets without checking their terms. Keep a provenance manifest for every source, including license, URL, acquisition date, language, filtering and redistribution constraints. See [docs/DATA_POLICY.md](docs/DATA_POLICY.md).

## Benchmarks and acceptance criteria

Run `python scripts/benchmark.py --model models/nova-50-q4_k_m.gguf`. Record CPU model, compiler/runtime, thread count, context length, quantization, prompt length, generated tokens, warm-up and repeated-run median. Acceptance requires:
- measured decode speed >= 60 tokens/s on the actual target 2-core machine;
- peak RAM <= 3 GB under the agreed context and concurrency;
- separate Persian and English human/automated quality evaluations;
- tool-call exact-match and JSON-schema validity tests.

No speed or quality claim should be published until reproducible measurements exist.

## Project structure

- `nova/model.py`: experimental PyTorch decoder-only model
- `nova/train.py`: baseline causal-LM trainer and resumable checkpoints
- `nova/api.py`: OpenAI-compatible HTTP API
- `nova/tools/`: tool registry and schema validation
- `nova/memory/`: SQLite conversation memory
- `configs/`: model and training settings
- `notebooks/`: Colab starter notebook
- `docs/`: data and API notes

## License

Code license: Apache-2.0. Model weights and datasets may have separate terms; do not assume the code license grants rights to training data or derived weights.
