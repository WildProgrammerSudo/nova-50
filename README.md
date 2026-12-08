# NOVA-50

**Fast Persian-English bilingual language model research project** with an OpenAI-compatible inference API and JSON-Schema tool-calling runtime.

> Status: early implementation. The repository contains an experimental model definition, training utilities, API/runtime scaffolding and tests. **No trained checkpoint is included yet.** The new NOVA Edge profile is experimental. The 50 tokens/s target on a 2 GB CPU-only system is an acceptance goal, not a measured or guaranteed result.

## Design targets

- Persian and English at equal priority; answer in the user's language and support code-switching.
- Legacy research profile: approximately 45M parameters. New experimental edge profile: approximately 12.6M parameters, 8,192-token vocabulary, 1,024-token context, tied embeddings, RMSNorm, RoPE and SwiGLU.
- CPU-first inference; GGUF/llama.cpp is the intended deployment path.
- OpenAI-style `/v1/chat/completions`, SSE streaming, JSON output and tool-call message format.
- Runtime features (tool registry, schema validation and SQLite memory) remain separate from model weights.

## Bundled bilingual starter dataset

The repository includes a small, original synthetic starter dataset under [`data/`](data/):

- [`bilingual_corpus.txt`](data/bilingual_corpus.txt) — 83 one-line Persian and English samples for tokenizer training and language-model pretraining.
- [`sft_train.jsonl`](data/sft_train.jsonl) — 44 chat examples using `messages[]` with system, user, and assistant roles.
- [`sft_eval.jsonl`](data/sft_eval.jsonl) — 31 held-out examples; do not use them for training or distillation.
- [`DATA_LICENSE.md`](data/DATA_LICENSE.md) — provenance and CC0 1.0 dedication for these authored files only.

The Colab notebook reads these files directly from the selected repository branch; no manual upload is needed. This is a **small bootstrap dataset**, not enough by itself to establish strong bilingual fluency or production quality. Expand it with reviewed, diverse, licensed material before serious training. The dataset license does not automatically cover external datasets, teacher models, distilled outputs, or model weights.

## NOVA Edge (experimental low-resource profile)

The edge configuration is in `configs/edge.yaml`. Inspect its exact parameter count with:

```bash
python -m nova.count_params --config configs/edge.yaml
```

The design and release gates are documented in [docs/EDGE_DESIGN.md](docs/EDGE_DESIGN.md). Assistant-only SFT is implemented in `nova.sft` ([format and usage](docs/SFT.md)); a Llama-compatible HF exporter is available in `nova.export_hf` ([GGUF workflow](docs/EXPORT_GGUF.md)), held-out evaluation ([guide](docs/EVALUATION.md)), and CPU deployment ([guide](docs/DEPLOYMENT.md)), and optional teacher distillation ([guide](docs/DISTILLATION.md)). The profile is not yet a trained bilingual assistant and has not been benchmarked on reference hardware. Its smaller vocabulary is a compute/memory trade-off that must be validated on real Persian and English text.

## Current implementation status

| Component | Status |
|---|---|
| PyTorch model/config/parameter counter | Experimental implementation |
| Training loop and checkpoint resume | Baseline causal-LM trainer with warmup/decay, gradient accumulation and atomic checkpoints; no validation loop yet |
| Tokenizer training | SentencePiece BPE utility with small-corpus vocabulary fallback |
| OpenAI-compatible API | llama-cpp-python backend adapter (experimental tool-call format) |
| Tool registry/schema validation | Implemented runtime foundation |
| SQLite conversation memory | Implemented basic store |
| Colab notebook | NOVA Edge workflow: bilingual data → tokenizer → pretraining → SFT → evaluation → live chat → export |
| Assistant-only SFT | Initial trainer supports `messages[]` with assistant-only loss masking; no validation/resume yet |
| HF/GGUF export | Llama-compatible exporter and native-vs-HF parity checker added; conversion still requires validation |
| Quality and speed targets | Not yet benchmarked |

## Quick start (API)

Python 3.10+ is recommended. For a CPU build, install the package dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-runtime.txt
```

Place a compatible GGUF model at `models/nova-edge-q4_0.gguf` (or set `NOVA_MODEL_PATH`), then:

```bash
export NOVA_MODEL_PATH=models/nova-edge-q4_0.gguf
export NOVA_API_KEY="replace-with-a-long-random-secret"
uvicorn nova.api:app --host 0.0.0.0 --port 8000
```

Check `GET /health`, list models with `GET /v1/models`, and send an OpenAI-compatible request:

```bash
curl http://localhost:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -H "Authorization: Bearer $NOVA_API_KEY" \
  -d '{"model":"nova-edge","messages":[{"role":"user","content":"سلام! خودت را معرفی کن."}]}'
```

If no GGUF file is configured, the server starts in unavailable-backend mode and returns HTTP 503 for generation rather than fabricating model output.

## Colab end-to-end workflow

Open [NOVA Edge Colab](https://colab.research.google.com/github/WildProgrammerSudo/nova-50/blob/edge-runtime-design/notebooks/NOVA_Edge_Colab.ipynb). It expects user-supplied, licensed bilingual pretraining text, assistant SFT JSONL and held-out evaluation JSONL. It is an experimental training workflow, not a pre-trained model download.

## Persian instruction dataset

NOVA-50 includes an importer for the [Persian Instruct Dataset](https://github.com/mostafaamiri/Persian_instruct_dataset). It is used for Persian SFT, not as the only pretraining source. The upstream repository does not specify an explicit dataset license in its README; verify permission before training or redistributing derived weights. See [docs/PERSIAN_DATASET.md](docs/PERSIAN_DATASET.md).

Download and normalize it (raw data stays outside Git):

```bash
python scripts/import_persian_instruct.py --messages-output data/processed/persian_instruct_sft.jsonl
```

This creates:
- `data/processed/persian_instruct.jsonl` for model training;
- `data/processed/persian_instruct.txt` for tokenizer training;
- `data/processed/persian_instruct_sft.jsonl` for assistant-only SFT.

## Train a tokenizer

Prepare a UTF-8 text file with one training sample per line. Only use data you have the right to use. For the final bilingual tokenizer, combine appropriately balanced Persian and English corpora.

```bash
python scripts/train_tokenizer.py \
  --input data/processed/persian_instruct.txt \
  --prefix artifacts/nova_tokenizer \
  --vocab-size 32000
```

The tokenizer utility checks that the input exists and is non-empty. It uses `hard_vocab_limit=False`, so a small corpus can produce fewer than the requested 32,000 pieces rather than failing.

## Model configuration and parameter count

```bash
python -m nova.count_params --config configs/model.yaml
```

Treat the printed count as authoritative if the config changes.

## Training

The trainer expects JSONL with one object per line and a non-empty `text` field. The Persian importer creates a compatible file. Run:

```bash
python -m nova.train \
  --config configs/model.yaml \
  --data data/processed/persian_instruct.jsonl \
  --tokenizer artifacts/nova_tokenizer.model \
  --output checkpoints/nova-50 \
  --steps 20 \
  --batch-size 1 \
  --warmup-steps 2
```

The example is a short smoke test, not meaningful model training. The trainer supports gradient accumulation, linear learning-rate warmup/decay, input validation, periodic/final atomic checkpoints, optimizer/scheduler state and RNG state. A final checkpoint is saved as `checkpoints/nova-50/last.pt`.

Resume to a total optimizer step target (not an additional-step count):

```bash
python -m nova.train \
  --config configs/model.yaml \
  --data data/processed/persian_instruct.jsonl \
  --tokenizer artifacts/nova_tokenizer.model \
  --output checkpoints/nova-50 \
  --resume checkpoints/nova-50/last.pt \
  --steps 100
```

Run tests with `pip install -r requirements-dev.txt && pytest -q`.

### Google Colab

Open `notebooks/NOVA_50_Colab.ipynb` in Google Colab. The notebook updates/clones the repository, prepares or validates the data paths, trains the tokenizer before the model, runs tests, executes a smoke training run, verifies the checkpoint and documents how to resume. It does not claim that a trained NOVA checkpoint already exists.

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
- `notebooks/`: Colab workflow
- `docs/`: data and API notes

## License

Code license: Apache-2.0. Model weights and datasets may have separate terms; do not assume the code license grants rights to training data or derived weights.
