# CPU deployment and export acceptance

## Build and quantize

Use a pinned [llama.cpp](https://github.com/ggml-org/llama.cpp) checkout. The project supports CPU execution across common x86 SIMD levels and multiple quantization formats; the build must target the compatibility tier rather than only the developer's machine. See the upstream [CPU build guide](https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md).

First export the checkpoint to a Hugging Face Llama-compatible directory using [EXPORT_GGUF.md](EXPORT_GGUF.md). Before converting to GGUF, run the native-vs-HF parity check:

```bash
python -m nova.check_export_parity --config configs/edge.yaml --checkpoint checkpoints/nova-edge-sft/last.pt --tokenizer artifacts/nova_edge.model --hf-model artifacts/nova-edge-hf
```

Only continue when the numerical parity check passes. Then convert and quantize with the same llama.cpp revision used by the deployment test.

## Run the OpenAI-compatible API

Install the inference-only dependencies from `requirements-runtime.txt`. This intentionally excludes PyTorch, SentencePiece and training libraries to keep the serving environment small. Then:

Linux/macOS:
```bash
export NOVA_MODEL_PATH=models/nova-edge-q4_0.gguf
export NOVA_THREADS=1
export NOVA_CONTEXT=1024
export NOVA_API_KEY="replace-with-a-long-random-secret"
uvicorn nova.api:app --host 127.0.0.1 --port 8000
```

Windows PowerShell:
```powershell
$env:NOVA_MODEL_PATH="models/nova-edge-q4_0.gguf"
$env:NOVA_THREADS="1"
$env:NOVA_CONTEXT="1024"
$env:NOVA_API_KEY="replace-with-a-long-random-secret"
python -m uvicorn nova.api:app --host 127.0.0.1 --port 8000
```

Send the API key in the standard OpenAI Authorization header: `Authorization: Bearer $NOVA_API_KEY`. Generation endpoints require a key by default. For a trusted loopback-only development instance, you may explicitly set `NOVA_ALLOW_UNAUTHENTICATED=1`; never use that setting on a network-exposed service. Keep the key out of source control and logs.

Health check:
```bash
curl http://127.0.0.1:8000/health
```

OpenAI-compatible endpoint: `POST /v1/chat/completions`. Tool calls are returned to the client after JSON Schema validation; the API does not execute arbitrary tools.

## CPU compatibility tiers

Build and test at least:
- generic x86-64 baseline (no AVX2 assumption);
- AVX2 optimized x86-64;
- Windows and Linux builds.

llama.cpp supports multiple CPU instruction paths and quantization formats, but binary compatibility and speed depend on the actual build flags and CPU. A native build may be faster but will not be portable to older CPUs. Maintain separate baseline and optimized artifacts rather than shipping a binary that assumes AVX2.

## Two-GB acceptance test

Measure on the actual target machine with one inference thread, 1,024 context, Q4 artifact and no GPU. Record:
- full CPU model and SIMD capabilities;
- whole-system RAM and peak process RSS;
- prompt processing speed and decode tokens/second separately;
- repeated-run median after warm-up;
- Persian/English human evaluation and tool-call correctness.

The target is at least 50 decode tokens/second on the named reference system. It is not a universal guarantee. If it misses the target, report the measured speed and optimize the next build; do not relabel prompt throughput as decode throughput.


## Reproducible benchmark command

On the reference system, run the same quantized artifact at least five times after warm-up:

```bash
python scripts/benchmark.py --model models/nova-edge-q4_0.gguf --threads 1 --context 1024 --tokens 128 --warmup 2 --runs 5
```

The script measures prompt prefill and decode separately. Report the median decode tokens/second; do not use prompt-processing speed or combined wall-clock throughput as the 50-token acceptance result. It also reports process peak RSS, but whole-system memory must be recorded separately.
