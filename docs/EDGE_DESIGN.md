# NOVA Edge: low-resource design and acceptance plan

## Product objective

Build a useful, local-first Persian/English assistant that can run on a broad range of ordinary computers, including CPU-only machines with 2 GB system RAM and one or two older Intel CPU cores.

The project aspiration is broad compatibility, not a verified claim that it runs on "99% of computers". That percentage requires a defined device population and representative hardware testing. No universal speed promise is made: the 50 generated tokens/second target must be measured on each declared reference CPU.

## Why the current NOVA-50 is not the production model

The current 512-hidden, 10-layer, 32k-vocabulary PyTorch model is a research baseline. It has no trained checkpoint, and its 20-step Colab run is only a smoke test. Its current training data path does not yet provide a complete bilingual pretraining + assistant SFT + tool-use curriculum. Its Python implementation is not the final low-RAM inference engine.

Do not publish its current output as a capable assistant, and do not interpret a successful checkpoint load as evidence of language quality.

## Edge profile (experimental)

The new configs/edge.yaml is a smaller experimental profile intended for architecture and throughput experiments:

- 384 hidden dimensions, 6 decoder blocks, 6 query heads and 2 KV heads;
- SwiGLU feed-forward width 1024;
- tied token embeddings and an 8,192-token vocabulary;
- 1,024-token context window;
- CPU-first export and inference, with 4-bit quantization as the first deployment experiment.

The configuration is deliberately an experiment, not a quality claim. Run python -m nova.count_params --config configs/edge.yaml to get the exact parameter count from the implementation. The small vocabulary reduces the output projection cost and memory footprint, but increases the number of tokens needed for the same text and can hurt language coverage. The tokenizer must be trained on balanced, licensed Persian and English data with byte fallback; validate Persian orthography, Arabic/Persian character variants, punctuation, digits, URLs, code and mixed-language text before accepting it.

## Training curriculum

A tiny model trained only on instruction examples from random initialization will not become a strong conversational model. The intended curriculum is:

1. **Tokenizer and data audit:** balanced Persian/English text, deduplication, quality filters, contamination checks, documented licenses and source manifests. Keep all raw corpora out of Git.
2. **Teacher selection:** choose a multilingual teacher only after checking its model license, training-data terms, distillation permissions and redistribution conditions. Record the exact model revision and terms.
3. **Distillation/pretraining:** train on high-quality bilingual teacher-generated targets and/or legally usable text. Use a held-out validation set and track perplexity separately for Persian and English.
4. **Assistant SFT:** use structured system/user/assistant examples and compute loss on assistant targets only. Include multi-turn conversations, code-switching, refusal/safety examples and concise/long answer variation.
5. **Tool-use SFT:** teach a strict, versioned tool-call format with many positive and negative examples, multiple tool calls, malformed arguments and tool-result continuation. Validate exact tool selection and JSON Schema compliance.
6. **Preference/quality pass:** use human-reviewed evaluation and targeted correction data. Do not optimize only for benchmark scores or synthetic teacher style.
7. **Quantization-aware validation:** compare FP16/BF16 teacher/student checkpoints against Q8, Q5 and Q4 deployment variants. Measure language quality loss, not only file size.

The Persian Instruct Dataset currently referenced by this repository has no explicit license in its upstream README. Treat its use and derived weights as unresolved until permission is verified. It is not an English pretraining corpus.

## Runtime architecture

Keep model weights separate from product capabilities:

- **Inference engine:** a small GGUF model served by llama.cpp/llama-cpp-python for the first CPU deployment; evaluate a native minimal runtime only if it materially improves compatibility or memory.
- **API:** OpenAI-compatible chat/completions, deterministic error responses, bounded context, cancellation, SSE streaming and request limits.
- **Tool runtime:** schema validation, explicit tool execution boundary, tool-result continuation and audit-friendly logs. The model proposes calls; the host application executes them.
- **Memory:** optional SQLite conversation store with explicit retention limits. Memory must not be baked into model weights.
- **Fallback:** when the model or runtime is unavailable, return a clear error; never fabricate an assistant response.

## Performance acceptance

The 50 tokens/second target is an acceptance test, not a guarantee. Benchmark the actual quantized artifact on a declared reference machine. Report:

- exact CPU model, architecture, core/thread count and SIMD flags (AVX2/AVX/VNNI/NEON);
- OS/kernel, compiler, llama.cpp revision/build flags and quantization;
- context size, prompt length, generated token count, warm-up and repeated-run median;
- decode tokens/second separately from prompt processing;
- peak resident memory of the inference process and whole-system free RAM;
- Persian and English quality results from a held-out set.

Required reference matrix: one-core old Intel without AVX2, one-core Intel with AVX2, two-core Intel with AVX2, and a representative AMD CPU. Include Windows and Linux smoke tests. Do not extrapolate results from one CPU to all computers.

Initial gates:
- 2 GB total system RAM, CPU-only, no swap dependence during the benchmark;
- peak process memory and system memory headroom recorded;
- decode >= 50 tokens/second on the explicitly named reference CPU(s);
- no output corruption or repetition in the bilingual evaluation;
- acceptable human-rated Persian and English answers;
- tool-call exact-match and JSON Schema tests pass;
- API streaming and cancellation tests pass.

If a one-core legacy CPU cannot meet 50 tokens/second, publish the measured speed and a compatibility/performance tier rather than silently weakening the test.

## Release gates

A release is not production-ready until all are true:

- a trained checkpoint with documented data and model provenance exists;
- evaluation results are reproducible and independently inspectable;
- quantized artifact loads on the supported OS/CPU matrix;
- memory and speed targets are measured on actual reference hardware;
- API, tool execution, malformed requests, context overflow and concurrent-request behavior are tested;
- model card, limitations, license and security guidance are published.

## Claims and naming

NOVA may aim to be unusually accessible and lightweight. Do not claim first in the world, runs on 99% of computers, human-level quality, or guaranteed 50 tokens/second until those claims have a defensible test methodology and evidence.
