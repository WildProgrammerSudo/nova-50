# NOVA Edge model card (experimental)

## Summary

NOVA Edge is an experimental compact, CPU-first, Persian/English conversational language model project. The repository currently contains a small decoder-only model implementation, training and assistant-SFT baselines, an OpenAI-compatible API adapter, tool-call JSON validation, evaluation helpers and an experimental Hugging Face/GGUF export path.

**There is no released, trained NOVA Edge checkpoint in this repository.** The current Colab notebook requires user-supplied datasets. The 50 tokens/second and 2 GB RAM goals have not been demonstrated on reference hardware.

## Intended use

- Research into compact local language models.
- Testing Persian/English tokenization, assistant-only SFT and CPU quantization.
- Local experimentation with an OpenAI-compatible API and client-mediated function calling.

Not currently suitable for production, medical/legal/financial decision-making, autonomous actions, or use where factual reliability is required.

## Architecture

Experimental edge profile (configs/edge.yaml):
- 8,192-token vocabulary (must match the tokenizer actually trained);
- hidden size 384, 6 decoder layers, 6 query heads, 2 KV heads;
- SwiGLU intermediate size 1,024;
- RMSNorm, RoPE, tied token embeddings;
- 1,024-token maximum context;
- 12,587,904 parameters in the current implementation.

The architecture and parameter count do not imply language capability. A model of this size has a very limited capacity compared with modern general-purpose LLMs.

## Data

No training dataset is bundled. Users must provide legally usable bilingual pretraining text, assistant conversations and held-out evaluation sets. The previously referenced Persian Instruct dataset has unresolved licensing in its upstream repository; do not assume training or redistribution permission.

Record source, exact revision, license, acquisition date, language balance, preprocessing, deduplication, personal-data review and redistribution restrictions for every corpus and teacher model.

## Evaluation

No benchmark scores are published because no final trained artifact has been evaluated. Before release, report:
- separate Persian and English held-out results;
- human-rated helpfulness, coherence, factuality and refusal behavior;
- tool-call selection, JSON Schema validity and tool-result continuation;
- model/PyTorch/HF/GGUF numerical parity;
- decode tokens/second and prompt processing speed separately;
- process RSS and whole-system memory on named reference devices;
- Windows/Linux compatibility across baseline x86-64 and AVX2 tiers.

## Limitations and risks

- Very small parameter count limits world knowledge, reasoning and language fluency.
- A small vocabulary increases token count and may harm Persian/English text efficiency.
- Synthetic teacher data may reproduce teacher errors, biases or style; check the teacher's license and distillation terms.
- Tool-call JSON is model-generated and untrusted. Validate schemas and permissions, and execute tools only in a controlled host application.
- Quantization can reduce quality; test each artifact.
- 50 tokens/second on one-core Intel hardware is an unverified acceptance target, not a guarantee.
- "Runs on 99% of computers" and "first model" are not verified claims.

## Release status

Experimental development only. Do not call it production-ready or distribute a model artifact as a capable assistant until the release gates in docs/EDGE_DESIGN.md, docs/DEPLOYMENT.md and docs/EVALUATION.md are met.
