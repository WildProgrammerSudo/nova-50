# Training baseline

1. Build a tokenizer on legally usable, balanced Persian/English text.
2. Prepare JSONL with one object per line and a `text` field.
3. Run a tiny smoke test before scaling.
4. Save full checkpoints and verify resume from a saved step.
5. Evaluate Persian and English separately, including instruction following, factuality, code-switching and tool-call validity.
6. Export to a supported architecture and validate GGUF output against the original model.

The current trainer is a minimal experimental baseline. It is not yet a distributed trainer, instruction-tuning pipeline, preference optimizer or validated distillation pipeline.
