# NOVA Edge SFT data format

Assistant-only supervised fine-tuning accepts one JSON object per line:

```json
{"messages":[{"role":"system","content":"Answer naturally."},{"role":"user","content":"سلام"},{"role":"assistant","content":"سلام! چطور می‌توانم کمک کنم؟"}]}
```

Only assistant message content and its EOS token contribute to the loss. System/user headers and bodies are masked with -100. The legacy `{"text":"..."}` format remains supported for continued causal-LM training and applies loss to all tokens; it is not a substitute for assistant SFT.

Train after creating a tokenizer whose vocabulary size exactly matches `configs/edge.yaml`:

```bash
python -m nova.sft --config configs/edge.yaml --data data/sft.jsonl --tokenizer artifacts/nova_edge.model --output checkpoints/nova-edge-sft --steps 1000 --batch-size 4
```

This trainer is an initial SFT baseline. It does not yet implement validation-based early stopping, packed sequences, optimizer resume, distributed training, preference optimization, or tool-use curriculum. Keep a held-out test split and report Persian and English quality separately. Never train on a corpus whose license/terms are unresolved.
