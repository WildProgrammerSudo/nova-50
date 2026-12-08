# Evaluation

Never evaluate on training examples. Create separate held-out Persian and English JSONL files with the same format as SFT data. The evaluator reports assistant-target token loss and perplexity:

```bash
python -m nova.evaluate --config configs/edge.yaml --checkpoint checkpoints/nova-edge-sft/last.pt --data data/eval-fa.jsonl --tokenizer artifacts/nova_edge.model
python -m nova.evaluate --config configs/edge.yaml --checkpoint checkpoints/nova-edge-sft/last.pt --data data/eval-en.jsonl --tokenizer artifacts/nova_edge.model
```

Perplexity is useful for comparing checkpoints on the same tokenizer and test set, but it does not measure helpfulness, factuality, safety, tool selection or conversational quality. Add human review and task-specific tests before release.
