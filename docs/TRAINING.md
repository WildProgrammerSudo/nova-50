# Training baseline

## Input contract

The trainer consumes UTF-8 JSONL. Every non-empty line must be a JSON object with a non-empty string field named `text`. The Persian importer produces `data/processed/persian_instruct.jsonl`; custom corpora can be normalized with `scripts/prepare_data.py`.

## Recommended order

1. Confirm the license and provenance of every training source.
2. Build a tokenizer from balanced, legally usable Persian and English text.
3. Validate the JSONL file and inspect representative examples.
4. Run a tiny smoke test (for example 20 optimizer steps).
5. Scale training only after confirming loss decreases and checkpoints can be resumed.
6. Evaluate Persian and English separately, including instruction following, factuality, code-switching and tool-call validity.
7. Export to a supported architecture and validate GGUF output against the original model.

## Trainer features

The baseline trainer provides:
- JSONL schema and file-path validation with line-numbered errors;
- causal next-token loss;
- right padding with ignored padding labels;
- optional gradient accumulation;
- linear learning-rate warmup and decay;
- gradient clipping;
- atomic periodic and final checkpoints;
- model, optimizer, scheduler and random-number-generator state;
- resume to a requested total optimizer-step count.

Run a smoke test:

```bash
python scripts/import_persian_instruct.py
python scripts/train_tokenizer.py --input data/processed/persian_instruct.txt --prefix artifacts/nova_tokenizer --vocab-size 32000
python -m nova.train --config configs/model.yaml --data data/processed/persian_instruct.jsonl --tokenizer artifacts/nova_tokenizer.model --output checkpoints/nova-50 --steps 20 --batch-size 1 --warmup-steps 2
```

Resume an existing run:

```bash
python -m nova.train --config configs/model.yaml --data data/processed/persian_instruct.jsonl --tokenizer artifacts/nova_tokenizer.model --output checkpoints/nova-50 --resume checkpoints/nova-50/last.pt --steps 100
```

## Known limitations

This is still an experimental baseline, not a complete large-scale pretraining or SFT system. It does not yet implement assistant-only loss masking, packed multi-example sequences, a validation loop, distributed training, preference optimization, or a full bilingual/tool-calling evaluation harness. The Persian instruction corpus is not a substitute for an English corpus or a general pretraining corpus. The upstream Persian dataset license is unresolved; verify permission before training or redistributing derived weights.
