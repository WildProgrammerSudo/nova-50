# Persian Instruct Dataset integration

NOVA-50 imports the [Persian Instruct Dataset](https://github.com/mostafaamiri/Persian_instruct_dataset), described upstream as a University of Tehran NLP Lab semi-Alpaca Persian instruction-tuning collection. The upstream JSONL contains task groups with a task-level `instruction` and an `instances` array; individual instances commonly hold `input` and `output`. The importer supports both task-level and instance-level instruction fields.

## Important license note

The upstream README provides a citation but does not state an explicit dataset license. A third-party dataset directory also lists the license as unspecified. Therefore, this integration records the license as unresolved. Verify permission with the dataset maintainers or otherwise establish a valid basis for your intended use before training, commercial use, or redistributing derived weights. The corpus is downloaded at runtime and is not copied into this repository.

## Import

```bash
pip install -r requirements.txt
python scripts/import_persian_instruct.py --output data/processed/persian_instruct.jsonl --text-output data/processed/persian_instruct.txt --messages-output data/processed/persian_instruct_sft.jsonl
```

You can also pass a previously downloaded `persian_seed_tasks.jsonl` using `--input`. The importer flattens task instances into NOVA's `{"text": "..."}` JSONL format, combining instruction, optional extra input, and target answer. It also writes a plain-text file for SentencePiece tokenizer training. It removes exact duplicates and reports kept/dropped counts.

## Training use

This is Persian instruction data for the SFT stage, not a general pretraining corpus and not an English dataset. Mix it with a similarly curated English instruction set and a separate tool-calling dataset. Keep a held-out validation/test split; do not evaluate on examples seen during training. Review sample quality before large runs.

Train the tokenizer on the generated Persian text (for the final bilingual tokenizer, concatenate a licensed English corpus too):

```bash
python scripts/train_tokenizer.py --input data/processed/persian_instruct.txt --prefix artifacts/nova_tokenizer --vocab-size 32000
```

Example smoke run after tokenizer creation:

```bash
python -m nova.train --config configs/model.yaml --data data/processed/persian_instruct.jsonl --tokenizer artifacts/nova_tokenizer.model --output checkpoints/nova-50-persian-sft --steps 20 --batch-size 1
```

The current trainer is a basic causal-LM baseline; it does not yet implement assistant-only loss masking, packed sequences, or a full SFT evaluation harness.
