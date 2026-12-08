# NOVA synthetic dataset license and provenance

Copyright (c) 2026 NOVA contributors.

The three files in this directory — `bilingual_corpus.txt`, `sft_train.jsonl`, and `sft_eval.jsonl` — are original, manually authored synthetic text and examples created for the NOVA project. They are dedicated to the public domain under **CC0 1.0 Universal** (https://creativecommons.org/publicdomain/zero/1.0/), to the extent permitted by law. No third-party corpus, private conversation, personal record, or teacher-model output was intentionally copied into these files.

## Scope and limitations

- These examples are small starter data, not a comprehensive or representative Persian-English corpus.
- CC0 applies only to these authored dataset files. It does not change the license or terms of the NOVA source code, tokenizer, model weights, external datasets, or third-party tools.
- Do not assume that future distilled examples, teacher outputs, or merged datasets inherit this license. Review the teacher model's exact license and revision, source-data permissions, output terms, privacy risks, and redistribution rules before training or publishing derived artifacts.
- Synthetic text is not a guarantee that every phrase is free of accidental similarity to existing material. Review outputs and remove any sensitive or suspicious content before release.
- The evaluation set is intentionally separate from training. Keep it out of all training and distillation pipelines.

## Dataset contents

- `bilingual_corpus.txt`: one original Persian or English text sample per line, for tokenizer training and language-model pretraining.
- `sft_train.jsonl`: one JSON object per line with a `messages` array containing system, user, and assistant roles.
- `sft_eval.jsonl`: same schema, held out from training; use only for evaluation.

## Validation

Validate JSONL syntax, role order, non-empty content, duplicate examples, language balance, and line integrity before training. Record any later additions and their provenance in this file or a dataset manifest.
