# Teacher distillation data

NOVA supports sequence-level distillation: use a teacher model to generate candidate answers, then train NOVA on the generated messages with assistant-only SFT. This avoids requiring the teacher and student to share token IDs.

First verify that the teacher's license, model terms, data provenance and distillation/redistribution conditions permit your intended use. Pin the exact model revision and keep a record in the dataset manifest. Human-review generated answers; teacher outputs can be wrong, biased or unsafe.

Install optional dependencies:

```bash
pip install -r requirements-teacher.txt
```

Create a prompt JSONL file, for example:

```json
{"prompt":"به فارسی توضیح بده چرا آسمان آبی است."}
{"messages":[{"role":"system","content":"Answer in English."},{"role":"user","content":"Explain what a hash table is."}]}
```

Generate teacher responses:

```bash
python scripts/distill_teacher.py --teacher-model YOUR-LICENSED-TEACHER --revision YOUR_PINNED_REVISION --input data/prompts.jsonl --output data/teacher_sft.jsonl --max-new-tokens 256
```

The output uses the same messages[] format as nova.sft. Combine it with human-authored and tool-use examples after deduplication and quality review. Do not assume that teacher-generated data automatically inherits an open license or that the teacher's model license allows weight redistribution.
