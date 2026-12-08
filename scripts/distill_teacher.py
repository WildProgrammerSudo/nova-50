"""Generate sequence-level bilingual distillation data from a licensed HF teacher.

Input JSONL rows may contain:
  {"prompt": "..."}
or
  {"messages": [{"role":"system|user","content":"..."}]}

Output rows use the NOVA SFT messages[] format. Use only a teacher whose
license and terms explicitly permit your intended distillation and use.
"""
import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--teacher-model", required=True, help="HF model ID or local path")
    parser.add_argument("--input", required=True, help="JSONL prompts")
    parser.add_argument("--output", required=True, help="Output NOVA SFT JSONL")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--revision", default=None, help="Pinned teacher revision/commit")
    args = parser.parse_args()
    if args.max_new_tokens < 1 or args.limit < 0 or args.temperature < 0 or not 0 < args.top_p <= 1:
        parser.error("invalid generation limits")

    source = Path(args.input)
    if not source.is_file():
        raise FileNotFoundError(source)

    tokenizer = AutoTokenizer.from_pretrained(args.teacher_model, revision=args.revision, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        args.teacher_model,
        revision=args.revision,
        torch_dtype="auto",
        device_map="auto",
        trust_remote_code=False,
    )
    model.eval()
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with source.open(encoding="utf-8-sig") as inp, output_path.open("w", encoding="utf-8") as out:
        for line_no, line in enumerate(inp, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if isinstance(row.get("messages"), list):
                messages = row["messages"]
                if not messages or any(not isinstance(m, dict) or m.get("role") not in {"system", "user"} or not isinstance(m.get("content"), str) or not m["content"].strip() for m in messages):
                    raise ValueError(f"{source}:{line_no} messages must contain only system/user prompts")
            elif isinstance(row.get("prompt"), str) and row["prompt"].strip():
                messages = [{"role": "user", "content": row["prompt"]}]
            else:
                raise ValueError(f"{source}:{line_no} requires prompt or messages[]")

            if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
                prompt_text = tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
            else:
                prompt_text = "".join(f"{m['role'].capitalize()}: {m['content']}\n" for m in messages)
                prompt_text += "Assistant:"

            inputs = tokenizer(prompt_text, return_tensors="pt")
            inputs = {key: value.to(model.device) for key, value in inputs.items()}
            generation = {
                "max_new_tokens": args.max_new_tokens,
                "do_sample": args.temperature > 0,
                "top_p": args.top_p,
                "pad_token_id": tokenizer.pad_token_id,
                "eos_token_id": tokenizer.eos_token_id,
            }
            if args.temperature > 0:
                generation["temperature"] = args.temperature
            with torch.inference_mode():
                result = model.generate(**inputs, **generation)
            new_tokens = result[0, inputs["input_ids"].shape[1]:]
            answer = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
            if not answer:
                continue
            record = {"messages": messages + [{"role": "assistant", "content": answer}]}
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            written += 1
            if written and written % 100 == 0:
                print(f"generated {written} examples", flush=True)
            if args.limit and written >= args.limit:
                break

    if written == 0:
        raise ValueError("No teacher responses were generated")
    print(f"Wrote {written} SFT examples to {output_path}")


if __name__ == "__main__":
    main()
