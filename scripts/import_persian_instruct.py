"""Import Persian Instruct Dataset into NOVA's text-JSONL format.

The upstream repository does not declare an explicit dataset license in its README.
Verify permission for your intended use before training or redistributing derived weights.
"""
import argparse
import json
import urllib.request
from pathlib import Path

SOURCE = "https://raw.githubusercontent.com/mostafaamiri/Persian_instruct_dataset/main/persian_seed_tasks.jsonl"
REPOSITORY = "https://github.com/mostafaamiri/Persian_instruct_dataset"


def read_source(path):
    if path:
        raw = Path(path).read_text(encoding="utf-8-sig")
    else:
        with urllib.request.urlopen(SOURCE, timeout=60) as response:
            raw = response.read().decode("utf-8-sig")

    rows = []
    try:
        for line in raw.splitlines():
            if line.strip():
                rows.append(json.loads(line))
        if rows and all(isinstance(item, dict) for item in rows):
            return rows
    except json.JSONDecodeError:
        pass

    # Also accept a JSON array or a single JSON object.
    obj = json.loads(raw)
    return obj if isinstance(obj, list) else [obj]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", help="Optional local copy of persian_seed_tasks.jsonl")
    parser.add_argument("--output", default="data/processed/persian_instruct.jsonl")
    parser.add_argument("--text-output", default="data/processed/persian_instruct.txt")
    parser.add_argument("--messages-output", help="Optional assistant-only SFT JSONL output")
    parser.add_argument("--min-chars", type=int, default=2)
    args = parser.parse_args()

    if args.min_chars < 1:
        parser.error("--min-chars must be positive")

    tasks = read_source(args.input)
    seen = set()
    examples = []
    dropped = 0

    for task in tasks:
        if not isinstance(task, dict):
            dropped += 1
            continue

        instances = task.get("instances") or []
        # Accept a flat instruction/input/output object as well.
        if not instances and (task.get("instruction") or task.get("prompt")) and task.get("output"):
            instances = [task]

        for item in instances:
            if not isinstance(item, dict):
                dropped += 1
                continue

            # In the upstream seed-task format, instruction is commonly on
            # the parent task, while each instance only contains input/output.
            instruction = str(
                item.get("instruction") or item.get("prompt")
                or task.get("instruction") or task.get("prompt") or ""
            ).strip()
            extra = str(item.get("input") or item.get("context") or "").strip()
            answer = str(item.get("output") or item.get("response") or "").strip()

            if len(instruction) < args.min_chars or len(answer) < args.min_chars:
                dropped += 1
                continue

            prompt = instruction
            if extra:
                prompt += "\n\nاطلاعات تکمیلی:\n" + extra
            text = "User: " + prompt + "\nAssistant: " + answer
            key = " ".join(text.casefold().split())
            if key in seen:
                dropped += 1
                continue

            seen.add(key)
            examples.append({
                "text": text,
                "source": "Persian_instruct_dataset",
                "task_id": task.get("id"),
                "task_name": task.get("name"),
            })

    if not examples:
        raise ValueError(
            "Importer produced zero examples. The upstream schema may have changed; "
            "inspect the source JSON and verify task-level instruction and instance output fields."
        )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for example in examples:
            handle.write(json.dumps(example, ensure_ascii=False) + "\n")

    text_path = Path(args.text_output)
    text_path.parent.mkdir(parents=True, exist_ok=True)
    with text_path.open("w", encoding="utf-8") as handle:
        for example in examples:
            handle.write(example["text"].replace("\n", " ") + "\n")

    messages_path = None
    if args.messages_output:
        messages_path = Path(args.messages_output)
        messages_path.parent.mkdir(parents=True, exist_ok=True)
        with messages_path.open("w", encoding="utf-8") as handle:
            for example in examples:
                handle.write(json.dumps({
                    "messages": [
                        {"role": "user", "content": example["text"].split("\\nAssistant: ", 1)[0].removeprefix("User: ")},
                        {"role": "assistant", "content": example["text"].split("\\nAssistant: ", 1)[1]},
                    ],
                    "source": example["source"],
                    "task_id": example["task_id"],
                }, ensure_ascii=False) + "\\n")

    print(json.dumps({
        "source": REPOSITORY,
        "task_groups": len(tasks),
        "examples_written": len(examples),
        "dropped": dropped,
        "jsonl_output": str(output_path),
        "text_output": str(text_path),
        "messages_output": str(messages_path) if messages_path else None,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
