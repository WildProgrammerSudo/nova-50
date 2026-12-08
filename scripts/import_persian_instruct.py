"""Import the public Persian Instruct Dataset into NOVA's text-JSONL format.

The upstream repository does not declare an explicit dataset license in its README.
This script preserves source attribution and records that license status; verify
permission for your intended use before training or redistributing derived weights.
"""
import argparse, json, urllib.request
from pathlib import Path

SOURCE = "https://raw.githubusercontent.com/mostafaamiri/Persian_instruct_dataset/main/persian_seed_tasks.jsonl"
REPOSITORY = "https://github.com/mostafaamiri/Persian_instruct_dataset"

def read_source(path):
    if path:
        raw = Path(path).read_text(encoding="utf-8-sig")
    else:
        with urllib.request.urlopen(SOURCE, timeout=60) as response:
            raw = response.read().decode("utf-8-sig")
    # Upstream JSONL: one seed-task object per line, each with an instances array.
    rows = []
    try:
        for line in raw.splitlines():
            if line.strip():
                rows.append(json.loads(line))
        if rows and all(isinstance(x, dict) for x in rows):
            return rows
    except json.JSONDecodeError:
        pass
    # Fallback for the repository's JSON array variant.
    obj = json.loads(raw)
    return obj if isinstance(obj, list) else [obj]

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", help="Optional local copy of persian_seed_tasks.jsonl")
    p.add_argument("--output", default="data/processed/persian_instruct.jsonl")
    p.add_argument("--text-output", default="data/processed/persian_instruct.txt")\n    p.add_argument("--text-output", default="data/processed/persian_instruct.txt")
    p.add_argument("--min-chars", type=int, default=2)
    args = p.parse_args()
    tasks = read_source(args.input)
    seen, examples, dropped = set(), [], 0
    for task in tasks:
        if not isinstance(task, dict):
            continue
        instances = task.get("instances", [])
        # Also accept a flat instruction/input/output record.
        if not instances and task.get("instruction") and task.get("output"):
            instances = [task]
        for item in instances:
            if not isinstance(item, dict):
                dropped += 1
                continue
            instruction = str(item.get("instruction") or "").strip()
            extra = str(item.get("input") or "").strip()
            answer = str(item.get("output") or "").strip()
            if len(instruction) < args.min_chars or len(answer) < args.min_chars:
                dropped += 1
                continue
            prompt = instruction + (("\n\nاطلاعات تکمیلی:\n" + extra) if extra else "")
            text = "User: " + prompt + "\nAssistant: " + answer
            key = text.casefold()
            if key in seen:
                dropped += 1
                continue
            seen.add(key)
            examples.append({"text": text, "source": "Persian_instruct_dataset",
                             "task_id": task.get("id"), "task_name": task.get("name")})
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for row in examples:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    text_out = Path(args.text_output)
    text_out.parent.mkdir(parents=True, exist_ok=True)
    with text_out.open("w", encoding="utf-8") as f:
        for row in examples:
            f.write(row["text"].replace("\n", " ") + "\n")
    print(json.dumps({"source": REPOSITORY, "task_groups": len(tasks),
                      "examples_written": len(examples), "dropped": dropped,
                      "output": str(out)}, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
