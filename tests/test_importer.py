import json
import subprocess
import sys
from pathlib import Path


def test_importer_uses_parent_task_instruction(tmp_path):
    source = tmp_path / "source.jsonl"
    output = tmp_path / "out" / "data.jsonl"
    text_output = tmp_path / "out" / "data.txt"
    source.write_text(
        json.dumps({
            "id": "task-1",
            "name": "sample",
            "instruction": "به فارسی توضیح بده",
            "instances": [
                {"input": "شب چیست؟", "output": "بخشی از شبانه‌روز است."}
            ],
        }, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    subprocess.run([
        sys.executable, "scripts/import_persian_instruct.py",
        "--input", str(source),
        "--output", str(output),
        "--text-output", str(text_output),
    ], check=True)

    rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 1
    assert "به فارسی توضیح بده" in rows[0]["text"]
    assert "شب چیست؟" in rows[0]["text"]
    assert "بخشی از شبانه‌روز است." in rows[0]["text"]
    assert text_output.is_file()

def test_importer_can_emit_messages_for_assistant_sft(tmp_path):
    source = tmp_path / "source.jsonl"
    messages_output = tmp_path / "out" / "sft.jsonl"
    source.write_text(
        json.dumps({
            "instruction": "به فارسی توضیح بده",
            "instances": [{"input": "شب چیست؟", "output": "بخشی از شبانه‌روز است."}],
        }, ensure_ascii=False) + "\\n",
        encoding="utf-8",
    )
    subprocess.run([
        sys.executable, "scripts/import_persian_instruct.py",
        "--input", str(source),
        "--output", str(tmp_path / "out" / "raw.jsonl"),
        "--text-output", str(tmp_path / "out" / "raw.txt"),
        "--messages-output", str(messages_output),
    ], check=True)
    row = json.loads(messages_output.read_text(encoding="utf-8").strip())
    assert row["messages"][0]["role"] == "user"
    assert "شب چیست؟" in row["messages"][0]["content"]
    assert row["messages"][1] == {"role": "assistant", "content": "بخشی از شبانه‌روز است."}
