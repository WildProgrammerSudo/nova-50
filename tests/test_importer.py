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
