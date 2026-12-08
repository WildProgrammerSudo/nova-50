import json
import pytest
import torch

from nova.train import TextDataset, collate, build_scheduler


class FakeTokenizer:
    def encode(self, text, out_type=int):
        return list(range(1, len(text) + 1))


def test_dataset_keeps_final_partial_chunk(tmp_path):
    source = tmp_path / "train.jsonl"
    source.write_text(json.dumps({"text": "abcdefghij"}) + "\n", encoding="utf-8")
    dataset = TextDataset(source, FakeTokenizer(), seq_len=4)
    assert dataset.rows == [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10]]


def test_dataset_reports_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="Training data not found"):
        TextDataset(tmp_path / "missing.jsonl", FakeTokenizer(), seq_len=8)


def test_dataset_reports_bad_json_line(tmp_path):
    source = tmp_path / "bad.jsonl"
    source.write_text("{not-json}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid JSON"):
        TextDataset(source, FakeTokenizer(), seq_len=8)


def test_collate_masks_padding_labels():
    inputs, labels = collate([[1, 2, 3], [4, 5]], pad_id=0)
    assert inputs.tolist() == [[1, 2, 3], [4, 5, 0]]
    assert labels.tolist() == [[1, 2, 3], [4, 5, -100]]


def test_scheduler_warmup_and_decay():
    parameter = torch.nn.Parameter(torch.tensor(1.0))
    optimizer = torch.optim.SGD([parameter], lr=0.1)
    scheduler = build_scheduler(optimizer, total_steps=4, warmup_steps=2)
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.05)
    scheduler.step()
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.1)
    scheduler.step()
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.1)
    scheduler.step()
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.05)
    scheduler.step()
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.0)
