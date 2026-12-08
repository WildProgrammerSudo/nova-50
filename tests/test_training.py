import json
import pytest
import torch

from nova.train import TextDataset, collate, build_scheduler, sync_optimizer_lrs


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
    for expected in [0.1, 0.1, 0.05, 0.0]:
        optimizer.step()
        scheduler.step()
        assert optimizer.param_groups[0]["lr"] == pytest.approx(expected)

def test_resume_recomputes_lr_for_new_total_steps():
    parameter = torch.nn.Parameter(torch.tensor(1.0))
    optimizer = torch.optim.SGD([parameter], lr=0.1)
    old_scheduler = build_scheduler(optimizer, total_steps=2, warmup_steps=0)
    for _ in range(2):
        optimizer.step()
        old_scheduler.step()
    old_optimizer_state = optimizer.state_dict()
    old_scheduler_state = old_scheduler.state_dict()
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.0)

    new_optimizer = torch.optim.SGD([parameter], lr=0.1)
    new_scheduler = build_scheduler(new_optimizer, total_steps=4, warmup_steps=0)
    new_optimizer.load_state_dict(old_optimizer_state)
    new_scheduler.load_state_dict(old_scheduler_state)
    sync_optimizer_lrs(new_optimizer, new_scheduler)
    assert new_optimizer.param_groups[0]["lr"] == pytest.approx(0.05)
