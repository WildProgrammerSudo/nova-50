"""Assistant-only supervised fine-tuning for NOVA.

JSONL format:
{"messages":[{"role":"user","content":"..."},{"role":"assistant","content":"..."}]}

Legacy {"text":"..."} rows are accepted as full-token causal-LM examples for
continued pretraining, but are not assistant-only SFT examples.
"""
import argparse
import json
import os
import random
import tempfile
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader

from .config import ModelConfig
from .model import NOVA50


class ConversationDataset(Dataset):
    def __init__(self, path, tokenizer, seq_len):
        self.rows = []
        self.masked_rows = 0
        source = Path(path)
        if not source.is_file():
            raise FileNotFoundError(f"Training data not found: {source}")
        if seq_len < 2:
            raise ValueError("seq_len must be at least 2")

        eos_id = tokenizer.eos_id()
        with source.open(encoding="utf-8-sig") as handle:
            for line_no, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON on {source}:{line_no}: {exc}") from exc

                if isinstance(record, dict) and isinstance(record.get("messages"), list):
                    ids, labels = self._encode_messages(record["messages"], tokenizer, eos_id, source, line_no)
                    self.masked_rows += 1
                elif isinstance(record, dict) and isinstance(record.get("text"), str) and record["text"].strip():
                    ids = tokenizer.encode(record["text"], out_type=int)
                    labels = list(ids)
                else:
                    raise ValueError(
                        f"{source}:{line_no} must contain either non-empty 'text' or a 'messages' array"
                    )

                if len(ids) < 2 or not any(x != -100 for x in labels[1:]):
                    continue
                # Keep the rightmost context so a long example retains its answer.
                ids, labels = ids[-seq_len:], labels[-seq_len:]
                if len(ids) >= 2 and any(x != -100 for x in labels[1:]):
                    self.rows.append((ids, labels))

        if not self.rows:
            raise ValueError(f"No usable training examples found in {source}")

    @staticmethod
    def _encode_messages(messages, tokenizer, eos_id, source, line_no):
        if not messages:
            raise ValueError(f"{source}:{line_no} has an empty messages array")
        ids, labels = [], []
        saw_assistant = False
        for index, message in enumerate(messages):
            if not isinstance(message, dict):
                raise ValueError(f"{source}:{line_no} messages[{index}] must be an object")
            role = message.get("role")
            content = message.get("content")
            if role not in {"system", "user", "assistant", "tool"}:
                raise ValueError(f"{source}:{line_no} messages[{index}].role must be system, user, assistant or tool")
            if not isinstance(content, str) or not content.strip():
                raise ValueError(f"{source}:{line_no} messages[{index}].content must be a non-empty string")
            header = tokenizer.encode(f"{role.capitalize()}: ", out_type=int)
            body = tokenizer.encode(content, out_type=int)
            ids.extend(header)
            labels.extend([-100] * len(header))
            ids.extend(body)
            if role == "assistant":
                labels.extend(body)
                saw_assistant = True
                if eos_id >= 0:
                    ids.append(eos_id)
                    labels.append(eos_id)
            else:
                labels.extend([-100] * len(body))
            separator = tokenizer.encode("\n", out_type=int)
            ids.extend(separator)
            labels.extend([-100] * len(separator))
        if not saw_assistant:
            raise ValueError(f"{source}:{line_no} contains no assistant message")
        return ids, labels

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return self.rows[index]


def collate(batch, pad_id):
    width = max(len(ids) for ids, _ in batch)
    input_ids = torch.full((len(batch), width), pad_id, dtype=torch.long)
    labels = torch.full((len(batch), width), -100, dtype=torch.long)
    for row, (ids, targets) in enumerate(batch):
        input_ids[row, :len(ids)] = torch.tensor(ids, dtype=torch.long)
        labels[row, :len(targets)] = torch.tensor(targets, dtype=torch.long)
    return input_ids, labels


def save_checkpoint(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name, suffix=".tmp", dir=path.parent)
    os.close(fd)
    try:
        torch.save(payload, temporary)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def main():
    parser = argparse.ArgumentParser(description="Assistant-only SFT for NOVA")
    parser.add_argument("--config", default="configs/edge.yaml")
    parser.add_argument("--data", required=True, help="JSONL with messages[] or legacy text")
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--output", default="checkpoints/nova-edge-sft")
    parser.add_argument("--init-checkpoint", help="Optional pretrained NOVA checkpoint; loads model weights only")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-every", type=int, default=250)
    args = parser.parse_args()
    if min(args.steps, args.batch_size, args.save_every) < 1 or args.lr <= 0:
        parser.error("steps, batch-size and save-every must be positive; lr must be positive")

    import sentencepiece as spm
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    cfg = ModelConfig.from_yaml(args.config)
    tokenizer_path = Path(args.tokenizer)
    if not tokenizer_path.is_file():
        raise FileNotFoundError(f"Tokenizer not found: {tokenizer_path}")
    tokenizer = spm.SentencePieceProcessor(model_file=str(tokenizer_path))
    if tokenizer.get_piece_size() != cfg.vocab_size:
        raise ValueError(
            f"Tokenizer has {tokenizer.get_piece_size()} pieces but config vocab_size={cfg.vocab_size}"
        )
    pad_id = tokenizer.pad_id()
    if pad_id < 0:
        raise ValueError("Tokenizer must define a PAD token")

    dataset = ConversationDataset(args.data, tokenizer, cfg.max_seq_len)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True,
                        collate_fn=lambda rows: collate(rows, pad_id))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = NOVA50(cfg).to(device)
    if args.init_checkpoint:
        initial = Path(args.init_checkpoint)
        if not initial.is_file():
            raise FileNotFoundError(f"Initial checkpoint not found: {initial}")
        payload = torch.load(initial, map_location=device, weights_only=False)
        saved_cfg = payload.get("model_config")
        if saved_cfg is not None and saved_cfg != vars(cfg):
            raise ValueError("Initial checkpoint model_config does not match the selected config")
        model.load_state_dict(payload["model"])
        print(f"Initialized model weights from {initial}", flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    model.train()
    step = 0
    while step < args.steps:
        for input_ids, labels in loader:
            input_ids, labels = input_ids.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = model(input_ids, labels=labels)["loss"]
            if loss is None or not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite SFT loss at step {step + 1}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            step += 1
            if step == 1 or step % 10 == 0:
                print(f"step={step}/{args.steps} loss={loss.item():.4f}", flush=True)
            if step % args.save_every == 0 or step == args.steps:
                save_checkpoint(Path(args.output) / "last.pt", {
                    "step": step,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "model_config": vars(cfg),
                    "training_stage": "assistant_sft",
                    "tokenizer_path": str(tokenizer_path),
                })
                print(f"checkpoint saved at step {step}", flush=True)
            if step >= args.steps:
                break
    print(f"SFT finished: {step} optimizer steps", flush=True)


if __name__ == "__main__":
    main()
