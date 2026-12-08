"""Small, resumable causal-LM training baseline for NOVA-50."""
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


class TextDataset(Dataset):
    """Read JSONL records with a non-empty text field and tokenize them."""
    def __init__(self, path, tokenizer, seq_len):
        self.rows = []
        source = Path(path)
        if not source.is_file():
            raise FileNotFoundError(
                f"Training data not found: {source}. Create it or pass the "
                "correct --data path (the Persian importer writes "
                "data/processed/persian_instruct.jsonl)."
            )
        if seq_len < 2:
            raise ValueError("seq_len must be at least 2")

        with source.open(encoding="utf-8-sig") as handle:
            for line_no, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON on {source}:{line_no}: {exc}") from exc
                text = record.get("text") if isinstance(record, dict) else None
                if not isinstance(text, str) or not text.strip():
                    raise ValueError(
                        f"{source}:{line_no} must be a JSON object with a non-empty string 'text' field"
                    )
                token_ids = tokenizer.encode(text, out_type=int)
                if len(token_ids) < 2:
                    continue
                # Keep the final partial window too; only discard a one-token tail.
                for start in range(0, len(token_ids), seq_len):
                    chunk = token_ids[start:start + seq_len]
                    if len(chunk) >= 2:
                        self.rows.append(chunk)

        if not self.rows:
            raise ValueError(
                f"No usable token sequences found in {source}. Check the JSONL "
                "content and tokenizer vocabulary."
            )

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return self.rows[index]


def collate(batch, pad_id=0):
    width = max(map(len, batch))
    input_ids = torch.full((len(batch), width), pad_id, dtype=torch.long)
    labels = torch.full((len(batch), width), -100, dtype=torch.long)
    for index, row in enumerate(batch):
        values = torch.tensor(row, dtype=torch.long)
        input_ids[index, :len(row)] = values
        labels[index, :len(row)] = values
    return input_ids, labels


def build_scheduler(optimizer, total_steps, warmup_steps):
    """Linear warmup followed by linear decay."""
    total_steps = max(1, int(total_steps))
    warmup_steps = max(0, min(int(warmup_steps), total_steps))

    def scale(current_step):
        if warmup_steps and current_step < warmup_steps:
            return float(current_step + 1) / float(warmup_steps)
        decay_steps = max(1, total_steps - warmup_steps)
        return max(0.0, float(total_steps - current_step) / float(decay_steps))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, scale)


def sync_optimizer_lrs(optimizer, scheduler):
    """Recompute the current LR from the active schedule after checkpoint restore.

    This matters when resuming a checkpoint with a different total-step target:
    the saved optimizer LR may be zero (the old run's final step), while the
    new schedule expects a non-zero LR at the restored step.
    """
    for index, group in enumerate(optimizer.param_groups):
        lr_function = scheduler.lr_lambdas[index]
        if lr_function is not None:
            group["lr"] = scheduler.base_lrs[index] * lr_function(scheduler.last_epoch)


def save_checkpoint(path, payload):
    """Write checkpoints atomically so an interrupted save does not corrupt them."""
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
    parser = argparse.ArgumentParser(description="Train the NOVA-50 causal language model")
    parser.add_argument("--config", default="configs/model.yaml")
    parser.add_argument("--data", required=True, help="JSONL file; each line must contain a text field")
    parser.add_argument("--tokenizer", required=True, help="SentencePiece .model file")
    parser.add_argument("--output", default="checkpoints/nova-50")
    parser.add_argument("--steps", type=int, default=1000, help="Total optimizer steps, including resumed steps")
    parser.add_argument("--resume", help="Checkpoint file to resume from (for example output/last.pt)")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.steps < 1 or args.batch_size < 1 or args.gradient_accumulation_steps < 1:
        parser.error("--steps, --batch-size and --gradient-accumulation-steps must be positive")
    if args.save_every < 1 or args.log_every < 1:
        parser.error("--save-every and --log-every must be positive")

    import sentencepiece as spm

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    cfg = ModelConfig.from_yaml(args.config)
    tokenizer_path = Path(args.tokenizer)
    if not tokenizer_path.is_file():
        raise FileNotFoundError(
            f"Tokenizer model not found: {tokenizer_path}. Run scripts/train_tokenizer.py first."
        )
    tokenizer = spm.SentencePieceProcessor(model_file=str(tokenizer_path))
    dataset = TextDataset(args.data, tokenizer, cfg.max_seq_len)
    pad_id = tokenizer.pad_id()
    if pad_id < 0:
        pad_id = 0

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=lambda rows: collate(rows, pad_id),
        pin_memory=(device.type == "cuda"),
    )

    model = NOVA50(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.1)
    scheduler = build_scheduler(optimizer, args.steps, args.warmup_steps)
    step = 0

    if args.resume:
        checkpoint_path = Path(args.resume)
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"Resume checkpoint not found: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        step = int(checkpoint.get("step", 0))
        if "scheduler" in checkpoint:
            scheduler.load_state_dict(checkpoint["scheduler"])
        sync_optimizer_lrs(optimizer, scheduler)
        if "python_rng" in checkpoint:
            random.setstate(checkpoint["python_rng"])
        if "torch_rng" in checkpoint:
            torch.set_rng_state(checkpoint["torch_rng"].cpu())
        if torch.cuda.is_available() and checkpoint.get("cuda_rng") is not None:
            torch.cuda.set_rng_state_all([state.cpu() for state in checkpoint["cuda_rng"]])

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    if step >= args.steps:
        print(f"Checkpoint already reached step {step}; requested total is {args.steps}. Nothing to do.")
        return

    model.train()
    optimizer.zero_grad(set_to_none=True)
    while step < args.steps:
        micro_batches = 0
        for batch_index, (input_ids, labels) in enumerate(loader):
            input_ids = input_ids.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            loss = model(input_ids, labels=labels)["loss"]
            if loss is None or not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite training loss at optimizer step {step + 1}")
            (loss / args.gradient_accumulation_steps).backward()
            micro_batches += 1

            is_accumulation_boundary = micro_batches % args.gradient_accumulation_steps == 0
            is_last_batch = batch_index == len(loader) - 1
            if not (is_accumulation_boundary or is_last_batch):
                continue

            # Correctly scale a short final accumulation group.
            remainder = micro_batches % args.gradient_accumulation_steps
            if is_last_batch and remainder:
                correction = args.gradient_accumulation_steps / remainder
                for parameter in model.parameters():
                    if parameter.grad is not None:
                        parameter.grad.mul_(correction)

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1

            if step % args.log_every == 0 or step == 1:
                print(
                    f"step={step}/{args.steps} loss={loss.item():.4f} "
                    f"lr={scheduler.get_last_lr()[0]:.3e}",
                    flush=True,
                )

            if step % args.save_every == 0 or step == args.steps:
                payload = {
                    "step": step,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "python_rng": random.getstate(),
                    "torch_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                    "model_config": vars(cfg),
                }
                save_checkpoint(output_dir / "last.pt", payload)
                save_checkpoint(output_dir / f"step-{step}.pt", payload)
                print(f"checkpoint saved: {output_dir / 'last.pt'}", flush=True)

            if step >= args.steps:
                break

    print(f"Training finished at optimizer step {step}.", flush=True)


if __name__ == "__main__":
    main()
