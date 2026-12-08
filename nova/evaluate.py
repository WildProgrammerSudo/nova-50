"""Evaluate NOVA checkpoint loss/perplexity on held-out JSONL data."""
import argparse
import json
import math
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .config import ModelConfig
from .model import NOVA50
from .sft import ConversationDataset, collate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/edge.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data", required=True, help="Held-out JSONL with messages[] or text")
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-batches", type=int, default=0, help="0 evaluates the full dataset")
    args = parser.parse_args()

    import sentencepiece as spm
    cfg = ModelConfig.from_yaml(args.config)
    tokenizer = spm.SentencePieceProcessor(model_file=args.tokenizer)
    if tokenizer.get_piece_size() != cfg.vocab_size:
        raise ValueError("Tokenizer vocabulary does not match model config")
    dataset = ConversationDataset(args.data, tokenizer, cfg.max_seq_len)
    pad_id = tokenizer.pad_id()
    if pad_id < 0:
        raise ValueError("Tokenizer must define a PAD token")
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                        collate_fn=lambda rows: collate(rows, pad_id))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = NOVA50(cfg).to(device)
    payload = torch.load(args.checkpoint, map_location=device, weights_only=False)
    if payload.get("model_config") not in (None, vars(cfg)):
        raise ValueError("Checkpoint config does not match --config")
    model.load_state_dict(payload["model"])
    model.eval()

    weighted_loss = 0.0
    target_tokens = 0
    with torch.inference_mode():
        for index, (input_ids, labels) in enumerate(loader):
            if args.max_batches and index >= args.max_batches:
                break
            input_ids, labels = input_ids.to(device), labels.to(device)
            logits = model(input_ids)["logits"][:, :-1].contiguous()
            targets = labels[:, 1:].contiguous()
            valid = targets.ne(-100)
            count = int(valid.sum().item())
            if count == 0:
                continue
            loss_sum = torch.nn.functional.cross_entropy(
                logits.view(-1, logits.size(-1)), targets.view(-1),
                ignore_index=-100, reduction="sum",
            )
            weighted_loss += float(loss_sum.item())
            target_tokens += count

    if target_tokens == 0:
        raise ValueError("Evaluation set contains no scored target tokens")
    mean_loss = weighted_loss / target_tokens
    report = {
        "checkpoint": args.checkpoint,
        "examples": len(dataset),
        "scored_tokens": target_tokens,
        "mean_token_loss": mean_loss,
        "perplexity": math.exp(min(mean_loss, 80)),
        "language_breakdown": "not inferred; prepare separate Persian and English test files for separate scores",
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
