"""Compare native NOVA PyTorch logits with the Hugging Face export."""
import argparse
import json

import sentencepiece as spm
import torch
from transformers import AutoModelForCausalLM

from .config import ModelConfig
from .model import NOVA50


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/edge.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--hf-model", required=True)
    parser.add_argument("--text", default="User: سلام\nAssistant:")
    parser.add_argument("--atol", type=float, default=2e-3)
    args = parser.parse_args()

    cfg = ModelConfig.from_yaml(args.config)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if checkpoint.get("model_config") not in (None, vars(cfg)):
        raise ValueError("Checkpoint config does not match --config")
    native = NOVA50(cfg)
    native.load_state_dict(checkpoint["model"])
    native.eval()

    hf = AutoModelForCausalLM.from_pretrained(args.hf_model, torch_dtype=torch.float32)
    hf.eval()
    tokenizer = spm.SentencePieceProcessor(model_file=args.tokenizer)
    token_ids = tokenizer.encode(args.text, out_type=int)
    if not token_ids:
        raise ValueError("Parity prompt tokenized to an empty sequence")
    input_ids = torch.tensor([token_ids], dtype=torch.long)

    with torch.inference_mode():
        native_logits = native(input_ids)["logits"]
        hf_logits = hf(input_ids=input_ids).logits

    max_abs = float((native_logits - hf_logits).abs().max().item())
    mean_abs = float((native_logits - hf_logits).abs().mean().item())
    same_argmax = bool(torch.equal(native_logits.argmax(-1), hf_logits.argmax(-1)))
    report = {
        "max_absolute_logit_error": max_abs,
        "mean_absolute_logit_error": mean_abs,
        "argmax_tokens_match": same_argmax,
        "tolerance": args.atol,
        "passed": max_abs <= args.atol,
    }
    print(json.dumps(report, indent=2))
    if max_abs > args.atol:
        raise SystemExit("Export parity failed; do not quantize or publish this checkpoint.")


if __name__ == "__main__":
    main()
