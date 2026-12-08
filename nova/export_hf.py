"""Export a NOVA checkpoint into a Hugging Face Llama-compatible directory.

Install optional dependencies first:
  pip install -r requirements-export.txt

Then convert the output directory to GGUF using the matching llama.cpp
convert_hf_to_gguf.py script and quantize it with llama-quantize.
"""
import argparse
from pathlib import Path

import torch
import yaml
from transformers import LlamaConfig, LlamaForCausalLM, LlamaTokenizer


def map_state_dict(state):
    mapped = {
        "model.embed_tokens.weight": state["embed_tokens.weight"],
        "model.norm.weight": state["norm.weight"],
        "lm_head.weight": state["lm_head.weight"],
    }
    for index in range(len([key for key in state if key.startswith("layers.") and key.endswith(".attn_norm.weight")])):
        source = f"layers.{index}."
        target = f"model.layers.{index}."
        pairs = {
            "attn_norm.weight": "input_layernorm.weight",
            "ffn_norm.weight": "post_attention_layernorm.weight",
            "attn.q_proj.weight": "self_attn.q_proj.weight",
            "attn.k_proj.weight": "self_attn.k_proj.weight",
            "attn.v_proj.weight": "self_attn.v_proj.weight",
            "attn.o_proj.weight": "self_attn.o_proj.weight",
            "mlp.gate.weight": "mlp.gate_proj.weight",
            "mlp.up.weight": "mlp.up_proj.weight",
            "mlp.down.weight": "mlp.down_proj.weight",
        }
        for old_name, new_name in pairs.items():
            key = source + old_name
            if key not in state:
                raise KeyError(f"Missing checkpoint tensor: {key}")
            mapped[target + new_name] = state[key]
    return mapped


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/edge.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--tokenizer", required=True, help="SentencePiece .model file")
    parser.add_argument("--output", default="artifacts/nova-edge-hf")
    args = parser.parse_args()

    config_data = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))["model"]
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    saved_config = checkpoint.get("model_config")
    if saved_config is not None and saved_config != config_data:
        raise ValueError("Checkpoint model_config does not match --config")
    state = checkpoint["model"]

    hf_config = LlamaConfig(
        vocab_size=config_data["vocab_size"],
        hidden_size=config_data["hidden_size"],
        intermediate_size=config_data["intermediate_size"],
        num_hidden_layers=config_data["num_layers"],
        num_attention_heads=config_data["num_attention_heads"],
        num_key_value_heads=config_data["num_kv_heads"],
        max_position_embeddings=config_data["max_seq_len"],
        rms_norm_eps=config_data["rms_norm_eps"],
        rope_theta=config_data["rope_theta"],
        tie_word_embeddings=config_data["tie_embeddings"],
        attention_bias=False,
        mlp_bias=False,
        bos_token_id=config_data["bos_token_id"],
        eos_token_id=config_data["eos_token_id"],
        pad_token_id=0,
    )
    model = LlamaForCausalLM(hf_config)
    model.load_state_dict(map_state_dict(state), strict=True)
    model.eval()

    tokenizer_path = Path(args.tokenizer)
    if not tokenizer_path.is_file():
        raise FileNotFoundError(tokenizer_path)
    tokenizer = LlamaTokenizer(
        vocab_file=str(tokenizer_path),
        bos_token="<s>",
        eos_token="</s>",
        unk_token="<unk>",
        pad_token="<pad>",
        legacy=False,
        add_bos_token=False,
    )
    if len(tokenizer) != config_data["vocab_size"]:
        raise ValueError(f"Tokenizer has {len(tokenizer)} tokens; config expects {config_data['vocab_size']}")

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output, safe_serialization=True)
    tokenizer.save_pretrained(output)
    print(f"Exported Hugging Face Llama-compatible model to {output}")
    print("Next: use llama.cpp convert_hf_to_gguf.py, then llama-quantize (Q4_K_M or Q4_0).")


if __name__ == "__main__":
    main()
