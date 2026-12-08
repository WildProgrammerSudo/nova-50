# Export NOVA checkpoints to GGUF

The custom NOVA transformer uses the Llama-compatible decoder layout (RMSNorm, RoPE, GQA and SwiGLU). The exporter maps its checkpoint tensor names into a Hugging Face `LlamaForCausalLM` directory:

```bash
pip install -r requirements-export.txt
python -m nova.export_hf --config configs/edge.yaml --checkpoint checkpoints/nova-edge-sft/last.pt --tokenizer artifacts/nova_edge.model --output artifacts/nova-edge-hf
```

Then, using a recent checkout of [llama.cpp](https://github.com/ggml-org/llama.cpp):

```bash
python convert_hf_to_gguf.py /path/to/nova-50/artifacts/nova-edge-hf --outfile nova-edge-f16.gguf --outtype f16
./build/bin/llama-quantize nova-edge-f16.gguf nova-edge-q4_0.gguf Q4_0
```

On Windows, use the corresponding `llama-quantize.exe`. Exact paths and supported options can vary by llama.cpp revision; check `--help` for the checked-out revision.

**Important:** tensor-name conversion is not proof of numerical equivalence. Before release, compare logits from the PyTorch NOVA model and the exported Hugging Face model on identical token IDs, then compare GGUF output. Validate tokenizer special-token IDs and generated text. Do not distribute a GGUF until these parity tests pass.
