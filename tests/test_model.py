from nova.config import ModelConfig
from nova.model import NOVA50
import torch

def test_forward_shapes():
    cfg = ModelConfig(vocab_size=128, hidden_size=64, num_layers=2,
        num_attention_heads=4, num_kv_heads=2, intermediate_size=128, max_seq_len=32)
    model = NOVA50(cfg)
    ids = torch.randint(0, 128, (2, 8))
    out = model(ids, labels=ids)
    assert out["logits"].shape == (2, 8, 128)
    assert out["loss"].isfinite()
