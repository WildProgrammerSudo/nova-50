from nova.config import ModelConfig
from nova.model import NOVA50


def test_edge_profile_is_cpu_sized():
    cfg = ModelConfig.from_yaml("configs/edge.yaml")
    assert cfg.vocab_size == 8192
    assert cfg.hidden_size == 384
    assert cfg.num_layers == 6
    assert cfg.max_seq_len == 1024
    assert cfg.hidden_size % cfg.num_attention_heads == 0

    model = NOVA50(cfg)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    assert parameter_count == 12_587_904
    assert parameter_count < 15_000_000
