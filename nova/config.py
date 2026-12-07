from dataclasses import dataclass
from pathlib import Path
import yaml

@dataclass
class ModelConfig:
    vocab_size: int = 32000
    hidden_size: int = 512
    num_layers: int = 10
    num_attention_heads: int = 8
    num_kv_heads: int = 2
    intermediate_size: int = 1408
    max_seq_len: int = 2048
    rope_theta: float = 10000.0
    rms_norm_eps: float = 1e-5
    tie_embeddings: bool = True
    dropout: float = 0.0
    bos_token_id: int = 1
    eos_token_id: int = 2

    @property
    def head_dim(self):
        if self.hidden_size % self.num_attention_heads:
            raise ValueError("hidden_size must be divisible by num_attention_heads")
        return self.hidden_size // self.num_attention_heads

    @classmethod
    def from_yaml(cls, path):
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        return cls(**raw["model"])
