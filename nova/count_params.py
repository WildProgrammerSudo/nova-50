import argparse
from .config import ModelConfig
from .model import NOVA50

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/model.yaml")
    args = p.parse_args()
    cfg = ModelConfig.from_yaml(args.config)
    model = NOVA50(cfg)
    total = sum(x.numel() for x in model.parameters())
    print(f"Parameters: {total:,} ({total/1e6:.2f}M)")
    print(f"Approx FP32 weights: {total*4/1024**2:.1f} MiB")
    print(f"Approx INT4 weights (ideal, no metadata): {total/2/1024**2:.1f} MiB")

if __name__ == "__main__":
    main()
