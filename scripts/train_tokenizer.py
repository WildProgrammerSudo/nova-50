"""Train a SentencePiece tokenizer from a UTF-8 text corpus."""
import argparse
from pathlib import Path
import sentencepiece as spm


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="UTF-8 text file, one sample per line")
    parser.add_argument("--prefix", default="artifacts/nova_tokenizer")
    parser.add_argument("--vocab-size", type=int, default=32000)
    parser.add_argument("--model-type", choices=["bpe", "unigram", "char", "word"], default="bpe")
    parser.add_argument("--character-coverage", type=float, default=0.9995)
    args = parser.parse_args()

    source = Path(args.input)
    if not source.is_file():
        raise FileNotFoundError(
            f"Tokenizer input not found: {source}. Upload/create the corpus or run "
            "scripts/import_persian_instruct.py and use its data/processed/*.txt output."
        )
    if args.vocab_size < 100:
        parser.error("--vocab-size must be at least 100")
    if not 0.98 <= args.character_coverage <= 1.0:
        parser.error("--character-coverage must be between 0.98 and 1.0")

    with source.open(encoding="utf-8-sig") as handle:
        sample_count = sum(1 for line in handle if line.strip())
    if sample_count == 0:
        raise ValueError(f"Tokenizer corpus is empty: {source}")

    prefix = Path(args.prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    print(f"Training tokenizer on {sample_count} non-empty lines from {source}")
    spm.SentencePieceTrainer.train(
        input=str(source),
        model_prefix=str(prefix),
        vocab_size=args.vocab_size,
        model_type=args.model_type,
        character_coverage=args.character_coverage,
        byte_fallback=True,
        normalization_rule_name="identity",
        pad_id=0,
        unk_id=3,
        bos_id=1,
        eos_id=2,
        input_sentence_size=0,
        shuffle_input_sentence=True,
        hard_vocab_limit=False,
    )
    print(f"Tokenizer created: {prefix}.model")


if __name__ == "__main__":
    main()
