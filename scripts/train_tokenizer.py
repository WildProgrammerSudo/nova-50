import argparse
import sentencepiece as spm

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True)
    p.add_argument("--prefix", default="artifacts/nova_tokenizer")
    p.add_argument("--vocab-size", type=int, default=32000)
    args = p.parse_args()
    spm.SentencePieceTrainer.train(
        input=args.input, model_prefix=args.prefix, vocab_size=args.vocab_size,
        model_type="bpe", character_coverage=0.9995, byte_fallback=True,
        normalization_rule_name="identity", pad_id=0, unk_id=3, bos_id=1, eos_id=2,
        input_sentence_size=0, shuffle_input_sentence=True
    )

if __name__ == "__main__":
    main()
