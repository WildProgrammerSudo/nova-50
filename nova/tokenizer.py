"""SentencePiece tokenizer helper."""
import sentencepiece as spm

class NOVATokenizer:
    def __init__(self, model_file):
        self.processor=spm.SentencePieceProcessor(model_file=str(model_file))
    def encode(self, text): return self.processor.encode(text, out_type=int)
    def decode(self, ids): return self.processor.decode(ids)
    @property
    def vocab_size(self): return self.processor.vocab_size()
