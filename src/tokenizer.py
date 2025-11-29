
import re
try:
    import sentencepiece as spm
except Exception:
    spm = None

class TinyTokenizer:
    """
    Minimal fallback tokenizer (lowercase + simple split).
    For production use, prefer SentencePiece or a Hugging Face tokenizer.
    """
    def __init__(self, vocab=None):
        self.specials = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
        if vocab is None:
            self.vocab = {tok: i for i, tok in enumerate(self.specials)}
            self.next_id = len(self.vocab)
        else:
            self.vocab = vocab
            self.next_id = max(vocab.values()) + 1

    def build_from_corpus(self, texts, min_freq=2):
        freq = {}
        for t in texts:
            for tok in self._basic_tokenize(t):
                freq[tok] = freq.get(tok, 0) + 1
        for tok, c in sorted(freq.items(), key=lambda x: -x[1]):
            if c >= min_freq and tok not in self.vocab:
                self.vocab[tok] = self.next_id
                self.next_id += 1

    def _basic_tokenize(self, text):
        text = text.lower()
        text = re.sub(r"[^a-z0-9áéíóúàãõçü\-']+", " ", text)
        return [t for t in text.split() if t]

    def encode(self, text, add_specials=True):
        toks = self._basic_tokenize(text)
        ids = [self.vocab.get(tok, self.vocab["[UNK]"]) for tok in toks]
        if add_specials:
            return [self.vocab["[CLS]"]] + ids + [self.vocab["[SEP]"]]
        return ids

    def pad_id(self): return self.vocab["[PAD]"]
    def cls_id(self): return self.vocab["[CLS]"]
    def sep_id(self): return self.vocab["[SEP]"]
    def mask_id(self): return self.vocab["[MASK]"]
    def vocab_size(self): return len(self.vocab)

def train_sentencepiece(corpus_path, model_prefix="spm_bert", vocab_size=30000, character_coverage=0.9995):
    assert spm is not None, "sentencepiece not installed"
    spm.SentencePieceTrainer.Train(
        input=corpus_path, model_prefix=model_prefix,
        vocab_size=vocab_size, character_coverage=character_coverage,
        model_type="bpe", pad_id=0, unk_id=1, bos_id=2, eos_id=3,
        user_defined_symbols='[MASK]'
    )

def load_sentencepiece(model_file):
    assert spm is not None, "sentencepiece not installed"
    sp = spm.SentencePieceProcessor()
    sp.Load(model_file)
    return sp

class HFTokenizerAdapter:
    """
    Wrap a Hugging Face tokenizer to the minimal interface our code expects.
    Only the tokenizer is reused; the model is implemented here from scratch.
    """
    def __init__(self, hf_name: str = "bert-base-uncased"):
        from transformers import AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(hf_name, use_fast=True)
        # Ensure special tokens exist
        if self.tok.pad_token is None:
            self.tok.add_special_tokens({"pad_token": "[PAD]"})
        assert self.tok.cls_token is not None, "Tokenizer must define [CLS]"
        assert self.tok.sep_token is not None, "Tokenizer must define [SEP]"
        assert self.tok.mask_token is not None, "Tokenizer must define [MASK]"

    def encode(self, text, add_specials: bool = True):
        return self.tok.encode(text, add_special_tokens=add_specials)

    def pad_id(self):  return int(self.tok.pad_token_id)
    def cls_id(self):  return int(self.tok.cls_token_id)
    def sep_id(self):  return int(self.tok.sep_token_id)
    def mask_id(self): return int(self.tok.mask_token_id)
    def vocab_size(self): return int(self.tok.vocab_size)
