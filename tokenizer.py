# tokenizer.py
import json
import re
from collections import Counter
import torch

SPECIAL_TOKENS = {
    "<PAD>": 0,
    "<SOS>": 1,
    "<EOS>": 2,
    "<UNK>": 3,
}

class Tokenizer:
    def __init__(self, vocab=None, max_vocab_size=10000, min_freq=2):
        self.word2idx = {}
        self.idx2word = {}
        self.max_vocab_size = max_vocab_size
        self.min_freq = min_freq

        if vocab is not None:
            self.word2idx = vocab
            self.idx2word = {idx: word for word, idx in vocab.items()}

    def build_vocab(self, reports_json):
        with open(reports_json, "r", encoding="utf-8") as f:
            reports = json.load(f)

        # Flatten all reports into tokens
        all_tokens = []
        for rep in reports.values():
            text = rep.lower()
            text = re.sub(r"[^a-z0-9\s]", "", text)  # remove punctuation
            tokens = text.split()
            all_tokens.extend(tokens)

        # Count frequencies
        counter = Counter(all_tokens)
        most_common = [
            (word, freq)
            for word, freq in counter.items()
            if freq >= self.min_freq
        ][: self.max_vocab_size - len(SPECIAL_TOKENS)]

        # Start with special tokens
        self.word2idx = dict(SPECIAL_TOKENS)
        idx = len(self.word2idx)

        for word, _ in most_common:
            self.word2idx[word] = idx
            idx += 1

        # Reverse mapping
        self.idx2word = {i: w for w, i in self.word2idx.items()}

        print(f"✅ Vocabulary built. Size: {len(self.word2idx)} words.")

    def encode(self, text, max_len=100):
        text = text.lower()
        text = re.sub(r"[^a-z0-9\s]", "", text)
        tokens = text.split()

        token_ids = [self.word2idx["<SOS>"]]
        for token in tokens:
            token_ids.append(self.word2idx.get(token, self.word2idx["<UNK>"]))
        token_ids.append(self.word2idx["<EOS>"])

        # Pad / truncate
        if len(token_ids) < max_len:
            token_ids.extend([self.word2idx["<PAD>"]] * (max_len - len(token_ids)))
        else:
            token_ids = token_ids[:max_len]

        return torch.tensor(token_ids, dtype=torch.long)

    def decode(self, token_ids):
        words = []
        for idx in token_ids:
            word = self.idx2word.get(idx, "<UNK>")
            if word == "<EOS>":
                break
            if word not in ["<SOS>", "<PAD>"]:
                words.append(word)
        return " ".join(words)

    def save(self, filepath="vocab.json"):
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(self.word2idx, f, indent=2)
        print(f"✅ Vocab saved to {filepath}")

    @staticmethod
    def load(filepath="vocab.json"):
        with open(filepath, "r", encoding="utf-8") as f:
            vocab = json.load(f)
        return Tokenizer(vocab=vocab)


if __name__ == "__main__":
    # Example run
    reports_json = "iu_xray/preprocessed_reports.json"
    tokenizer = Tokenizer()
    tokenizer.build_vocab(reports_json)
    tokenizer.save("vocab.json")

    # Test encoding/decoding
    sample_text = "Heart size is normal. No pleural effusion."
    encoded = tokenizer.encode(sample_text, max_len=20)
    print("Encoded:", encoded.tolist())
    print("Decoded:", tokenizer.decode(encoded.tolist()))
