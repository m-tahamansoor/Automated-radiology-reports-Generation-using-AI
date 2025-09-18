import json
from collections import Counter

REPORTS_FILE = "processed_reports.json"
VOCAB_FILE = "iu_xray/vocab.json"
FREQ_THRESHOLD = 5

with open(REPORTS_FILE, "r") as f:
    reports = json.load(f)["reports"]  # adjust if your JSON has a "reports" key

all_tokens = []
for tokens in reports.values():
    all_tokens.extend(tokens)

counter = Counter(all_tokens)

# Build vocab
vocab = {"<PAD>":0, "<START>":1, "<END>":2, "<UNK>":3}
for word, freq in counter.items():
    if freq >= FREQ_THRESHOLD:
        vocab[word] = len(vocab)

with open(VOCAB_FILE, "w") as f:
    json.dump(vocab, f)

print(f"✅ Vocab created with size {len(vocab)} → {VOCAB_FILE}")
