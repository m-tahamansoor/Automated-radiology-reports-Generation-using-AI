import os
import re
import json
import string
import pandas as pd
from tqdm import tqdm
from collections import Counter

import nltk
nltk.download("stopwords")   # we only need stopwords now

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# -----------------------------
# CONFIG
# -----------------------------
REPORT_FILE = "indiana_reports.csv"               # uid, MeSH, Problems, image, indication, comparison, findings, impression
OUTPUT_JSON = "iu_xray/preprocessed_reports.json"
VOCAB_FILE = "iu_xray/vocab.json"

STOPWORDS = set(stopwords.words("english"))
ps = PorterStemmer()

# -----------------------------
# TOKENIZER (No NLTK punkt)
# -----------------------------
def simple_tokenize(text):
    # Split into alphanumeric words only
    return re.findall(r"\b\w+\b", text.lower())

# -----------------------------
# TEXT CLEANING
# -----------------------------
def clean_text(text):
    if pd.isna(text): 
        return []
    text = text.lower()
    text = re.sub(r"\d+", "", text)  # remove numbers
    text = text.translate(str.maketrans("", "", string.punctuation))  # remove punctuation
    tokens = simple_tokenize(text)
    tokens = [ps.stem(w) for w in tokens if w not in STOPWORDS and len(w) > 1]
    return tokens

def build_vocab(tokenized_reports, min_freq=5):
    counter = Counter()
    for tokens in tokenized_reports.values():
        counter.update(tokens)

    vocab = {"<PAD>": 0, "<UNK>": 1, "<START>": 2, "<END>": 3}
    idx = len(vocab)
    for word, freq in counter.items():
        if freq >= min_freq:
            vocab[word] = idx
            idx += 1
    return vocab

# -----------------------------
# MAIN
# -----------------------------
def preprocess_reports():
    df = pd.read_csv(REPORT_FILE)
    tokenized_reports = {}

    print("Processing reports...")
    for _, row in tqdm(df.iterrows(), total=len(df)):
        uid = row["uid"]
        report_text = " ".join(
            [str(row.get(col, "")) for col in ["indication", "comparison", "findings", "impression"]]
        )
        tokens = clean_text(report_text)
        tokenized_reports[uid] = tokens

    print("Building vocab...")
    vocab = build_vocab(tokenized_reports)

    os.makedirs(os.path.dirname(OUTPUT_JSON), exist_ok=True)
    with open(OUTPUT_JSON, "w") as f:
        json.dump(tokenized_reports, f)

    with open(VOCAB_FILE, "w") as f:
        json.dump(vocab, f)

    print(f"✅ Reports saved at {OUTPUT_JSON}")
    print(f"✅ Vocab saved at {VOCAB_FILE}")


if __name__ == "__main__":
    preprocess_reports()
