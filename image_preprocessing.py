import os
import re
import json
import string
import pandas as pd
from tqdm import tqdm
from collections import Counter

import nltk
nltk.download("stopwords")
from nltk.corpus import stopwords

STOPWORDS = set(stopwords.words("english"))

def clean_text(text):
    if pd.isna(text):
        return []
    text = text.lower()
    text = re.sub(r"[^a-z\s]", " ", text)  # keep only letters
    tokens = text.split()
    tokens = [t for t in tokens if t not in STOPWORDS]
    return tokens

def preprocess_reports(csv_path, save_path="processed_reports.json"):
    reports_df = pd.read_csv(csv_path)
    reports_text = {}
    all_tokens = []

    for _, row in tqdm(reports_df.iterrows(), total=len(reports_df)):
        uid = str(row["uid"])

        # ✅ Combine findings + impression
        findings = str(row.get("findings", "") or "")
        impression = str(row.get("impression", "") or "")
        text = f"{findings} {impression}".strip()

        tokens = clean_text(text)
        if tokens:
            reports_text[uid] = tokens
            all_tokens.extend(tokens)

    # Build vocab
    word_counts = Counter(all_tokens)
    vocab = {w: i+1 for i, (w, _) in enumerate(word_counts.items())}  # +1 for padding
    vocab["<PAD>"] = 0
    vocab["<UNK>"] = len(vocab)

    with open(save_path, "w") as f:
        json.dump({"reports": reports_text, "vocab": vocab}, f, indent=2)

    print(f"✅ Saved {len(reports_text)} reports to {save_path}")
    print(f"📊 Vocab size: {len(vocab)}")

if __name__ == "__main__":
    preprocess_reports("dataset/indiana_reports.csv")
