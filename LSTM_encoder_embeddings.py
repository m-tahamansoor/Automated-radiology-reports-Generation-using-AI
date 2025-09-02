# File: build_text_encoder.py
import json
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import numpy as np
import os

# ---------------- CONFIG ----------------
REPORTS_JSON = "iu_xray/preprocessed_reports.json"   # your JSON file with reports
GLOVE_PATH = "glove.6B.300d.txt"       # GloVe file
OUTPUT_PT = "C:\\Users\\OMEN\\Documents\\Chest X_ray Indiana University\\report_features.pt"
OUTPUT_CSV = "C:\\Users\\OMEN\\Documents\\Chest X_ray Indiana University\\report_features.csv"

EMBEDDING_DIM = 300
HIDDEN_DIM = 512
BATCH_SIZE = 32
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ---------------- LOAD GLOVE ----------------
def load_glove(path):
    print("Loading GloVe embeddings...")
    embeddings_index = {}
    with open(path, encoding="utf-8") as f:
        for line in tqdm(f):
            values = line.split()
            word = values[0]
            coefs = np.asarray(values[1:], dtype="float32")
            embeddings_index[word] = coefs
    return embeddings_index

glove = load_glove(GLOVE_PATH)

# ---------------- DATASET ----------------
class ReportDataset(Dataset):
    def __init__(self, json_file, glove_dict, max_len=100):
        self.data = json.load(open(json_file, "r"))
        self.glove = glove_dict
        self.max_len = max_len
        self.reports = list(self.data.values())  # assuming {"id": "report text", ...}

    def __len__(self):
        return len(self.reports)

    def __getitem__(self, idx):
        text = [t.lower() for t in self.reports[idx]]
        vecs = []
        for word in text:
            if word in self.glove:
                vecs.append(self.glove[word])
        # pad/cut
        if len(vecs) < self.max_len:
            vecs.extend([np.zeros(EMBEDDING_DIM)] * (self.max_len - len(vecs)))
        else:
            vecs = vecs[:self.max_len]
        return torch.tensor(vecs, dtype=torch.float)

# ---------------- MODEL ----------------
class LSTMEncoder(nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super(LSTMEncoder, self).__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, batch_first=True)

    def forward(self, x):
        _, (hidden, _) = self.lstm(x)   # hidden shape: (1, batch, hidden_dim)
        return hidden.squeeze(0)        # (batch, hidden_dim)

# ---------------- RUN ----------------
dataset = ReportDataset(REPORTS_JSON, glove)
loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False)

model = LSTMEncoder(EMBEDDING_DIM, HIDDEN_DIM).to(DEVICE)
model.eval()

all_features = []

with torch.no_grad():
    for batch in tqdm(loader):
        batch = batch.to(DEVICE)
        feats = model(batch)
        all_features.append(feats.cpu())

all_features = torch.cat(all_features, dim=0)
print("Report features shape:", all_features.shape)  # (num_reports, hidden_dim)

os.makedirs("embeddings", exist_ok=True)  # ✅ create folder if missing

torch.save(all_features, OUTPUT_PT)
print(f"Saved tensor features to {OUTPUT_PT}")

import pandas as pd
df = pd.DataFrame(all_features.numpy())
df.to_csv(OUTPUT_CSV, index=False)
print(f"Saved CSV features to {OUTPUT_CSV}")