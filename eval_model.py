# eval_model_final_upgraded.py
import os
import torch
import json
import pandas as pd
import nltk
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from model_training import Image2Report

nltk.download("punkt")

# ---------------- Config ----------------
MODEL_PATH = "image2report.pth"
REPORTS_PATH = "processed_reports.json"
VOCAB_PATH = "iu_xray/vocab.json"
PROJECTIONS_PATH = "dataset/indiana_projections.csv"
IMAGE_FOLDER = "iu_xray/processed_images"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------------- Load Resources ----------------
with open(REPORTS_PATH, "r") as f:
    reports_json = json.load(f)

reports_text = reports_json["reports"]

# Convert JSON keys to integers to match CSV int64
reports_text = {int(k): v for k, v in reports_text.items()}

with open(VOCAB_PATH, "r") as f:
    word2idx = json.load(f)
idx2word = {v: k for k, v in word2idx.items()}

projections = pd.read_csv(PROJECTIONS_PATH)

# ---------------- Load Model ----------------
vocab_size = len(word2idx)
embed_size = 256
hidden_size = 512

model = Image2Report(embed_size, hidden_size, vocab_size).to(DEVICE)
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.eval()

# ---------------- Helper: Generate Report ----------------
def generate_report(model, images, max_len=50):
    model.eval()
    with torch.no_grad():
        if images.ndim == 3:  # [C,H,W]
            images = images.unsqueeze(0).unsqueeze(0)
        elif images.ndim == 4:  # [V,C,H,W]
            images = images.unsqueeze(0)

        features = model.encoder(images.to(DEVICE))
        sampled_ids = []
        inputs = torch.tensor([word2idx["<START>"]]).unsqueeze(0).to(DEVICE)
        states = None

        for _ in range(max_len):
            embeddings = model.decoder.embed(inputs)
            embeddings = torch.cat((features.unsqueeze(1), embeddings), 1)
            hiddens, states = model.decoder.lstm(embeddings, states)
            outputs = model.decoder.fc(hiddens[:, -1, :])
            predicted = outputs.argmax(1)
            sampled_ids.append(predicted.item())
            inputs = predicted.unsqueeze(0)
            if predicted.item() == word2idx["<END>"]:
                break

        words = [
            idx2word[i] for i in sampled_ids
            if i not in [word2idx["<START>"], word2idx["<END>"], word2idx["<PAD>"]]
        ]
    return words

# ---------------- Evaluation ----------------
smooth_fn = SmoothingFunction().method1
bleu_scores = {"BLEU-1": [], "BLEU-2": [], "BLEU-3": [], "BLEU-4": []}

uids = list(reports_text.keys())[:50]  # limit for quick evaluation

for uid in uids:
    rows = projections[projections["uid"] == uid]
    pt_files = []
    for _, r in rows.iterrows():
        pt_path = os.path.join(IMAGE_FOLDER, r["filename"].replace(".png", ".pt"))
        if os.path.exists(pt_path):
            pt_files.append(torch.load(pt_path))

    if not pt_files:
        continue

    # Stack views into [V,C,H,W]
    images = []
    for img_tensor in pt_files:
        if img_tensor.ndim == 2:
            img_tensor = img_tensor.unsqueeze(0).repeat(3, 1, 1)
        elif img_tensor.shape[0] == 1:
            img_tensor = img_tensor.repeat(3, 1, 1)
        elif img_tensor.shape[0] > 3:
            img_tensor = img_tensor[:3, :, :]
        images.append(img_tensor)
    images = torch.stack(images)

    predicted_tokens = generate_report(model, images)
    reference_tokens = reports_text[uid]

    bleu_scores["BLEU-1"].append(sentence_bleu([reference_tokens], predicted_tokens, weights=(1,0,0,0), smoothing_function=smooth_fn))
    bleu_scores["BLEU-2"].append(sentence_bleu([reference_tokens], predicted_tokens, weights=(0.5,0.5,0,0), smoothing_function=smooth_fn))
    bleu_scores["BLEU-3"].append(sentence_bleu([reference_tokens], predicted_tokens, weights=(0.33,0.33,0.33,0), smoothing_function=smooth_fn))
    bleu_scores["BLEU-4"].append(sentence_bleu([reference_tokens], predicted_tokens, weights=(0.25,0.25,0.25,0.25), smoothing_function=smooth_fn))

# ---------------- Final Results ----------------
print("\n📊 Average BLEU Scores (first 50 samples):")
for k, v in bleu_scores.items():
    if v:
        print(f"{k}: {sum(v)/len(v):.4f}")
