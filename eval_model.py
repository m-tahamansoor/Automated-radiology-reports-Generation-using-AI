# eval_model.py
import torch
import json
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction

# -------------------------------
# Config
# -------------------------------
MODEL_PATH = "trained_model.pth"
REPORTS_PATH = r"C:\Users\OMEN\Documents\Chest X_ray Indiana University\iu_xray\preprocessed_reports.json"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -------------------------------
# Step 1: Load Data
# -------------------------------
print("Loading data...")
image_data = torch.load("image_features.pt")   # dict with 'uids' and 'features'
report_features = torch.load("report_features.pt")  # tensor [N, rep_dim]

with open(REPORTS_PATH, "r") as f:
    reports_text = json.load(f)  # dict: {report_id: "text ..."}
report_ids = list(reports_text.keys())
report_texts = list(reports_text.values())

image_uids = image_data["uids"]
image_features = image_data["features"]

# -------------------------------
# Step 2: Align Images & Reports
# -------------------------------
report_to_images = {}
for idx, uid in enumerate(image_uids):
    report_id = uid.split("_")[0]
    report_to_images.setdefault(report_id, []).append(idx)

aligned_image_features, aligned_report_features, aligned_texts = [], [], []

min_reports = min(len(report_to_images), report_features.shape[0])
for i, (report_id, img_ids) in enumerate(report_to_images.items()):
    if i >= min_reports: break
    imgs = image_features[img_ids]
    avg_img = imgs.mean(dim=0)
    aligned_image_features.append(avg_img)
    aligned_report_features.append(report_features[i])
    aligned_texts.append(reports_text[report_id])

aligned_image_features = torch.stack(aligned_image_features).to(DEVICE)
aligned_report_features = torch.stack(aligned_report_features).to(DEVICE)

# -------------------------------
# Step 3: Define Model (same as training)
# -------------------------------
class ImageToReport(torch.nn.Module):
    def __init__(self, img_dim, rep_dim, hidden_dim=512):
        super(ImageToReport, self).__init__()
        self.fc = torch.nn.Sequential(
            torch.nn.Linear(img_dim, hidden_dim),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden_dim, rep_dim)
        )
    def forward(self, x):
        return self.fc(x)

img_dim = aligned_image_features.shape[1]
rep_dim = aligned_report_features.shape[1]

model = ImageToReport(img_dim, rep_dim).to(DEVICE)
print("Loading trained model...")
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.eval()

# -------------------------------
# Step 4: Evaluate with BLEU
# -------------------------------
smooth_fn = SmoothingFunction().method1
bleu_scores = {"BLEU-1": [], "BLEU-2": [], "BLEU-3": [], "BLEU-4": []}

with torch.no_grad():
    preds = model(aligned_image_features)
    for i, pred in enumerate(preds):
        sims = torch.cosine_similarity(pred.unsqueeze(0), aligned_report_features)
        best_idx = torch.argmax(sims).item()

        predicted_text = aligned_texts[best_idx]
        reference_text = [aligned_texts[i]]

        bleu_scores["BLEU-1"].append(sentence_bleu(reference_text, predicted_text, weights=(1,0,0,0), smoothing_function=smooth_fn))
        bleu_scores["BLEU-2"].append(sentence_bleu(reference_text, predicted_text, weights=(0.5,0.5,0,0), smoothing_function=smooth_fn))
        bleu_scores["BLEU-3"].append(sentence_bleu(reference_text, predicted_text, weights=(0.33,0.33,0.33,0), smoothing_function=smooth_fn))
        bleu_scores["BLEU-4"].append(sentence_bleu(reference_text, predicted_text, weights=(0.25,0.25,0.25,0.25), smoothing_function=smooth_fn))

# -------------------------------
# Step 5: Print Results
# -------------------------------
print("\nEvaluation Results:")
for k, v in bleu_scores.items():
    print(f"{k}: {sum(v)/len(v):.4f}")
