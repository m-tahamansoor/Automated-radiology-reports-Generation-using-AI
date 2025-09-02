# train.py
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
import json

# ---------------------------------------------------
# Load Features
# ---------------------------------------------------
image_data = torch.load("image_features.pt")
report_features = torch.load("report_features.pt")

image_uids = image_data["uids"]
image_features = image_data["features"]

# Build mapping report -> images
report_to_images = {}
for idx, uid in enumerate(image_uids):
    report_id = uid.split("_")[0]  # adjust if naming differs
    if report_id not in report_to_images:
        report_to_images[report_id] = []
    report_to_images[report_id].append(idx)

# Average image embeddings per report
aligned_image_features = []
aligned_report_features = []

min_reports = min(len(report_to_images), report_features.shape[0])

for i, (report_id, img_ids) in enumerate(report_to_images.items()):
    if i >= min_reports:
        break
    imgs = image_features[img_ids]
    avg_img = imgs.mean(dim=0)
    aligned_image_features.append(avg_img)
    aligned_report_features.append(report_features[i])

aligned_image_features = torch.stack(aligned_image_features)
aligned_report_features = torch.stack(aligned_report_features)

# Load ground-truth report texts
with open("iu_xray/preprocessed_reports.json", "r") as f:
    reports_text_dict = json.load(f)

# Build aligned lists
aligned_image_features = []
aligned_report_features = []
aligned_texts = []

min_reports = min(len(report_to_images), report_features.shape[0])

for i, (report_id, img_ids) in enumerate(report_to_images.items()):
    if i >= min_reports:
        break
    imgs = image_features[img_ids]
    avg_img = imgs.mean(dim=0)
    aligned_image_features.append(avg_img)
    aligned_report_features.append(report_features[i])

    # Get the report text (default empty string if not found)
    aligned_texts.append(reports_text_dict.get(report_id, ""))

aligned_image_features = torch.stack(aligned_image_features)
aligned_report_features = torch.stack(aligned_report_features)


from sklearn.model_selection import train_test_split

X_train, X_val, y_train, y_val, text_train, text_val = train_test_split(
    aligned_image_features, aligned_report_features, aligned_texts,
    test_size=0.2, random_state=42
)


# Model
class ImageToReport(nn.Module):
    def __init__(self, img_dim, rep_dim, hidden_dim=512):
        super(ImageToReport, self).__init__()
        self.fc = nn.Sequential(
            nn.Linear(img_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, rep_dim)
        )
    def forward(self, x):
        return self.fc(x)

img_dim = aligned_image_features.shape[1]
rep_dim = aligned_report_features.shape[1]

model = ImageToReport(img_dim, rep_dim)
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# Training Loop
epochs = 30
for epoch in range(epochs):
    model.train()
    optimizer.zero_grad()
    outputs = model(X_train)
    loss = criterion(outputs, y_train)
    loss.backward()
    optimizer.step()

    # Validation
    model.eval()
    with torch.no_grad():
        val_outputs = model(X_val)
        val_loss = criterion(val_outputs, y_val)

    if (epoch+1) % 5 == 0:
        print(f"Epoch [{epoch+1}/{epochs}], Train Loss: {loss.item():.4f}, Val Loss: {val_loss.item():.4f}")

torch.save({
    "model_state": model.state_dict(),
    "X_val": X_val,
    "y_val": y_val,
    "text_train": text_train,
    "text_val": text_val,
    "y_train": y_train
}, "trained_model_with_val.pth")

print("✅ Training complete. Model + validation data saved.")
