import torch
import torch.nn as nn
import torch.optim as optim

# ---------------------------------------------------
# Step 1: Load Features
# ---------------------------------------------------
image_data = torch.load("image_features.pt")   # dict with 'uids' and 'features'
report_features = torch.load("report_features.pt")  # Tensor [3851, rep_dim]

image_uids = image_data["uids"]        # list of image IDs (len=7466)
image_features = image_data["features"]  # Tensor [7466, img_dim]

print("Raw image features:", image_features.shape)
print("Raw report features:", report_features.shape)
print("Number of image uids:", len(image_uids))

# ---------------------------------------------------
# Step 2: Build mapping from report → images
# ---------------------------------------------------
# Assumption: each uid contains a report id prefix (e.g. "report123_frontal")
# We group by that prefix
report_to_images = {}
for idx, uid in enumerate(image_uids):
    # Extract report id (adjust this depending on your naming convention!)
    report_id = uid.split("_")[0]   # e.g. "report123"
    if report_id not in report_to_images:
        report_to_images[report_id] = []
    report_to_images[report_id].append(idx)

print(f"Total unique reports in mapping: {len(report_to_images)}")

# ---------------------------------------------------
# Step 3: Average image embeddings per report
# ---------------------------------------------------
aligned_image_features = []
aligned_report_features = []

# Ensure we don’t mismatch lengths
min_reports = min(len(report_to_images), report_features.shape[0])

for i, (report_id, img_ids) in enumerate(report_to_images.items()):
    if i >= min_reports:
        break
    imgs = image_features[img_ids]          # select images for this report
    avg_img = imgs.mean(dim=0)              # average embeddings
    aligned_image_features.append(avg_img)
    aligned_report_features.append(report_features[i])  # match report

aligned_image_features = torch.stack(aligned_image_features)   # [N, img_dim]
aligned_report_features = torch.stack(aligned_report_features) # [N, rep_dim]

print("Aligned image features:", aligned_image_features.shape)
print("Aligned report features:", aligned_report_features.shape)

# ---------------------------------------------------
# Step 4: Define Model
# ---------------------------------------------------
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

# ---------------------------------------------------
# Step 5: Training Loop
# ---------------------------------------------------
epochs = 50
for epoch in range(epochs):
    model.train()
    optimizer.zero_grad()

    outputs = model(aligned_image_features)
    loss = criterion(outputs, aligned_report_features)
    
    loss.backward()
    optimizer.step()

    if (epoch+1) % 5 == 0:
        print(f"Epoch [{epoch+1}/{epochs}], Loss: {loss.item():.4f}")

# ---------------------------------------------------
# Step 6: Save Trained Model
# ---------------------------------------------------
torch.save(model.state_dict(), "trained_model.pth")
print("Training complete. Model saved to trained_model.pth")
