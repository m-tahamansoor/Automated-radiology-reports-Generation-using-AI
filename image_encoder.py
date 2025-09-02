# image_encoder.py
import os
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
import torchvision.models as models
import pandas as pd

# -----------------------------
# CONFIG
# -----------------------------
IMAGE_TENSOR_DIR = "iu_xray/processed_images/"
BATCH_SIZE = 32
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -----------------------------
# DATASET CLASS
# -----------------------------
class XRayTensorDataset(Dataset):
    def __init__(self, tensor_dir):
        self.tensor_dir = tensor_dir
        self.filenames = [
            f for f in os.listdir(tensor_dir) if f.endswith(".pt")
        ]

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, idx):
        fname = self.filenames[idx]
        full_path = os.path.join(self.tensor_dir, fname)
        img_tensor = torch.load(full_path)  # shape: [3, 150, 150]
        uid = fname.replace(".pt", "")
        return img_tensor, uid

# -----------------------------
# IMAGE ENCODER (CNN)
# -----------------------------
def build_image_encoder():
    # Use pretrained ResNet18, remove final classification layer
    resnet = models.resnet18(pretrained=True)
    modules = list(resnet.children())[:-1]  # drop the FC layer
    encoder = nn.Sequential(*modules)  # only feature extractor
    return encoder

# -----------------------------
# FEATURE EXTRACTION
# -----------------------------
def extract_image_features():
    dataset = XRayTensorDataset(IMAGE_TENSOR_DIR)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False)

    encoder = build_image_encoder().to(DEVICE)
    encoder.eval()

    all_uids = []
    all_features = []

    with torch.no_grad():
        for imgs, uid_list in loader:
            imgs = imgs.to(DEVICE)
            feats = encoder(imgs)          # [batch, 512, 1, 1]
            feats = feats.view(feats.size(0), -1)  # → [batch, 512]
            feats = feats.cpu()

            all_features.append(feats)
            all_uids.extend(uid_list)

    # Stack features into one tensor
    all_features = torch.cat(all_features, dim=0)  # shape [N, 512]

    print(f"✅ Extracted features for {len(all_uids)} images.")
    print(f"Feature tensor shape: {all_features.shape}")

    # -----------------------------
    # Save in .pt format (for training)
    # -----------------------------
    torch.save({"uids": all_uids, "features": all_features}, "image_features.pt")
    print("Saved compact features to image_features.pt")

    # -----------------------------
    # Save in CSV format (for inspection)
    # -----------------------------
    df = pd.DataFrame(all_features.numpy(), index=all_uids)
    df.to_csv("image_features.csv")
    print("Saved human-readable features to image_features.csv")

# -----------------------------
# MAIN
# -----------------------------
if __name__ == "__main__":
    extract_image_features()
