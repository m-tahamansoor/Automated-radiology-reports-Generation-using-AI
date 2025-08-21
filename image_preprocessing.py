import os
import pandas as pd
from PIL import Image
from tqdm import tqdm

import torch
import torchvision.transforms as transforms

# -----------------------------
# CONFIG
# -----------------------------
IMG_DIR = "images/"                        # raw IU images
CSV_FILE = "indiana_projections.csv"       # contains uid, filename, projection
OUTPUT_DIR = "iu_xray/processed_images/"   # save preprocessed tensors

IMG_SIZE = (150, 150)

transform = transforms.Compose([
    transforms.Resize(IMG_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# -----------------------------
# IMAGE PROCESSING
# -----------------------------
def process_image(img_path, save_path):
    try:
        img = Image.open(img_path).convert("RGB")
        img = transform(img)
        torch.save(img, save_path)   # save tensor
    except Exception as e:
        print(f"[ERROR] Skipping {img_path}: {e}")


def preprocess_images():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    df = pd.read_csv(CSV_FILE)  # uid, filename, projection
    for _, row in tqdm(df.iterrows(), total=len(df)):
        img_file = row["filename"]
        img_path = os.path.join(IMG_DIR, img_file)
        save_path = os.path.join(OUTPUT_DIR, img_file.replace(".png", ".pt"))

        if os.path.exists(img_path):
            process_image(img_path, save_path)

    print(f"✅ Done! Processed images saved at {OUTPUT_DIR}")


if __name__ == "__main__":
    preprocess_images()
