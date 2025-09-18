import os
import json
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torch.optim as optim
from torchvision import models, transforms
from PIL import Image


# ---------------- Dataset ----------------
class ChestXrayDataset(Dataset):
    def __init__(self, image_folder, report_file, vocab_file, projection_file, max_len=100, transform=None):
        self.image_folder = image_folder
        self.reports = json.load(open(report_file, "r"))["reports"]
        self.word2idx = json.load(open(vocab_file, "r"))
        self.max_len = max_len
        self.transform = transform

        # Load projections CSV (maps uid → filenames)
        self.projections = pd.read_csv(projection_file)

        # Only keep UIDs that exist in reports.json
        valid_ids = []
        for uid in self.reports.keys():
            rows = self.projections[self.projections["uid"] == int(uid)]
            pt_files = [
                os.path.join(self.image_folder, row["filename"].replace(".png", ".pt"))
                for _, row in rows.iterrows()
            ]
            pt_files = [p for p in pt_files if os.path.exists(p)]
            if len(pt_files) > 0:
                valid_ids.append((uid, pt_files))

        self.data = valid_ids
        print(f"✅ Dataset initialized with {len(self.data)} valid samples")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        uid, pt_files = self.data[idx]

        views = []
        for p in pt_files:
            img_tensor = torch.load(p)  # already tensor
            if img_tensor.ndim == 2:  # grayscale → make 3 channels
                img_tensor = img_tensor.unsqueeze(0).repeat(3, 1, 1)
            elif img_tensor.shape[0] == 1:  # single channel
                img_tensor = img_tensor.repeat(3, 1, 1)
            elif img_tensor.shape[0] > 3:  # if >3 channels, take first 3
                img_tensor = img_tensor[:3, :, :]

            if self.transform:
                # convert tensor → PIL → transform → tensor
                img_pil = transforms.ToPILImage()(img_tensor)
                img_tensor = self.transform(img_pil)

            views.append(img_tensor)

        images = torch.stack(views)  # [num_views, C, H, W]

        # Report tokens
        tokens = ["<START>"] + self.reports[uid] + ["<END>"]
        input_ids = [self.word2idx.get(t, self.word2idx["<UNK>"]) for t in tokens]

        if len(input_ids) < self.max_len:
            input_ids += [self.word2idx["<PAD>"]] * (self.max_len - len(input_ids))
        else:
            input_ids = input_ids[:self.max_len]

        return images, torch.tensor(input_ids)


# ---------------- Collate Function ----------------
def collate_fn(batch):
    images, reports = zip(*batch)

    # pad reports
    reports = torch.nn.utils.rnn.pad_sequence(reports, batch_first=True, padding_value=0)

    # find max views in this batch
    max_views = max(img.shape[0] for img in images)

    padded_images = []
    for img in images:
        V, C, H, W = img.shape
        if V < max_views:
            pad = torch.zeros((max_views - V, C, H, W))
            img = torch.cat([img, pad], dim=0)
        padded_images.append(img)

    images = torch.stack(padded_images)  # [B, max_views, C, H, W]
    return images, reports


# ---------------- Model ----------------
class EncoderCNN(nn.Module):
    def __init__(self, embed_size):
        super(EncoderCNN, self).__init__()
        resnet = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        modules = list(resnet.children())[:-1]  # remove fc
        self.resnet = nn.Sequential(*modules)
        self.fc = nn.Linear(resnet.fc.in_features, embed_size)

    def forward(self, images):
        B, V, C, H, W = images.shape
        images = images.view(B * V, C, H, W)

        features = self.resnet(images)  # [B*V, 512, 1, 1]
        features = features.view(features.size(0), -1)  # [B*V, 512]
        features = self.fc(features)  # [B*V, embed_size]

        # reshape back → [B, V, embed_size]
        features = features.view(B, V, -1)
        return features.mean(dim=1)  # average views


class DecoderRNN(nn.Module):
    def __init__(self, embed_size, hidden_size, vocab_size, num_layers=1):
        super(DecoderRNN, self).__init__()
        self.embed = nn.Embedding(vocab_size, embed_size)
        self.lstm = nn.LSTM(embed_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, vocab_size)

    def forward(self, features, captions):
        embeddings = self.embed(captions)
        embeddings = torch.cat((features.unsqueeze(1), embeddings), 1)
        hiddens, _ = self.lstm(embeddings)
        outputs = self.fc(hiddens)
        return outputs


class Image2Report(nn.Module):
    def __init__(self, embed_size, hidden_size, vocab_size):
        super(Image2Report, self).__init__()
        self.encoder = EncoderCNN(embed_size)
        self.decoder = DecoderRNN(embed_size, hidden_size, vocab_size)

    def forward(self, images, captions):
        features = self.encoder(images)
        return self.decoder(features, captions)


# ---------------- Training ----------------
def train_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"⚡ Using device: {device}")

    embed_size = 256
    hidden_size = 512
    batch_size = 16
    num_epochs = 2

    dataset = ChestXrayDataset(
        image_folder="iu_xray/processed_images",
        report_file="processed_reports.json",
        vocab_file="iu_xray/vocab.json",
        projection_file="dataset/indiana_projections.csv",
        transform=transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor()
        ])
    )

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_fn
    )

    vocab_size = len(dataset.word2idx)
    model = Image2Report(embed_size, hidden_size, vocab_size).to(device)

    criterion = nn.CrossEntropyLoss(ignore_index=dataset.word2idx["<PAD>"])
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    print("🚀 Starting training...")
    for epoch in range(num_epochs):
        for i, (images, captions) in enumerate(dataloader):
            images, captions = images.to(device), captions.to(device)

            optimizer.zero_grad()
            # outputs: [B, T+1, vocab] because of prepended features
            outputs = model(images, captions[:, :-1])

            # drop the last timestep to align with target
            outputs = outputs[:, :-1, :]

            loss = criterion(outputs.reshape(-1, vocab_size), captions[:, 1:].reshape(-1))
            loss.backward()
            optimizer.step()

            if i % 10 == 0:
                print(f"Epoch [{epoch+1}/{num_epochs}], Step [{i}/{len(dataloader)}], Loss: {loss.item():.4f}")

    torch.save(model.state_dict(), "image2report.pth")
    print("✅ Training complete, model saved as image2report.pth")


if __name__ == "__main__":
    train_model()
