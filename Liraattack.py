import os
import torch
import numpy as np
from torch.utils.data import DataLoader, Subset, Dataset
from torchvision.models import resnet18
import torchvision.transforms as transforms
import torch.nn.functional as F
import torch.optim as optim
from pathlib import Path
import random
import csv

BASE = Path("/home/atml_team045/tml26_task1")
PUB_PATH = BASE / "pub.pt"
PRIV_PATH = BASE / "priv.pt"
MODEL_PATH = BASE / "model.pt"
OUTPUT_CSV = BASE / "submission.csv"

num_shadow_models = 20
epochs = 15
BATCH_SIZE = 256
learning_rate = 0.001
subset_size = 12000

# dataset classes
class TaskDataset(Dataset):
    def __init__(self, transform=None):
        self.ids = []
        self.imgs = []
        self.labels = []
        self.transform = transform

    def __getitem__(self, index):
        id_ = self.ids[index]
        img = self.imgs[index]
        if self.transform is not None:
            img = self.transform(img)
        label = self.labels[index]
        return id_, img, label

    def __len__(self):
        return len(self.ids)


class MembershipDataset(TaskDataset):
    def __init__(self, transform=None):
        super().__init__(transform)
        self.membership = []

    def __getitem__(self, index):
        id_, img, label = super().__getitem__(index)
        return id_, img, label, self.membership[index]


# load datasets
print("Loading datasets...")
pub_ds = torch.load(PUB_PATH, weights_only=False)
priv_ds = torch.load(PRIV_PATH, weights_only=False)


# normalization (same as training)
MEAN = [0.7406, 0.5331, 0.7059]
STD = [0.1491, 0.1864, 0.1301]

transform = transforms.Compose([
    transforms.Resize(32),
    transforms.Normalize(mean=MEAN, std=STD),
])

pub_ds.transform = transform
priv_ds.transform = transform
priv_ds.membership = [0] * len(priv_ds)

def get_model():
    model = resnet18(weights=None)
    model.conv1 = torch.nn.Conv2d(3, 64, 3, 1, 1, bias=False)
    model.maxpool = torch.nn.Identity()
    model.fc = torch.nn.Linear(512, 9)
    return model

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")
print("Loading target model...")
target_model = get_model()
target_model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
target_model = target_model.to(device)
target_model.eval()

target_scores = {}
private_dataset_loader = DataLoader(priv_ds, batch_size=BATCH_SIZE, shuffle=False)

with torch.no_grad():
    for ids, imgs, labels, _ in private_dataset_loader:
        imgs, labels = imgs.to(device), labels.to(device)
        outputs = target_model(imgs)
        losses = F.cross_entropy(outputs, labels, reduction="none")
        scores = -losses
        
        for i in range(len(ids)):
            item_id = int(ids[i].item() if torch.is_tensor(ids[i]) else ids[i])
            target_scores[item_id] = scores[i].item()

shadow_model_predictions = {int(id_.item() if torch.is_tensor(id_) else id_): [] for id_ in priv_ds.ids}

for i in range(num_shadow_models):
    shadow_model = get_model().to(device)
    optimizer = optim.Adam(shadow_model.parameters(), lr=learning_rate)
    criterion = torch.nn.CrossEntropyLoss()

    indices = random.sample(range(len(pub_ds)), subset_size)
    train_ds = Subset(pub_ds, indices)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)

    shadow_model.train()
    for epoch in range(epochs):
        complete_loss = 0
        for _, imgs, labels, _ in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = shadow_model(imgs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            complete_loss += loss.item()
        print(f"Epoch {epoch+1}/{epochs}, Loss= {complete_loss/len(train_loader)}")

    shadow_model.eval()
    with torch.no_grad():
        for ids, imgs, labels, _ in private_dataset_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            outputs = shadow_model(imgs)
            losses = F.cross_entropy(outputs, labels, reduction="none")
            scores = -losses
            
            for j in range(len(ids)):
                item_id = int(ids[j].item() if torch.is_tensor(ids[j]) else ids[j])
                shadow_model_predictions[item_id].append(scores[j].item())

predictions = []
for item_id in shadow_model_predictions.keys():
    score_target = target_scores[item_id]
    score_shadow = np.array(shadow_model_predictions[item_id])
    
    mean_distribtuion = np.mean(score_shadow)
    std_dev_distribution = np.std(score_shadow) + 1e-10
    diff = (score_target - mean_distribtuion) / std_dev_distribution
    prob_member = torch.sigmoid(torch.tensor(diff)).item()
    predictions.append((item_id, prob_member))

with open(OUTPUT_CSV, mode="w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["id", "score"])
    for id_, prob_member in predictions:
        writer.writerow([id_, prob_member])