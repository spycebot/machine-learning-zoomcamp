"""ML Zoomcamp 2026 - Homework 8: curly vs straight hair classifier (PyTorch, CPU).

Usage (from the homework folder):
    ..\\.venv\\Scripts\\python.exe hw08.py --data-dir data
Writes history_baseline.json and history_augmented.json, then prints the answers.
"""
import argparse
import json
import random

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.transforms import InterpolationMode

SEED = 42
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def set_determinism():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class HairModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=0)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool2d(kernel_size=2)
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(32 * 99 * 99, 64)
        self.fc2 = nn.Linear(64, 1)

    def forward(self, x):
        x = self.pool(self.relu(self.conv(x)))
        x = self.relu(self.fc1(self.flatten(x)))
        return self.fc2(x)  # raw logits


def run_epoch(model, loader, criterion, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss, correct, n = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for images, labels in loader:
            labels = labels.float().unsqueeze(1)
            logits = model(images)
            loss = criterion(logits, labels)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * images.size(0)
            correct += ((torch.sigmoid(logits) >= 0.5).float() == labels).sum().item()
            n += images.size(0)
    return total_loss / n, correct / n


def train(model, optimizer, criterion, train_loader, eval_loader, epochs, label):
    history = {"train_loss": [], "train_accuracy": [], "evaluation_loss": [], "evaluation_accuracy": []}
    for epoch in range(1, epochs + 1):
        tl, ta = run_epoch(model, train_loader, criterion, optimizer)
        el, ea = run_epoch(model, eval_loader, criterion)
        for k, v in zip(history, (tl, ta, el, ea)):
            history[k].append(v)
        print(f"[{label}] epoch {epoch:2d}: train_loss={tl:.4f} train_acc={ta:.4f} "
              f"eval_loss={el:.4f} eval_acc={ea:.4f}", flush=True)
    return history


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--epochs", type=int, default=10)
    args = parser.parse_args()

    set_determinism()
    device = torch.device("cpu")

    base_tf = transforms.Compose([
        transforms.Resize((200, 200), interpolation=InterpolationMode.BILINEAR),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    aug_tf = transforms.Compose([
        transforms.Resize((200, 200), interpolation=InterpolationMode.BILINEAR),
        transforms.RandomRotation(50, interpolation=InterpolationMode.NEAREST),
        transforms.RandomResizedCrop(200, scale=(0.9, 1.0), ratio=(0.9, 1.1),
                                     interpolation=InterpolationMode.BILINEAR),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])

    train_ds = datasets.ImageFolder(f"{args.data_dir}/train", transform=base_tf)
    eval_ds = datasets.ImageFolder(f"{args.data_dir}/test", transform=base_tf)
    print("classes:", train_ds.class_to_idx, "train:", len(train_ds), "eval:", len(eval_ds))

    train_loader = DataLoader(train_ds, batch_size=20, shuffle=True, num_workers=0,
                              generator=torch.Generator().manual_seed(SEED))
    eval_loader = DataLoader(eval_ds, batch_size=20, shuffle=False, num_workers=0)

    model = HairModel().to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.002, momentum=0.8)
    n_params = sum(p.numel() for p in model.parameters())
    print("Q2 total parameters:", n_params)

    hist_base = train(model, optimizer, criterion, train_loader, eval_loader, args.epochs, "baseline")
    with open("history_baseline.json", "w") as f:
        json.dump(hist_base, f, indent=2)

    # Augmented phase: same model and optimizer, new training transform only.
    train_ds.transform = aug_tf
    hist_aug = train(model, optimizer, criterion, train_loader, eval_loader, args.epochs, "augmented")
    with open("history_augmented.json", "w") as f:
        json.dump(hist_aug, f, indent=2)

    print()
    print("Q1 loss: nn.BCEWithLogitsLoss()")
    print("Q2 parameters:", n_params)
    print("Q3 median baseline train_accuracy:", round(float(np.median(hist_base["train_accuracy"])), 2))
    print("Q4 std baseline train_loss:", round(float(np.std(hist_base["train_loss"], ddof=0)), 3))
    print("Q5 mean augmented evaluation_loss:", round(float(np.mean(hist_aug["evaluation_loss"])), 3))
    print("Q6 mean augmented evaluation_accuracy (last 5):",
          round(float(np.mean(hist_aug["evaluation_accuracy"][5:])), 2))


if __name__ == "__main__":
    main()
