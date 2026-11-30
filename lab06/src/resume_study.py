import os
import random
import statistics
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import warnings
warnings.filterwarnings(
    "ignore",
    message=".*pynvml package is deprecated.*",
    category=FutureWarning
)
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import yaml


TOTAL_EPOCHS = 6
INTERRUPT_EPOCH = 3


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_or_download_data(batch_size: int = 128, num_workers: int = 2):
    script_dir = os.path.dirname(os.path.abspath(__file__))
    root_dir = os.path.abspath(os.path.join(script_dir, "../../"))
    data_dir = os.path.join(root_dir, "data")
    os.makedirs(data_dir, exist_ok=True)

    fashion_dir = os.path.join(data_dir, "FashionMNIST")
    download_needed = not os.path.exists(fashion_dir)
    if download_needed:
        print(f"Dataset missing in {fashion_dir}. Downloading FashionMNIST...")
    else:
        print(f"Loading FashionMNIST from local {fashion_dir}")

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,)),
    ])
    train_ds = datasets.FashionMNIST(root=data_dir, train=True, download=download_needed, transform=transform)
    test_ds = datasets.FashionMNIST(root=data_dir, train=False, download=download_needed, transform=transform)

    pin = torch.cuda.is_available()
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=pin)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin)
    return train_loader, test_loader


class FashionCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 7 * 7, 10),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def train_one_epoch(model, loader, criterion, optimizer, device) -> float:
    model.train()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()

    for inputs, targets in loader:
        inputs, targets = inputs.to(device), targets.to(device)
        optimizer.zero_grad()
        loss = criterion(model(inputs), targets)
        loss.backward()
        optimizer.step()

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter() - t0


def evaluate_acc(model, loader, device) -> float:
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            preds = model(inputs).argmax(dim=1)
            correct += (preds == targets).sum().item()
            total += targets.size(0)
    return correct / total


def main() -> None:
    script_dir = Path(__file__).resolve().parent
    cfg_path = script_dir.parent / "config.yaml"
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    seed = int(cfg.get("seed", 42))
    device_cfg = cfg.get("device", "auto")
    device = torch.device("cuda" if (device_cfg == "auto" and torch.cuda.is_available()) or device_cfg == "cuda" else "cpu")
    batch_size = int(cfg.get("data", {}).get("batch_size", 128))
    num_workers = int(cfg.get("data", {}).get("num_workers", 2))
    lr = float(cfg.get("training", {}).get("learning_rate", 0.001))

    train_loader, test_loader = load_or_download_data(batch_size=batch_size, num_workers=num_workers)
    criterion = nn.CrossEntropyLoss()

    # 1. Uninterrupted 6-epoch run
    set_seed(seed)
    base_model = FashionCNN().to(device)
    base_opt = optim.Adam(base_model.parameters(), lr=lr)
    unint_accs = []
    for epoch in range(1, TOTAL_EPOCHS + 1):
        _ = train_one_epoch(base_model, train_loader, criterion, base_opt, device)
        acc = evaluate_acc(base_model, test_loader, device)
        unint_accs.append(acc * 100.0)
        print(f"[Uninterrupted] Epoch {epoch}/{TOTAL_EPOCHS} | acc={acc * 100:.2f}%")

    # 2. Train to epoch 3, save checkpoint, then resume through epoch 6
    set_seed(seed)
    model = FashionCNN().to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    ckpt_path = script_dir / "checkpoints" / "ckpt_epoch3.pt"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    resumed_accs = []
    for epoch in range(1, INTERRUPT_EPOCH + 1):
        _ = train_one_epoch(model, train_loader, criterion, optimizer, device)
        acc = evaluate_acc(model, test_loader, device)
        resumed_accs.append(acc * 100.0)
        print(f"[Before Stop] Epoch {epoch}/{TOTAL_EPOCHS} | acc={acc * 100:.2f}%")

    torch.save({
        "epoch": INTERRUPT_EPOCH,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
    }, ckpt_path)
    print(f"Stopped & saved checkpoint at epoch {INTERRUPT_EPOCH}: {ckpt_path}")

    # Reload checkpoint into fresh model/optimizer
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = FashionCNN().to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    model.load_state_dict(ckpt["model_state"])
    optimizer.load_state_dict(ckpt["optimizer_state"])

    # Warm up once, then repeat 5 times for median epoch time
    _ = train_one_epoch(model, train_loader, criterion, optimizer, device)
    # Restore clean epoch-3 checkpoint state before running epochs 4-6
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    optimizer.load_state_dict(ckpt["optimizer_state"])

    epoch_times = []
    for epoch in range(ckpt["epoch"] + 1, TOTAL_EPOCHS + 1):
        # 5 timed repeats per epoch for median reporting
        repeats_dt = []
        for _ in range(5):
            snap_m = {k: v.detach().clone() for k, v in model.state_dict().items()}
            snap_o = optimizer.state_dict()
            repeats_dt.append(train_one_epoch(model, train_loader, criterion, optimizer, device))
            if len(repeats_dt) < 5:
                model.load_state_dict(snap_m)
                optimizer.load_state_dict(snap_o)
        acc = evaluate_acc(model, test_loader, device)
        resumed_accs.append(acc * 100.0)
        print(f"[Resumed] Epoch {epoch}/{TOTAL_EPOCHS} | acc={acc * 100:.2f}% | median_epoch={statistics.median(repeats_dt):.4f}s")

    results_dir = (script_dir / "../results").resolve()
    results_dir.mkdir(parents=True, exist_ok=True)
    plot_path = results_dir / "resume_checkpoint_study.png"

    epochs_x = np.arange(1, TOTAL_EPOCHS + 1)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(epochs_x, unint_accs, marker="o", label="Uninterrupted")
    ax.plot(epochs_x, resumed_accs, marker="s", linestyle="--", label="Resume from Epoch 3")
    ax.axvline(INTERRUPT_EPOCH, color="gray", linestyle=":", label="Checkpoint @ Epoch 3")
    ax.set_title("Test Accuracy Across Checkpoint Resume")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Test Accuracy (%)")
    ax.set_xticks(epochs_x)
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend()

    fig.tight_layout()
    fig.savefig(plot_path, dpi=200)
    plt.close(fig)
    print(f"Saved plot to {plot_path}")


if __name__ == "__main__":
    main()