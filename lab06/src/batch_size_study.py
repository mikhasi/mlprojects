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


BATCH_SIZES = [32, 64, 128, 256, 512]
EPOCHS = 5


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_peak_memory_mb(device: torch.device) -> float:
    if device.type == "cuda":
        return torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
    try:
        import psutil
        info = psutil.Process(os.getpid()).memory_info()
        peak = getattr(info, "peak_wset", getattr(info, "rss", 0))
        return peak / (1024.0 * 1024.0)
    except ImportError:
        return 0.0


def load_or_download_data(batch_size: int, num_workers: int = 2):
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
    return train_loader, test_loader, len(train_ds)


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


def evaluate_accuracy(model, loader, device) -> float:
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
    num_workers = int(cfg.get("data", {}).get("num_workers", 2))
    lr = float(cfg.get("training", {}).get("learning_rate", 0.001))

    throughputs = []
    peak_mems = []
    accuracies = []

    for bs in BATCH_SIZES:
        set_seed(seed)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        train_loader, test_loader, n_samples = load_or_download_data(bs, num_workers=num_workers)
        model = FashionCNN().to(device)
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=lr)

        # Train for 5 epochs
        for _ in range(EPOCHS):
            _ = train_one_epoch(model, train_loader, criterion, optimizer, device)

        acc = evaluate_accuracy(model, test_loader, device)

        # Warm up once, then repeat 5 times and take median throughput (samples/s)
        _ = train_one_epoch(model, train_loader, criterion, optimizer, device)
        epoch_times = [train_one_epoch(model, train_loader, criterion, optimizer, device) for _ in range(5)]
        median_time = statistics.median(epoch_times)
        throughput = n_samples / median_time
        peak_mem = get_peak_memory_mb(device)

        throughputs.append(throughput)
        peak_mems.append(peak_mem)
        accuracies.append(acc * 100.0)

        print(f"bs={bs:3d} | throughput={throughput:8.1f} samples/s | peak_mem={peak_mem:.1f} MB | acc={acc * 100:.2f}%")

    results_dir = (script_dir / "../results").resolve()
    results_dir.mkdir(parents=True, exist_ok=True)
    plot_path = results_dir / "batch_size_study.png"

    x = np.arange(len(BATCH_SIZES))
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14, 4))

    ax1.plot(x, throughputs, marker="o")
    ax1.set_xticks(x)
    ax1.set_xticklabels([str(b) for b in BATCH_SIZES])
    ax1.set_title("Throughput (samples/s)")
    ax1.set_xlabel("Batch Size")

    ax2.plot(x, peak_mems, marker="s")
    ax2.set_xticks(x)
    ax2.set_xticklabels([str(b) for b in BATCH_SIZES])
    ax2.set_title("Peak Memory (MB)")
    ax2.set_xlabel("Batch Size")

    ax3.plot(x, accuracies, marker="^")
    ax3.set_xticks(x)
    ax3.set_xticklabels([str(b) for b in BATCH_SIZES])
    ax3.set_title("Test Accuracy After 5 Epochs (%)")
    ax3.set_xlabel("Batch Size")

    fig.tight_layout()
    fig.savefig(plot_path, dpi=200)
    plt.close(fig)
    print(f"Saved plot to {plot_path}")


if __name__ == "__main__":
    main()