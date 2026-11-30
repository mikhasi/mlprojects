import json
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
from torch.profiler import ProfilerActivity, profile, record_function
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import yaml


STAGES = ("data_loading", "forward_pass", "backward_pass", "optimizer_step")


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_or_download_data(batch_size: int = 128, num_workers: int = 2) -> DataLoader:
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
    return DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)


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


def run_epoch(model, loader, criterion, optimizer, device) -> float:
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


def main() -> None:
    script_dir = Path(__file__).resolve().parent
    cfg_path = script_dir.parent / "config.yaml"
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    seed = int(cfg.get("seed", 42))
    set_seed(seed)

    dev_cfg = cfg.get("device", "auto")
    device = torch.device("cuda" if (dev_cfg == "auto" and torch.cuda.is_available()) or dev_cfg == "cuda" else "cpu")

    train_loader = load_or_download_data(
        batch_size=int(cfg["data"]["batch_size"]),
        num_workers=int(cfg["data"]["num_workers"]),
    )
    model = FashionCNN().to(device)
    criterion = nn.CrossEntropyLoss()
    lr = float(cfg["training"]["learning_rate"])
    opt_name = str(cfg["training"].get("optimizer", "adam")).lower()
    optimizer = optim.SGD(model.parameters(), lr=lr, momentum=0.9) if opt_name == "sgd" else optim.Adam(model.parameters(), lr=lr)

    repeats = max(5, int(cfg.get("profiling", {}).get("profile_repeats", 5)))

    # 1 warm-up + >= 5 repeats -> median epoch time
    _ = run_epoch(model, train_loader, criterion, optimizer, device)
    median_epoch_sec = statistics.median(
        run_epoch(model, train_loader, criterion, optimizer, device) for _ in range(repeats)
    )

    # Profile one epoch with torch.profiler
    activities = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if device.type == "cuda" else [])
    stage_us = {stage: 0.0 for stage in STAGES}
    model.train()

    with profile(activities=activities) as prof:
        data_iter = iter(train_loader)
        while True:
            with record_function("data_loading"):
                try:
                    inputs, targets = next(data_iter)
                except StopIteration:
                    break
                inputs, targets = inputs.to(device), targets.to(device)

            optimizer.zero_grad()

            with record_function("forward_pass"):
                loss = criterion(model(inputs), targets)

            with record_function("backward_pass"):
                loss.backward()

            with record_function("optimizer_step"):
                optimizer.step()

    for evt in prof.key_averages():
        if evt.key in stage_us:
            stage_us[evt.key] = float(evt.cuda_time_total if device.type == "cuda" else evt.cpu_time_total)

    total_us = sum(stage_us.values())
    shares = {s: (stage_us[s] / total_us * 100.0) if total_us > 0 else 0.0 for s in STAGES}

    results_dir = (script_dir / "../results").resolve()
    results_dir.mkdir(parents=True, exist_ok=True)

    report = {
        "seed": seed,
        "device": str(device),
        "median_epoch_sec": median_epoch_sec,
        "shares_pct": shares,
    }
    report_path = results_dir / "epoch_profile.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    plot_path = results_dir / "epoch_profile_shares.png"
    labels = ["Data Loading", "Forward Pass", "Backward Pass", "Optimizer Step"]
    vals = [shares[s] for s in STAGES]
    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(labels, vals)
    ax.set_ylabel("Share of Time (%)")
    ax.set_title("One-Epoch Stage Time Share")
    ax.set_ylim(0, max(100.0, max(vals) * 1.15))
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.0, f"{v:.1f}%", ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(plot_path, dpi=200)
    plt.close(fig)

    print(f"Median epoch ({repeats} runs): {median_epoch_sec:.4f}s")
    for s in STAGES:
        print(f"  {s:15s}: {shares[s]:.2f}%")
    print(f"Saved report to {report_path} and plot to {plot_path}")


if __name__ == "__main__":
    main()