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
WORKER_COUNTS = [0, 1, 2, 4, 8]


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_or_download_data(batch_size: int = 128, num_workers: int = 0, pin_memory: bool = False) -> DataLoader:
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
    return DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory and torch.cuda.is_available(),
    )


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


def run_one_epoch(model, loader, criterion, optimizer, device) -> float:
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


def profile_epoch_stages(model, loader, criterion, optimizer, device) -> dict[str, float | str]:
    model.train()
    activities = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if device.type == "cuda" else [])
    stage_us = {stage: 0.0 for stage in STAGES}

    with profile(activities=activities) as prof:
        data_iter = iter(loader)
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
    shares: dict[str, float | str] = {
        s: (stage_us[s] / total_us * 100.0) if total_us > 0 else 0.0 for s in STAGES
    }
    bottleneck = max(STAGES, key=lambda s: float(shares[s]))
    shares["bottleneck_stage"] = bottleneck
    shares["bottleneck_share_pct"] = float(shares[bottleneck])
    return shares


def plot_results(results: list[dict[str, float | str]], out_path: Path) -> None:
    workers = [int(r["num_workers"]) for r in results]
    median_times = [float(r["median_epoch_sec"]) for r in results]

    data_share = np.array([float(r["data_loading"]) for r in results])
    fwd_share = np.array([float(r["forward_pass"]) for r in results])
    bwd_share = np.array([float(r["backward_pass"]) for r in results])
    opt_share = np.array([float(r["optimizer_step"]) for r in results])

    x = np.arange(len(workers))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))

    ax1.plot(x, median_times, marker="o", linewidth=2)
    ax1.set_xticks(x)
    ax1.set_xticklabels([str(w) for w in workers])
    ax1.set_xlabel("num_workers")
    ax1.set_ylabel("Median Epoch Time (s)")
    ax1.set_title("Median Epoch Time Across num_workers")
    ax1.grid(True, linestyle="--", alpha=0.5)

    best_idx = int(np.argmin(median_times))
    ax1.scatter([x[best_idx]], [median_times[best_idx]], s=90, zorder=5)
    ax1.annotate(
        f"Fastest: w={workers[best_idx]} ({median_times[best_idx]:.3f}s)",
        xy=(x[best_idx], median_times[best_idx]),
        xytext=(0, 10),
        textcoords="offset points",
        ha="center",
        fontsize=9,
    )

    ax2.bar(x, data_share, label="Data Loading")
    ax2.bar(x, fwd_share, bottom=data_share, label="Forward Pass")
    ax2.bar(x, bwd_share, bottom=data_share + fwd_share, label="Backward Pass")
    ax2.bar(
        x,
        opt_share,
        bottom=data_share + fwd_share + bwd_share,
        label="Optimizer Step",
    )
    ax2.set_xticks(x)
    ax2.set_xticklabels([str(w) for w in workers])
    ax2.set_xlabel("num_workers")
    ax2.set_ylabel("Share of Profiled Time (%)")
    ax2.set_title("Stage Share & Bottleneck Breakdown")
    ax2.set_ylim(0, 100)
    ax2.legend(loc="upper right", fontsize=8)
    ax2.grid(True, axis="y", linestyle="--", alpha=0.4)

    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main() -> None:
    script_dir = Path(__file__).resolve().parent
    cfg_path = script_dir.parent / "config.yaml"
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    seed = int(cfg.get("seed", 42))
    set_seed(seed)

    dev_cfg = cfg.get("device", "auto")
    device = torch.device("cuda" if (dev_cfg == "auto" and torch.cuda.is_available()) or dev_cfg == "cuda" else "cpu")

    batch_size = int(cfg["data"]["batch_size"])
    pin_memory = bool(cfg["data"].get("pin_memory", True))
    repeats = max(5, int(cfg.get("profiling", {}).get("profile_repeats", 5)))
    worker_list = [int(w) for w in cfg.get("worker_sweep", WORKER_COUNTS)]
    lr = float(cfg["training"]["learning_rate"])
    opt_name = str(cfg["training"].get("optimizer", "adam")).lower()

    _ = load_or_download_data(batch_size=batch_size, num_workers=0, pin_memory=False)
    results: list[dict[str, float | str]] = []

    for w in worker_list:
        set_seed(seed)
        loader = load_or_download_data(batch_size=batch_size, num_workers=w, pin_memory=pin_memory)
        model = FashionCNN().to(device)
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.SGD(model.parameters(), lr=lr, momentum=0.9) if opt_name == "sgd" else optim.Adam(model.parameters(), lr=lr)

        _ = run_one_epoch(model, loader, criterion, optimizer, device)
        median_sec = statistics.median(run_one_epoch(model, loader, criterion, optimizer, device) for _ in range(repeats))

        stage_info = profile_epoch_stages(model, loader, criterion, optimizer, device)

        row: dict[str, float | str] = {
            "num_workers": w,
            "median_epoch_sec": median_sec,
            **stage_info,
        }
        results.append(row)
        print(
            f"workers={w:2d} | median_epoch={median_sec:.4f}s | "
            f"data={float(row['data_loading']):5.1f}% | fwd={float(row['forward_pass']):5.1f}% | "
            f"bwd={float(row['backward_pass']):5.1f}% | opt={float(row['optimizer_step']):5.1f}% | "
            f"bottleneck={row['bottleneck_stage']}"
        )

    best_row = min(results, key=lambda r: float(r["median_epoch_sec"]))
    print(
        f"Fastest: num_workers={best_row['num_workers']} "
        f"({float(best_row['median_epoch_sec']):.4f}s)"
    )

    results_dir = (script_dir / "../results").resolve()
    results_dir.mkdir(parents=True, exist_ok=True)
    plot_path = results_dir / "num_workers_bottleneck.png"
    json_path = results_dir / "num_workers_sweep.json"

    plot_results(results, plot_path)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Saved plot to {plot_path} and JSON to {json_path}")


if __name__ == "__main__":
    main()