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
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau, StepLR
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import yaml


EPOCHS = 10
OPTIMIZERS = ("sgd_momentum", "adam")
SCHEDULERS = ("StepLR", "CosineAnnealingLR", "ReduceLROnPlateau")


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
    def __init__(self, num_classes: int = 10):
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
            nn.Linear(32 * 7 * 7, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def build_optimizer_and_scheduler(model: nn.Module, opt_name: str, sched_name: str, epochs: int):
    if opt_name == "sgd_momentum":
        optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
    elif opt_name == "adam":
        optimizer = optim.Adam(model.parameters(), lr=0.001)
    else:
        raise ValueError(f"Unknown optimizer: {opt_name}")

    if sched_name == "StepLR":
        scheduler = StepLR(optimizer, step_size=3, gamma=0.5)
    elif sched_name == "CosineAnnealingLR":
        scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    elif sched_name == "ReduceLROnPlateau":
        scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=1)
    else:
        raise ValueError(f"Unknown scheduler: {sched_name}")

    return optimizer, scheduler


def train_one_epoch(model: nn.Module, loader: DataLoader, criterion: nn.Module, optimizer: optim.Optimizer, device: torch.device) -> float:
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


def evaluate(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, targets)

            total_loss += loss.item() * inputs.size(0)
            correct += (outputs.argmax(dim=1) == targets).sum().item()
            total += targets.size(0)

    return total_loss / total, correct / total


def measure_median_epoch_time(model: nn.Module, loader: DataLoader, criterion: nn.Module, optimizer: optim.Optimizer, device: torch.device) -> float:
    model_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    opt_state = optimizer.state_dict()

    _ = train_one_epoch(model, loader, criterion, optimizer, device)

    times = []
    for _ in range(5):
        model.load_state_dict(model_state)
        optimizer.load_state_dict(opt_state)
        times.append(train_one_epoch(model, loader, criterion, optimizer, device))

    model.load_state_dict(model_state)
    optimizer.load_state_dict(opt_state)
    return statistics.median(times)


def plot_comparison(results: dict, out_path: Path, epochs: int) -> None:
    epoch_axis = np.arange(1, epochs + 1)
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    for col_idx, opt_name in enumerate(OPTIMIZERS):
        title_opt = "SGD + Momentum (lr=0.01)" if opt_name == "sgd_momentum" else "Adam (lr=0.001)"
        ax_acc = axes[0, col_idx]
        ax_lr = axes[1, col_idx]

        for sched_name in SCHEDULERS:
            entry = results[(opt_name, sched_name)]
            acc_pct = [a * 100.0 for a in entry["val_accs"]]
            ax_acc.plot(epoch_axis, acc_pct, marker="o", label=f"{sched_name} (final: {acc_pct[-1]:.2f}%)")
            ax_lr.plot(epoch_axis, entry["lrs"], marker="s", label=sched_name)

        ax_acc.set_title(f"{title_opt} — Validation Accuracy")
        ax_acc.set_xlabel("Epoch")
        ax_acc.set_ylabel("Validation Accuracy (%)")
        ax_acc.set_xticks(epoch_axis)
        ax_acc.grid(True, linestyle="--", alpha=0.5)
        ax_acc.legend(fontsize=8)

        ax_lr.set_title(f"{title_opt} — Learning Rate Trajectory")
        ax_lr.set_xlabel("Epoch")
        ax_lr.set_ylabel("Learning Rate")
        ax_lr.set_xticks(epoch_axis)
        ax_lr.grid(True, linestyle="--", alpha=0.5)
        ax_lr.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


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
    num_classes = int(cfg.get("model", {}).get("num_classes", 10))

    train_loader, val_loader = load_or_download_data(batch_size=batch_size, num_workers=num_workers)
    criterion = nn.CrossEntropyLoss()
    results = {}

    print(f"\nComparing LR Schedules & Optimizers over {EPOCHS} epochs on {device} (seed={seed})\n")

    for opt_name in OPTIMIZERS:
        for sched_name in SCHEDULERS:
            set_seed(seed)
            model = FashionCNN(num_classes=num_classes).to(device)
            optimizer, scheduler = build_optimizer_and_scheduler(model, opt_name, sched_name, EPOCHS)

            median_epoch_sec = measure_median_epoch_time(model, train_loader, criterion, optimizer, device)

            val_losses = []
            val_accs = []
            lrs = []

            for epoch in range(1, EPOCHS + 1):
                current_lr = optimizer.param_groups[0]["lr"]
                lrs.append(current_lr)

                _ = train_one_epoch(model, train_loader, criterion, optimizer, device)
                val_loss, val_acc = evaluate(model, val_loader, criterion, device)

                val_losses.append(val_loss)
                val_accs.append(val_acc)

                if isinstance(scheduler, ReduceLROnPlateau):
                    scheduler.step(val_loss)
                else:
                    scheduler.step()

            results[(opt_name, sched_name)] = {
                "val_losses": val_losses,
                "val_accs": val_accs,
                "lrs": lrs,
                "final_acc": val_accs[-1],
                "best_acc": max(val_accs),
                "median_epoch_sec": median_epoch_sec,
            }

            print(
                f"{opt_name:12s} + {sched_name:17s} | "
                f"final_acc={val_accs[-1] * 100:6.2f}% | "
                f"best_acc={max(val_accs) * 100:6.2f}% | "
                f"median_epoch={median_epoch_sec:.4f}s"
            )

    results_dir = (script_dir / "../results").resolve()
    results_dir.mkdir(parents=True, exist_ok=True)
    plot_path = results_dir / "lr_optimizer_study.png"
    plot_comparison(results, plot_path, EPOCHS)

    print(f"\nSaved comparison plot to: {plot_path}")


if __name__ == "__main__":
    main()