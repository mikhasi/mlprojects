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


EPOCHS = 5
MICRO_BATCH_SIZE = 64
ACCUM_STEPS = 4
EFFECTIVE_BATCH_SIZE = MICRO_BATCH_SIZE * ACCUM_STEPS  # 256


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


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
    test_loader = DataLoader(test_ds, batch_size=256, shuffle=False, num_workers=num_workers, pin_memory=pin)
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


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: torch.device,
    accum_steps: int = 1,
) -> tuple[float, float, float]:
    model.train()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()

    total_loss = 0.0
    correct = 0
    total = 0

    optimizer.zero_grad()
    num_batches = len(loader)

    for step_idx, (inputs, targets) in enumerate(loader):
        inputs, targets = inputs.to(device), targets.to(device)
        outputs = model(inputs)
        raw_loss = criterion(outputs, targets)

        # Scale loss so gradients match an average over `accum_steps` micro-batches
        # Handle trailing partial accumulation window cleanly at end of epoch
        remaining = num_batches - (step_idx - (step_idx % accum_steps))
        active_steps = min(accum_steps, remaining)
        scaled_loss = raw_loss / active_steps
        scaled_loss.backward()

        is_accum_boundary = ((step_idx + 1) % accum_steps == 0) or ((step_idx + 1) == num_batches)
        if is_accum_boundary:
            optimizer.step()
            optimizer.zero_grad()

        total_loss += raw_loss.item() * inputs.size(0)
        correct += (outputs.argmax(dim=1) == targets).sum().item()
        total += targets.size(0)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - t0
    return total_loss / total, correct / total, elapsed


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


def benchmark_epoch_median(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: torch.device,
    accum_steps: int,
) -> float:
    model_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    opt_state = optimizer.state_dict()

    # Warm up once
    _ = run_epoch(model, loader, criterion, optimizer, device, accum_steps=accum_steps)

    # Repeat 5 times and take median
    times = []
    for _ in range(5):
        model.load_state_dict(model_state)
        optimizer.load_state_dict(opt_state)
        _, _, dt = run_epoch(model, loader, criterion, optimizer, device, accum_steps=accum_steps)
        times.append(dt)

    model.load_state_dict(model_state)
    optimizer.load_state_dict(opt_state)
    return statistics.median(times)


def plot_grad_accum_comparison(bs256_hist: dict, accum_hist: dict, out_path: Path) -> None:
    epochs_axis = np.arange(1, EPOCHS + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

    ax1.plot(epochs_axis, [l for l in bs256_hist["test_loss"]], marker="o", label="Batch 256 (accum=1)")
    ax1.plot(epochs_axis, [l for l in accum_hist["test_loss"]], marker="s", label="Batch 64 x accum 4")
    ax1.set_title("Test Loss Trajectory")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Test Loss")
    ax1.set_xticks(epochs_axis)
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.legend()

    ax2.plot(epochs_axis, [a * 100.0 for a in bs256_hist["test_acc"]], marker="o", label="Batch 256 (accum=1)")
    ax2.plot(epochs_axis, [a * 100.0 for a in accum_hist["test_acc"]], marker="s", label="Batch 64 x accum 4")
    ax2.set_title("Test Accuracy Trajectory")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Test Accuracy (%)")
    ax2.set_xticks(epochs_axis)
    ax2.grid(True, linestyle="--", alpha=0.5)
    ax2.legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def train_variant(
    batch_size: int,
    accum_steps: int,
    num_workers: int,
    lr: float,
    num_classes: int,
    seed: int,
    device: torch.device,
) -> dict:
    set_seed(seed)
    train_loader, test_loader = load_or_download_data(batch_size=batch_size, num_workers=num_workers)
    model = FashionCNN(num_classes=num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    median_epoch_sec = benchmark_epoch_median(
        model, train_loader, criterion, optimizer, device, accum_steps=accum_steps
    )

    # Reset seed & re-create fresh model/optimizer for clean 5-epoch training curves
    set_seed(seed)
    train_loader, test_loader = load_or_download_data(batch_size=batch_size, num_workers=num_workers)
    model = FashionCNN(num_classes=num_classes).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)

    train_loss_hist, test_loss_hist, test_acc_hist = [], [], []
    for epoch in range(1, EPOCHS + 1):
        tr_loss, _, _ = run_epoch(model, train_loader, criterion, optimizer, device, accum_steps=accum_steps)
        te_loss, te_acc = evaluate(model, test_loader, criterion, device)
        train_loss_hist.append(tr_loss)
        test_loss_hist.append(te_loss)
        test_acc_hist.append(te_acc)
        print(
            f"  Epoch {epoch}/{EPOCHS} | train_loss={tr_loss:.4f} | "
            f"test_loss={te_loss:.4f} | test_acc={te_acc * 100:.2f}%"
        )

    return {
        "train_loss": train_loss_hist,
        "test_loss": test_loss_hist,
        "test_acc": test_acc_hist,
        "final_test_acc": test_acc_hist[-1],
        "final_test_loss": test_loss_hist[-1],
        "median_epoch_sec": median_epoch_sec,
    }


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
    num_classes = int(cfg.get("model", {}).get("num_classes", 10))

    print(f"\n--- True Batch Size {EFFECTIVE_BATCH_SIZE} (accum_steps=1) ---")
    bs256 = train_variant(
        batch_size=EFFECTIVE_BATCH_SIZE,
        accum_steps=1,
        num_workers=num_workers,
        lr=lr,
        num_classes=num_classes,
        seed=seed,
        device=device,
    )

    print(f"\n--- Micro-Batch {MICRO_BATCH_SIZE} x Accum {ACCUM_STEPS} (effective batch={EFFECTIVE_BATCH_SIZE}) ---")
    accum256 = train_variant(
        batch_size=MICRO_BATCH_SIZE,
        accum_steps=ACCUM_STEPS,
        num_workers=num_workers,
        lr=lr,
        num_classes=num_classes,
        seed=seed,
        device=device,
    )

    acc_diff_pp = abs(bs256["final_test_acc"] - accum256["final_test_acc"]) * 100.0
    loss_diff = abs(bs256["final_test_loss"] - accum256["final_test_loss"])

    print("\n=== Gradient Accumulation Equivalence Check ===")
    print(f"Batch 256        : final_test_acc={bs256['final_test_acc'] * 100:.2f}%, final_test_loss={bs256['final_test_loss']:.4f}, median_epoch={bs256['median_epoch_sec']:.4f}s")
    print(f"Batch 64 (x4 acc): final_test_acc={accum256['final_test_acc'] * 100:.2f}%, final_test_loss={accum256['final_test_loss']:.4f}, median_epoch={accum256['median_epoch_sec']:.4f}s")
    print(f"Abs accuracy gap : {acc_diff_pp:.2f} percentage points | Abs test loss gap: {loss_diff:.4f}")

    results_dir = (script_dir / "../results").resolve()
    results_dir.mkdir(parents=True, exist_ok=True)
    plot_path = results_dir / "grad_accum_study.png"
    plot_grad_accum_comparison(bs256, accum256, plot_path)
    print(f"Saved plot to: {plot_path}")


if __name__ == "__main__":
    main()