import json
import os
import random
import statistics
import time
from pathlib import Path

import mlflow
import numpy as np
import warnings
warnings.filterwarnings(
    "ignore",
    message=".*pynvml package is deprecated.*",
    category=FutureWarning
)
import torch
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import yaml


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

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return train_loader, test_loader, test_ds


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


def run_epoch(model, loader, criterion, optimizer, device) -> tuple[float, float, float]:
    model.train()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()

    loss_sum, correct, total = 0.0, 0, 0
    for inputs, targets in loader:
        inputs, targets = inputs.to(device), targets.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()

        loss_sum += loss.item() * inputs.size(0)
        correct += (outputs.argmax(dim=1) == targets).sum().item()
        total += targets.size(0)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return loss_sum / total, correct / total, time.perf_counter() - t0


def evaluate(model, loader, criterion, device) -> tuple[float, float]:
    model.eval()
    loss_sum, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss_sum += loss.item() * inputs.size(0)
            correct += (outputs.argmax(dim=1) == targets).sum().item()
            total += targets.size(0)
    return loss_sum / total, correct / total


def flatten_dict(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        key = f"{prefix}.{k}" if prefix else str(k)
        if isinstance(v, dict):
            out.update(flatten_dict(v, key))
        else:
            out[key] = v
    return out


def main() -> None:
    script_dir = Path(__file__).resolve().parent
    cfg_path = script_dir.parent / "config.yaml"
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    seed = int(cfg.get("seed", 42))
    set_seed(seed)

    dev_cfg = cfg.get("device", "auto")
    device = torch.device("cuda" if (dev_cfg == "auto" and torch.cuda.is_available()) or dev_cfg == "cuda" else "cpu")

    train_loader, test_loader, test_ds = load_or_download_data(
        batch_size=int(cfg["data"]["batch_size"]),
        num_workers=int(cfg["data"]["num_workers"]),
    )

    model = FashionCNN().to(device)
    criterion = nn.CrossEntropyLoss()
    lr = float(cfg["training"]["learning_rate"])
    opt_name = str(cfg["training"].get("optimizer", "adam")).lower()
    optimizer = optim.SGD(model.parameters(), lr=lr, momentum=0.9) if opt_name == "sgd" else optim.Adam(model.parameters(), lr=lr)

    ckpt_path = (script_dir.parent / "results" / cfg["checkpoint"]["dir"] / cfg["checkpoint"]["filename"]).resolve()
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    mlflow_cfg = cfg.get("mlflow", {})
    if mlflow_cfg.get("tracking_uri"):
        mlflow.set_tracking_uri(mlflow_cfg["tracking_uri"])
    mlflow.set_experiment(mlflow_cfg.get("experiment_name", "lab_fashion_cnn"))

    epochs = int(cfg["training"]["epochs"])
    repeats = max(5, int(cfg.get("timing", {}).get("epoch_repeats", 5)))
    single_repeats = max(100, int(cfg.get("timing", {}).get("single_sample_repeats", 100)))

    best_acc = -1.0
    epoch_medians = []

    with mlflow.start_run(run_name=mlflow_cfg.get("run_name")):
        mlflow.log_params(flatten_dict(cfg))

        for epoch in range(1, epochs + 1):
            _ = run_epoch(model, train_loader, criterion, optimizer, device)
            runs = [run_epoch(model, train_loader, criterion, optimizer, device) for _ in range(repeats)]
            tr_loss, tr_acc, _ = runs[-1]
            median_sec = statistics.median(r[2] for r in runs)
            epoch_medians.append(median_sec)

            te_loss, te_acc = evaluate(model, test_loader, criterion, device)
            mlflow.log_metrics(
                {
                    "train_loss": tr_loss,
                    "train_acc": tr_acc,
                    "test_loss": te_loss,
                    "test_acc": te_acc,
                    "epoch_median_time_sec": median_sec,
                },
                step=epoch,
            )
            print(f"Epoch {epoch}/{epochs} | test_acc={te_acc:.4f} | median_epoch={median_sec:.3f}s")

            if te_acc > best_acc:
                best_acc = te_acc
                torch.save({"epoch": epoch, "model_state_dict": model.state_dict(), "test_acc": te_acc}, ckpt_path)

        sample_x = test_ds[0][0].unsqueeze(0).to(device)
        model.eval()
        with torch.no_grad():
            _ = model(sample_x)
            if device.type == "cuda":
                torch.cuda.synchronize(device)

            latencies_ms = []
            for _ in range(single_repeats):
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                t0 = time.perf_counter()
                _ = model(sample_x)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        single_sample_ms = statistics.median(latencies_ms)
        overall_median_sec = statistics.median(epoch_medians)

        mlflow.log_metrics({
            "best_test_acc": best_acc,
            "overall_median_epoch_time_sec": overall_median_sec,
            "single_sample_median_latency_ms": single_sample_ms,
        })

        results_dir = (script_dir / "../results").resolve()
        results_dir.mkdir(parents=True, exist_ok=True)
        summary_path = results_dir / "run_summary.json"
        summary = {
            "seed": seed,
            "device": str(device),
            "best_test_acc": best_acc,
            "overall_median_epoch_time_sec": overall_median_sec,
            "single_sample_median_latency_ms": single_sample_ms,
            "checkpoint_path": str(ckpt_path),
        }
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

        mlflow.log_artifact(str(ckpt_path), artifact_path="checkpoints")
        mlflow.log_artifact(str(cfg_path), artifact_path="config")
        mlflow.log_artifact(str(summary_path), artifact_path="reports")
        print(f"Saved summary to {summary_path} | single_sample_median={single_sample_ms:.4f} ms")


if __name__ == "__main__":
    main()