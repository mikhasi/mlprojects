import json
import os
import random
import time
from statistics import median

import numpy as np
import warnings
warnings.filterwarnings(
    "ignore",
    message=".*pynvml package is deprecated.*",
    category=FutureWarning
)
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


def get_paths():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    root_dir = os.path.abspath(os.path.join(script_dir, "../../"))
    data_dir = os.path.join(root_dir, "data")
    results_dir = os.path.join(script_dir, "../results")
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)
    return data_dir, results_dir


def load_or_download_data(data_dir: str, batch_size: int = 128):
    processed_dir = os.path.join(data_dir, "FashionMNIST", "processed")
    missing = not os.path.exists(os.path.join(processed_dir, "training.pt"))

    if missing:
        print(f"Dataset missing in {data_dir}. Downloading Fashion-MNIST...")
    else:
        print(f"Loading Fashion-MNIST from local {data_dir}")

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.2860,), (0.3530,)),
    ])
    train_ds = datasets.FashionMNIST(data_dir, train=True, transform=transform, download=missing)
    test_ds = datasets.FashionMNIST(data_dir, train=False, transform=transform, download=missing)

    return (
        DataLoader(train_ds, batch_size=batch_size, shuffle=True),
        DataLoader(test_ds, batch_size=batch_size, shuffle=False),
        test_ds,
    )


class OversizedFashionCNN(nn.Module):

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((2, 2)),
            nn.Flatten(),
            nn.Linear(256 * 2 * 2, 560),
            nn.ReLU(),
            nn.Linear(560, 128),
            nn.ReLU(),
            nn.Linear(128, 10),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def median_latency_ms(model: nn.Module, x: torch.Tensor, device: torch.device, repeats: int) -> float:
    model.eval()
    x = x.to(device)
    times_ms = []
    with torch.no_grad():
        _ = model(x)  # 1 warmup run
        if device.type == "cuda":
            torch.cuda.synchronize(device)

        for _ in range(repeats):
            t0 = time.perf_counter()
            _ = model(x)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            times_ms.append((time.perf_counter() - t0) * 1000.0)

    return round(float(median(times_ms)), 4)


def main():
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir, results_dir = get_paths()
    train_loader, test_loader, test_ds = load_or_download_data(data_dir)

    model = OversizedFashionCNN().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(1, 6):
        model.train()
        total_loss = 0.0
        seen = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * y.size(0)
            seen += y.size(0)
        print(f"Epoch {epoch}/5 - loss: {total_loss / seen:.4f}")

    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(device), y.to(device)
            correct += (model(x).argmax(dim=1) == y).sum().item()
            total += y.size(0)

    ckpt_path = os.path.join(results_dir, "oversized_cnn.pt")
    torch.save(model.state_dict(), ckpt_path)

    single_x, _ = test_ds[0]
    batch_x, _ = next(iter(test_loader))

    metrics = {
        "model": "OversizedFashionCNN",
        "device": str(device),
        "test_accuracy_pct": round(100.0 * correct / total, 4),
        "parameters": sum(p.numel() for p in model.parameters()),
        "model_size_mb": round(os.path.getsize(ckpt_path) / (1024 ** 2), 4),
        "single_sample_median_latency_ms": median_latency_ms(model, single_x.unsqueeze(0), device, 100),
        "batch_median_latency_ms": median_latency_ms(model, batch_x, device, 10),
    }

    out_path = os.path.join(results_dir, "baseline_cnn_metrics.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()