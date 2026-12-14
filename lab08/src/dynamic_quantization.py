# 2

import os
import platform
import random
import tempfile
import time
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings(
    "ignore",
    message=".*pynvml package is deprecated.*",
    category=FutureWarning
)
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from torch.ao.quantization import quantize_dynamic
from torchvision import datasets, transforms


def set_seeds(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_or_download_data():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    root_dir = os.path.abspath(os.path.join(script_dir, "../../"))

    data_dir = os.path.join(root_dir, "data")
    os.makedirs(data_dir, exist_ok=True)
    fmnist_marker = os.path.join(data_dir, "FashionMNIST")

    download_needed = not os.path.exists(fmnist_marker)
    if download_needed:
        print(f"Dataset missing in {data_dir}. Downloading Fashion-MNIST...")
    else:
        print(f"Loading Fashion-MNIST from local {data_dir}")

    transform = transforms.ToTensor()
    train_ds = datasets.FashionMNIST(
        root=data_dir, train=True, download=download_needed, transform=transform
    )
    test_ds = datasets.FashionMNIST(
        root=data_dir, train=False, download=download_needed, transform=transform
    )

    X_train = train_ds.data.numpy().reshape(-1, 28 * 28).astype(np.float32) / 255.0
    y_train = train_ds.targets.numpy()
    X_test = test_ds.data.numpy().reshape(-1, 28 * 28).astype(np.float32) / 255.0
    y_test = test_ds.targets.numpy()
    return X_train, y_train, X_test, y_test


class FashionMLP(nn.Module):
    def __init__(self, input_dim: int = 784, hidden_dim: int = 128, num_classes: int = 10):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.relu(self.fc1(x)))


def train_model(model: nn.Module, X_train: np.ndarray, y_train: np.ndarray, epochs: int = 5) -> nn.Module:
    model.train()
    x_t = torch.tensor(X_train, dtype=torch.float32)
    y_t = torch.tensor(y_train, dtype=torch.long)
    dataset = TensorDataset(x_t, y_t)
    loader = DataLoader(dataset, batch_size=128, shuffle=True)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    for _ in range(epochs):
        for bx, by in loader:
            optimizer.zero_grad()
            loss = criterion(model(bx), by)
            loss.backward()
            optimizer.step()

    model.eval()
    return model


def evaluate_accuracy(model: nn.Module, X_test: np.ndarray, y_test: np.ndarray) -> float:
    model.eval()
    x_t = torch.tensor(X_test, dtype=torch.float32)
    with torch.no_grad():
        preds = model(x_t).argmax(dim=1).numpy()
    return float((preds == y_test).mean())


def measure_serialized_size_mb(model: nn.Module) -> float:
    with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as tmp:
        tmp_path = tmp.name
    try:
        torch.save(model.state_dict(), tmp_path)
        size_bytes = os.path.getsize(tmp_path)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
    return size_bytes / (1024.0 * 1024.0)


def benchmark_median_ms(fn, repeats: int = 100) -> float:
    fn()  # Warm up once
    times_ms = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        times_ms.append((time.perf_counter() - start) * 1000.0)
    return float(np.median(times_ms))


def select_backend() -> str:
    machine = platform.machine().lower()
    if "arm" in machine or "aarch64" in machine:
        return "qnnpack"
    return "fbgemm"


def main():
    set_seeds(42)
    X_train, y_train, X_test, y_test = load_or_download_data()

    script_dir = os.path.dirname(os.path.abspath(__file__))
    root_dir = os.path.abspath(os.path.join(script_dir, "../../"))
    results_dir = os.path.join(script_dir, "../", "results")
    os.makedirs(results_dir, exist_ok=True)

    fp32_model = train_model(FashionMLP(), X_train, y_train, epochs=5)
    fp32_acc = evaluate_accuracy(fp32_model, X_test, y_test)
    fp32_size_mb = measure_serialized_size_mb(fp32_model)

    single_sample = torch.tensor(X_test[:1], dtype=torch.float32)
    batch_sample = torch.tensor(X_test[:128], dtype=torch.float32)

    fp32_single_ms = benchmark_median_ms(
        lambda: fp32_model(single_sample), repeats=100
    )
    fp32_batch_ms = benchmark_median_ms(
        lambda: fp32_model(batch_sample), repeats=10
    )

    backend = select_backend()
    torch.backends.quantized.engine = backend
    active_backend = torch.backends.quantized.engine

    q_model = quantize_dynamic(
        fp32_model, {nn.Linear}, dtype=torch.qint8, inplace=False
    )
    q_model.eval()
    q_acc = evaluate_accuracy(q_model, X_test, y_test)
    q_size_mb = measure_serialized_size_mb(q_model)

    q_single_ms = benchmark_median_ms(
        lambda: q_model(single_sample), repeats=100
    )
    q_batch_ms = benchmark_median_ms(
        lambda: q_model(batch_sample), repeats=10
    )

    rows = [
        {
            "model": "fp32_baseline",
            "backend": active_backend,
            "accuracy": fp32_acc,
            "size_mb": fp32_size_mb,
            "single_sample_infer_median_ms": fp32_single_ms,
            "batch_128_infer_median_ms": fp32_batch_ms,
        },
        {
            "model": "dynamic_int8",
            "backend": active_backend,
            "accuracy": q_acc,
            "size_mb": q_size_mb,
            "single_sample_infer_median_ms": q_single_ms,
            "batch_128_infer_median_ms": q_batch_ms,
        },
    ]

    for r in rows:
        print(
            f"{r['model']:15s} | backend={r['backend']} | acc={r['accuracy']:.4f} | "
            f"size={r['size_mb']:.4f} MB | 1-sample={r['single_sample_infer_median_ms']:.4f} ms | "
            f"batch128={r['batch_128_infer_median_ms']:.4f} ms"
        )

    out_csv = os.path.join(results_dir, "task2_dynamic_quantization.csv")
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"Saved results to {out_csv}")


if __name__ == "__main__":
    main()