# 3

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
from torch.ao.quantization import (
    DeQuantStub,
    QuantStub,
    convert,
    get_default_qconfig,
    prepare,
)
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


class QuantizableFashionMLP(nn.Module):
    def __init__(self, input_dim: int = 784, hidden_dim: int = 128, num_classes: int = 10):
        super().__init__()
        self.quant = QuantStub()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_dim, num_classes)
        self.dequant = DeQuantStub()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.quant(x)
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        return self.dequant(x)


def train_model(model: nn.Module, X_train: np.ndarray, y_train: np.ndarray, epochs: int = 5) -> nn.Module:
    model.train()
    x_t = torch.tensor(X_train, dtype=torch.float32)
    y_t = torch.tensor(y_train, dtype=torch.long)
    loader = DataLoader(TensorDataset(x_t, y_t), batch_size=128, shuffle=True)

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


def calibrate_and_quantize_static(
    fp32_model: nn.Module, X_calib: np.ndarray, backend: str
) -> nn.Module:
    torch.backends.quantized.engine = backend
    model_to_quantize = QuantizableFashionMLP()
    model_to_quantize.load_state_dict(fp32_model.state_dict())
    model_to_quantize.eval()

    model_to_quantize.qconfig = get_default_qconfig(backend)  # type: ignore[assignment]
    prepared = prepare(model_to_quantize, inplace=False)

    calib_tensor = torch.tensor(X_calib, dtype=torch.float32)
    with torch.no_grad():
        prepared(calib_tensor)

    quantized_model = convert(prepared, inplace=False)
    quantized_model.eval()
    return quantized_model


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

    fp32_model = train_model(QuantizableFashionMLP(), X_train, y_train, epochs=5)
    fp32_acc = evaluate_accuracy(fp32_model, X_test, y_test)
    fp32_size_mb = measure_serialized_size_mb(fp32_model)

    single_sample = torch.tensor(X_test[:1], dtype=torch.float32)
    batch_sample = torch.tensor(X_test[:128], dtype=torch.float32)

    fp32_single_ms = benchmark_median_ms(lambda: fp32_model(single_sample), repeats=100)
    fp32_batch_ms = benchmark_median_ms(lambda: fp32_model(batch_sample), repeats=10)

    # Sample 500 random training images reproducibly
    calib_indices = np.random.choice(len(X_train), size=500, replace=False)
    X_calib = X_train[calib_indices]

    backend = select_backend()
    static_q_model = calibrate_and_quantize_static(fp32_model, X_calib, backend=backend)
    static_acc = evaluate_accuracy(static_q_model, X_test, y_test)
    static_size_mb = measure_serialized_size_mb(static_q_model)

    static_single_ms = benchmark_median_ms(lambda: static_q_model(single_sample), repeats=100)
    static_batch_ms = benchmark_median_ms(lambda: static_q_model(batch_sample), repeats=10)

    rows = [
        {
            "model": "fp32_baseline",
            "backend": backend,
            "calibration_samples": 0,
            "accuracy": fp32_acc,
            "size_mb": fp32_size_mb,
            "single_sample_infer_median_ms": fp32_single_ms,
            "batch_128_infer_median_ms": fp32_batch_ms,
        },
        {
            "model": "static_int8",
            "backend": backend,
            "calibration_samples": 500,
            "accuracy": static_acc,
            "size_mb": static_size_mb,
            "single_sample_infer_median_ms": static_single_ms,
            "batch_128_infer_median_ms": static_batch_ms,
        },
    ]

    for r in rows:
        print(
            f"{r['model']:15s} | backend={r['backend']} | calib={r['calibration_samples']} | "
            f"acc={r['accuracy']:.4f} | size={r['size_mb']:.4f} MB | "
            f"1-sample={r['single_sample_infer_median_ms']:.4f} ms | "
            f"batch128={r['batch_128_infer_median_ms']:.4f} ms"
        )

    out_csv = os.path.join(results_dir, "task3_static_quantization.csv")
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"Saved results to {out_csv}")


if __name__ == "__main__":
    main()