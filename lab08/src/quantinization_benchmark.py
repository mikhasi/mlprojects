# 5

import copy
import os
import platform
import random
import tempfile
import time
import matplotlib.pyplot as plt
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
import torch.nn.functional as F
import torch.nn.utils.prune as prune
from torch.utils.data import DataLoader, TensorDataset
from torch.ao.quantization import (
    DeQuantStub,
    QuantStub,
    convert,
    get_default_qconfig,
    prepare,
    quantize_dynamic,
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


class QuantizableMLP(nn.Module):
    def __init__(self, input_dim: int = 784, hidden_dim: int = 256, num_classes: int = 10):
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


def train_supervised(
    model: nn.Module, X_train: np.ndarray, y_train: np.ndarray, epochs: int = 5
) -> nn.Module:
    model.train()
    loader = DataLoader(
        TensorDataset(
            torch.tensor(X_train, dtype=torch.float32),
            torch.tensor(y_train, dtype=torch.long),
        ),
        batch_size=128,
        shuffle=True,
    )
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


def prune_and_finetune(
    base_model: nn.Module,
    X_train: np.ndarray,
    y_train: np.ndarray,
    sparsity: float = 0.5,
    finetune_epochs: int = 2,
) -> nn.Module:
    model = copy.deepcopy(base_model)
    parameters_to_prune = [
        (model.fc1, "weight"),
        (model.fc2, "weight"),
    ]
    prune.global_unstructured(
        parameters_to_prune,
        pruning_method=prune.L1Unstructured,
        amount=sparsity,
    )

    # Fine-tune briefly with masks active so remaining weights adapt
    model.train()
    loader = DataLoader(
        TensorDataset(
            torch.tensor(X_train, dtype=torch.float32),
            torch.tensor(y_train, dtype=torch.long),
        ),
        batch_size=128,
        shuffle=True,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=5e-4)
    criterion = nn.CrossEntropyLoss()

    for _ in range(finetune_epochs):
        for bx, by in loader:
            optimizer.zero_grad()
            loss = criterion(model(bx), by)
            loss.backward()
            optimizer.step()

    # Make pruning permanent before quantization/serialization
    for module, name in parameters_to_prune:
        prune.remove(module, name)

    model.eval()
    return model


def train_distilled_student(
    teacher: nn.Module,
    X_train: np.ndarray,
    y_train: np.ndarray,
    student_hidden: int = 64,
    epochs: int = 5,
    temperature: float = 4.0,
    alpha: float = 0.7,
) -> nn.Module:
    teacher.eval()
    student = QuantizableMLP(input_dim=784, hidden_dim=student_hidden, num_classes=10)
    student.train()

    loader = DataLoader(
        TensorDataset(
            torch.tensor(X_train, dtype=torch.float32),
            torch.tensor(y_train, dtype=torch.long),
        ),
        batch_size=128,
        shuffle=True,
    )
    optimizer = torch.optim.Adam(student.parameters(), lr=1e-3)

    for _ in range(epochs):
        for bx, by in loader:
            optimizer.zero_grad()
            student_logits = student(bx)
            with torch.no_grad():
                teacher_logits = teacher(bx)

            hard_loss = F.cross_entropy(student_logits, by)
            soft_loss = F.kl_div(
                F.log_softmax(student_logits / temperature, dim=1),
                F.softmax(teacher_logits / temperature, dim=1),
                reduction="batchmean",
            ) * (temperature ** 2)

            loss = (1.0 - alpha) * hard_loss + alpha * soft_loss
            loss.backward()
            optimizer.step()

    student.eval()
    return student


def apply_dynamic_quant(model: nn.Module, backend: str) -> nn.Module:
    torch.backends.quantized.engine = backend
    q_model = quantize_dynamic(
        copy.deepcopy(model), {nn.Linear}, dtype=torch.qint8, inplace=False
    )
    q_model.eval()
    return q_model


def apply_static_quant(
    model: nn.Module, X_calib: np.ndarray, backend: str
) -> nn.Module:
    torch.backends.quantized.engine = backend
    q_model = copy.deepcopy(model)
    q_model.eval()
    setattr(q_model, "qconfig", get_default_qconfig(backend))
    prepared = prepare(q_model, inplace=False)

    with torch.no_grad():
        prepared(torch.tensor(X_calib, dtype=torch.float32))

    converted = convert(prepared, inplace=False)
    converted.eval()
    return converted


def evaluate_accuracy(model: nn.Module, X_test: np.ndarray, y_test: np.ndarray) -> float:
    model.eval()
    with torch.no_grad():
        preds = model(torch.tensor(X_test, dtype=torch.float32)).argmax(dim=1).numpy()
    return float((preds == y_test).mean())


def measure_size_kb(model: nn.Module) -> float:
    with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as tmp:
        tmp_path = tmp.name
    try:
        torch.save(model.state_dict(), tmp_path)
        size_bytes = os.path.getsize(tmp_path)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
    return size_bytes / 1024.0


def benchmark_median_ms(fn, repeats: int) -> float:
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


def plot_tradeoffs(df: pd.DataFrame, plot_path: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))

    # Plot 1: Accuracy vs Single-Sample Median Latency
    ax1 = axes[0]
    ax1.scatter(
        df["single_sample_latency_ms"],
        df["accuracy"] * 100.0,
        s=90,
        color="#1f77b4",
        edgecolors="black",
        zorder=3,
    )
    for _, row in df.iterrows():
        ax1.annotate(
            row["variant"],
            (row["single_sample_latency_ms"], row["accuracy"] * 100.0),
            textcoords="offset points",
            xytext=(6, 4),
            fontsize=8.5,
        )
    ax1.set_title("Accuracy vs. Single-Sample Latency (Median)")
    ax1.set_xlabel("Single-Sample Latency (ms)")
    ax1.set_ylabel("Test Accuracy (%)")
    ax1.grid(True, linestyle="--", alpha=0.5)

    # Plot 2: Accuracy vs Serialized Model Size
    ax2 = axes[1]
    ax2.scatter(
        df["size_kb"],
        df["accuracy"] * 100.0,
        s=90,
        color="#2ca02c",
        edgecolors="black",
        zorder=3,
    )
    for _, row in df.iterrows():
        ax2.annotate(
            row["variant"],
            (row["size_kb"], row["accuracy"] * 100.0),
            textcoords="offset points",
            xytext=(6, 4),
            fontsize=8.5,
        )
    ax2.set_title("Accuracy vs. Serialized Model Size")
    ax2.set_xlabel("Model Size (KB)")
    ax2.set_ylabel("Test Accuracy (%)")
    ax2.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig(plot_path, dpi=150)
    plt.close(fig)


def main():
    set_seeds(42)
    X_train, y_train, X_test, y_test = load_or_download_data()

    script_dir = os.path.dirname(os.path.abspath(__file__))
    root_dir = os.path.abspath(os.path.join(script_dir, "../../"))
    results_dir = os.path.join(script_dir, "../", "results")
    os.makedirs(results_dir, exist_ok=True)

    backend = select_backend()
    calib_idx = np.random.choice(len(X_train), size=500, replace=False)
    X_calib = X_train[calib_idx]

    # 1. Build all 7 variants
    baseline = train_supervised(
        QuantizableMLP(input_dim=784, hidden_dim=256, num_classes=10),
        X_train,
        y_train,
        epochs=5,
    )
    pruned = prune_and_finetune(
        baseline, X_train, y_train, sparsity=0.5, finetune_epochs=2
    )
    distilled = train_distilled_student(
        baseline, X_train, y_train, student_hidden=64, epochs=5
    )
    dyn_quant = apply_dynamic_quant(baseline, backend=backend)
    stat_quant = apply_static_quant(baseline, X_calib, backend=backend)
    pruned_quant = apply_static_quant(pruned, X_calib, backend=backend)
    distilled_quant = apply_static_quant(distilled, X_calib, backend=backend)

    variants = [
        ("baseline", baseline),
        ("pruned", pruned),
        ("distilled", distilled),
        ("dynamic_quant", dyn_quant),
        ("static_quant", stat_quant),
        ("pruned+quant", pruned_quant),
        ("distilled+quant", distilled_quant),
    ]

    single_sample = torch.tensor(X_test[:1], dtype=torch.float32)
    batch_sample = torch.tensor(X_test[:128], dtype=torch.float32)

    rows = []
    for name, model in variants:
        acc = evaluate_accuracy(model, X_test, y_test)
        size_kb = measure_size_kb(model)
        single_ms = benchmark_median_ms(lambda m=model: m(single_sample), repeats=100)
        batch_ms = benchmark_median_ms(lambda m=model: m(batch_sample), repeats=10)

        rows.append({
            "variant": name,
            "backend": backend,
            "accuracy": round(acc, 4),
            "size_kb": round(size_kb, 2),
            "single_sample_latency_ms": round(single_ms, 4),
            "batch_128_latency_ms": round(batch_ms, 4),
        })

    df = pd.DataFrame(rows)
    print("\n" + df.to_string(index=False) + "\n")

    out_csv = os.path.join(results_dir, "task5_compression_comparison.csv")
    out_plot = os.path.join(results_dir, "task5_accuracy_tradeoffs.png")
    df.to_csv(out_csv, index=False)
    plot_tradeoffs(df, out_plot)
    print(f"Saved table to {out_csv}")
    print(f"Saved plot to  {out_plot}")


if __name__ == "__main__":
    main()