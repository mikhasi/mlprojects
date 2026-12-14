# 4

import os
import random
import time
import numpy as np
import onnxruntime as ort
import pandas as pd
import warnings
warnings.filterwarnings(
    "ignore",
    message=".*pynvml package is deprecated.*",
    category=FutureWarning
)
import torch
import torch.nn as nn
import torch.utils.data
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
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(x_t, y_t), batch_size=128, shuffle=True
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


def export_to_onnx(model: nn.Module, onnx_path: str, input_dim: int = 784) -> None:
    model.eval()
    dummy_input = torch.randn(1, input_dim, dtype=torch.float32)
    torch.onnx.export(
        model,
        dummy_input,
        onnx_path,
        export_params=True,
        opset_version=14,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch_size"}, "logits": {0: "batch_size"}},
    )


def benchmark_median_ms(fn, repeats: int = 100) -> float:
    fn()  # Warm up once
    times_ms = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        times_ms.append((time.perf_counter() - start) * 1000.0)
    return float(np.median(times_ms))


def main():
    set_seeds(42)
    X_train, y_train, X_test, y_test = load_or_download_data()

    script_dir = os.path.dirname(os.path.abspath(__file__))
    root_dir = os.path.abspath(os.path.join(script_dir, "../../"))
    results_dir = os.path.join(script_dir, "../", "results")
    os.makedirs(results_dir, exist_ok=True)
    onnx_path = os.path.join(results_dir, "fashion_mlp.onnx")

    model = train_model(FashionMLP(), X_train, y_train, epochs=5)
    export_to_onnx(model, onnx_path, input_dim=X_train.shape[1])

    sess_options = ort.SessionOptions()
    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(onnx_path, sess_options=sess_options, providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name

    # Check numerical match on test set within 1e-4
    x_test_t = torch.tensor(X_test, dtype=torch.float32)
    with torch.no_grad():
        torch_logits = model(x_test_t).numpy()

    onnx_logits = session.run([output_name], {input_name: X_test.astype(np.float32)})[0]
    max_abs_diff = float(np.max(np.abs(torch_logits - onnx_logits)))
    matches_tol = bool(max_abs_diff <= 1e-4)

    torch_preds = torch_logits.argmax(axis=1)
    onnx_preds = onnx_logits.argmax(axis=1)
    torch_acc = float((torch_preds == y_test).mean())
    onnx_acc = float((onnx_preds == y_test).mean())

    single_x = X_test[:1].astype(np.float32)
    single_x_t = torch.tensor(single_x, dtype=torch.float32)
    batch_x = X_test[:128].astype(np.float32)
    batch_x_t = torch.tensor(batch_x, dtype=torch.float32)

    torch_single_ms = benchmark_median_ms(lambda: model(single_x_t), repeats=100)
    onnx_single_ms = benchmark_median_ms(
        lambda: session.run([output_name], {input_name: single_x}), repeats=100
    )

    torch_batch_ms = benchmark_median_ms(lambda: model(batch_x_t), repeats=10)
    onnx_batch_ms = benchmark_median_ms(
        lambda: session.run([output_name], {input_name: batch_x}), repeats=10
    )

    onnx_size_mb = os.path.getsize(onnx_path) / (1024.0 * 1024.0)

    print(f"Max abs diff (PyTorch vs ONNX): {max_abs_diff:.6e} | Within 1e-4: {matches_tol}")
    print(f"PyTorch acc: {torch_acc:.4f} | ONNX acc: {onnx_acc:.4f} | ONNX size: {onnx_size_mb:.4f} MB")
    print(f"Single-sample median latency -> PyTorch: {torch_single_ms:.4f} ms | ONNX Runtime: {onnx_single_ms:.4f} ms")
    print(f"Batch-128 median latency     -> PyTorch: {torch_batch_ms:.4f} ms | ONNX Runtime: {onnx_batch_ms:.4f} ms")

    rows = [
        {
            "runtime": "pytorch_fp32",
            "onnx_path": onnx_path,
            "onnx_size_mb": onnx_size_mb,
            "accuracy": torch_acc,
            "max_abs_diff_vs_torch": 0.0,
            "within_1e4": True,
            "single_sample_infer_median_ms": torch_single_ms,
            "batch_128_infer_median_ms": torch_batch_ms,
        },
        {
            "runtime": "onnxruntime_cpu",
            "onnx_path": onnx_path,
            "onnx_size_mb": onnx_size_mb,
            "accuracy": onnx_acc,
            "max_abs_diff_vs_torch": max_abs_diff,
            "within_1e4": matches_tol,
            "single_sample_infer_median_ms": onnx_single_ms,
            "batch_128_infer_median_ms": onnx_batch_ms,
        },
    ]

    out_csv = os.path.join(results_dir, "task4_onnx_runtime.csv")
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"Saved results to {out_csv}")


if __name__ == "__main__":
    main()