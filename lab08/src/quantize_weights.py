# 1

import os
import random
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


def get_weight_tensor(X: np.ndarray, y: np.ndarray) -> torch.Tensor:
    # Train a compact 2-layer classifier briefly so weights have realistic channel scales
    x_t = torch.tensor(X[:10000], dtype=torch.float32)
    y_t = torch.tensor(y[:10000], dtype=torch.long)

    layer = nn.Linear(784, 64)
    head = nn.Linear(64, 10)
    opt = torch.optim.Adam(list(layer.parameters()) + list(head.parameters()), lr=1e-2)
    loss_fn = nn.CrossEntropyLoss()

    for _ in range(30):
        opt.zero_grad()
        out = head(torch.relu(layer(x_t)))
        loss = loss_fn(out, y_t)
        loss.backward()
        opt.step()

    # Shape: (out_features=64, in_features=784)
    return layer.weight.detach().clone()


def quantize_symmetric(w: torch.Tensor, bits: int, per_channel: bool):
    qmax = (1 << (bits - 1)) - 1  # 8-bit: 127, 4-bit: 7, 2-bit: 1

    if per_channel:
        # Scale per output channel (dim=0)
        max_abs = w.abs().amax(dim=1, keepdim=True).clamp_min(1e-8)
    else:
        max_abs = w.abs().max().clamp_min(1e-8)

    scale = max_abs / qmax
    q = torch.clamp(torch.round(w / scale), -qmax, qmax).to(torch.int8)
    w_hat = q.to(torch.float32) * scale
    mse = torch.mean((w - w_hat) ** 2).item()
    return q, scale, w_hat, mse


def benchmark_median_ms(fn, repeats: int = 10) -> float:
    # Warm up once
    fn()
    times_ms = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        times_ms.append((time.perf_counter() - start) * 1000.0)
    return float(np.median(times_ms))


def main():
    set_seeds(42)
    X_train, y_train, X_test, _ = load_or_download_data()
    w = get_weight_tensor(X_train, y_train)

    script_dir = os.path.dirname(os.path.abspath(__file__))
    root_dir = os.path.abspath(os.path.join(script_dir, "../../"))
    results_dir = os.path.join(script_dir, "../", "results")
    os.makedirs(results_dir, exist_ok=True)

    sample = torch.tensor(X_test[:1], dtype=torch.float32)
    fp32_infer_ms = benchmark_median_ms(
        lambda s=sample, wf=w: torch.matmul(s, wf.t()),
        repeats=100,
    )
    print(f"FP32 baseline | 1-sample infer: {fp32_infer_ms:.4f} ms")

    rows = []
    for bits in [8, 4, 2]:
        for per_channel in [False, True]:
            mode = "per_channel" if per_channel else "per_tensor"
            q, scale, w_hat, mse = quantize_symmetric(w, bits=bits, per_channel=per_channel)

            q_time_ms = benchmark_median_ms(
                lambda b=bits, pc=per_channel: quantize_symmetric(w, bits=b, per_channel=pc),
                repeats=10,
            )

            infer_time_ms = benchmark_median_ms(
                lambda s=sample, wh=w_hat: torch.matmul(s, wh.t()),
                repeats=100,
            )

            rows.append({
                "bits": bits,
                "granularity": mode,
                "mse": mse,
                "quant_dequant_median_ms": q_time_ms,
                "single_sample_infer_median_ms": infer_time_ms,
                "fp32_baseline_infer_median_ms": fp32_infer_ms,
                "q_min": int(q.min().item()),
                "q_max": int(q.max().item()),
            })
            print(
                f"{bits}-bit | {mode:12s} | MSE: {mse:.6e} | "
                f"q+dq: {q_time_ms:.4f} ms | 1-sample infer: {infer_time_ms:.4f} ms"
            )

    out_csv = os.path.join(results_dir, "task1_quantization_mse.csv")
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"Saved results to {out_csv}")


if __name__ == "__main__":
    main()