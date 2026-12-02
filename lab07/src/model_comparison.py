import copy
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
import torch.nn.utils.prune as prune
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from train import OversizedFashionCNN, get_paths


def get_test_data(data_dir: str, batch_size: int = 128):
    processed_dir = os.path.join(data_dir, "FashionMNIST", "processed")
    missing = not os.path.exists(os.path.join(processed_dir, "training.pt"))
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.2860,), (0.3530,)),
    ])
    test_ds = datasets.FashionMNIST(data_dir, train=False, transform=transform, download=missing)
    return test_ds, DataLoader(test_ds, batch_size=batch_size, shuffle=False)


def median_latency_ms(model: nn.Module, x: torch.Tensor, device: torch.device, repeats: int) -> float:
    model.eval()
    x = x.to(device)
    times_ms = []
    with torch.no_grad():
        _ = model(x)
        if device.type == "cuda":
            torch.cuda.synchronize(device)

        for _ in range(repeats):
            t0 = time.perf_counter()
            _ = model(x)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            times_ms.append((time.perf_counter() - t0) * 1000.0)

    return round(float(median(times_ms)), 4)


def save_dense_and_sparse(model: nn.Module, prefix: str, results_dir: str) -> dict:
    dense_path = os.path.join(results_dir, f"{prefix}_dense.pt")
    coo_path = os.path.join(results_dir, f"{prefix}_sparse_coo.pt")
    csr_path = os.path.join(results_dir, f"{prefix}_sparse_csr.pt")

    dense_state = model.state_dict()
    torch.save(dense_state, dense_path)

    coo_state = {}
    csr_state = {}
    for k, v in dense_state.items():
        if v.ndim >= 2 and (v == 0).any():
            coo_state[k] = v.to_sparse()
            csr_state[k] = v.to_sparse_csr() if v.ndim == 2 else v.to_sparse()
        else:
            coo_state[k] = v
            csr_state[k] = v

    torch.save(coo_state, coo_path)
    torch.save(csr_state, csr_path)

    return {
        "dense_kb": round(os.path.getsize(dense_path) / 1024, 2),
        "sparse_coo_kb": round(os.path.getsize(coo_path) / 1024, 2),
        "sparse_csr_kb": round(os.path.getsize(csr_path) / 1024, 2),
    }


def make_pruned_model(base_state: dict, kind: str, amount: float, device: torch.device) -> nn.Module:
    model = OversizedFashionCNN().to(device)
    model.load_state_dict(copy.deepcopy(base_state))

    if kind == "unstructured":
        params = [(m, "weight") for m in model.modules() if isinstance(m, (nn.Conv2d, nn.Linear))]
        prune.global_unstructured(params, pruning_method=prune.L1Unstructured, amount=amount)
        for m, name in params:
            prune.remove(m, name)
    elif kind == "structured":
        convs = [m for m in model.modules() if isinstance(m, nn.Conv2d)]
        for m in convs:
            prune.ln_structured(m, name="weight", amount=amount, n=2, dim=0)
            prune.remove(m, "weight")

    return model


def main():
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)

    device = torch.device("cpu")
    data_dir, results_dir = get_paths()
    ckpt_path = os.path.join(results_dir, "oversized_cnn.pt")
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Baseline checkpoint missing at {ckpt_path}. Run train_baseline_cnn.py first.")

    test_ds, test_loader = get_test_data(data_dir)
    single_x, _ = test_ds[0]
    single_x = single_x.unsqueeze(0)
    batch_x, _ = next(iter(test_loader))

    base_state = torch.load(ckpt_path, map_location=device, weights_only=True)

    configs = [
        ("dense_0pct", "none", 0.0),
        ("unstructured_50pct", "unstructured", 0.50),
        ("unstructured_90pct", "unstructured", 0.90),
        ("unstructured_95pct", "unstructured", 0.95),
        ("structured_filters_50pct", "structured", 0.50),
    ]

    report = {}
    for name, kind, amount in configs:
        model = make_pruned_model(base_state, kind, amount, device)
        sizes = save_dense_and_sparse(model, name, results_dir)
        single_ms = median_latency_ms(model, single_x, device, repeats=100)
        batch_ms = median_latency_ms(model, batch_x, device, repeats=10)

        report[name] = {
            "single_sample_median_ms": single_ms,
            "batch_median_ms": batch_ms,
            **sizes,
        }
        print(f"{name:26s} | single={single_ms:6.3f}ms | batch={batch_ms:7.3f}ms | {sizes}")

    out_path = os.path.join(results_dir, "sparsity_latency_size.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()