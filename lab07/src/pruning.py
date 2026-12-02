import copy
import json
import os
import random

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
import torch.nn.utils.prune as prune
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from train import OversizedFashionCNN, get_paths


def load_data(data_dir: str, batch_size: int = 128):
    processed_dir = os.path.join(data_dir, "FashionMNIST", "processed")
    missing = not os.path.exists(os.path.join(processed_dir, "training.pt"))

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.2860,), (0.3530,)),
    ])
    train_ds = datasets.FashionMNIST(data_dir, train=True, transform=transform, download=missing)
    test_ds = datasets.FashionMNIST(data_dir, train=False, transform=transform, download=missing)
    return (
        DataLoader(train_ds, batch_size=batch_size, shuffle=True),
        DataLoader(test_ds, batch_size=batch_size, shuffle=False),
    )


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            correct += (model(x).argmax(dim=1) == y).sum().item()
            total += y.size(0)
    return round(100.0 * correct / total, 4)


def fine_tune(model: nn.Module, loader: DataLoader, device: torch.device, epochs: int = 3) -> None:
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    criterion = nn.CrossEntropyLoss()
    model.train()
    for _ in range(epochs):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()


def prunable_layers(model: nn.Module) -> list[tuple[nn.Module, str]]:
    return [
        (m, "weight")
        for m in model.modules()
        if isinstance(m, (nn.Conv2d, nn.Linear))
    ]


def conv_layers(model: nn.Module) -> list[nn.Conv2d]:
    return [m for m in model.modules() if isinstance(m, nn.Conv2d)]


def actual_sparsity(model: nn.Module) -> float:
    zeros = 0
    total = 0
    for m, _ in prunable_layers(model):
        w = m.weight.detach()
        zeros += int((w == 0).sum().item())
        total += w.numel()
    return round(zeros / total, 4)


def run_unstructured(
    base_state: dict,
    sparsities: list[float],
    mode: str,
    train_loader: DataLoader,
    test_loader: DataLoader,
    device: torch.device,
) -> list[dict]:
    results = []
    for s in sparsities:
        model = OversizedFashionCNN().to(device)
        model.load_state_dict(copy.deepcopy(base_state))

        if s > 0.0:
            params = prunable_layers(model)
            if mode == "global":
                prune.global_unstructured(params, pruning_method=prune.L1Unstructured, amount=s)
            elif mode == "per_layer":
                for m, name in params:
                    prune.l1_unstructured(m, name=name, amount=s)

            fine_tune(model, train_loader, device, epochs=3)
            for m, name in params:
                prune.remove(m, name)

        acc = evaluate(model, test_loader, device)
        sp = actual_sparsity(model)
        print(f"[{mode}] target={s:.2f} | actual_sparsity={sp:.4f} | acc={acc:.2f}%")
        results.append({"target_sparsity": s, "actual_sparsity": sp, "accuracy_pct": acc})
    return results


def run_structured(
    base_state: dict,
    ratios: list[float],
    train_loader: DataLoader,
    test_loader: DataLoader,
    device: torch.device,
) -> list[dict]:
    results = []
    for r in ratios:
        model = OversizedFashionCNN().to(device)
        model.load_state_dict(copy.deepcopy(base_state))

        convs = conv_layers(model)
        for m in convs:
            prune.ln_structured(m, name="weight", amount=r, n=2, dim=0)

        fine_tune(model, train_loader, device, epochs=3)
        for m in convs:
            prune.remove(m, "weight")

        acc = evaluate(model, test_loader, device)
        sp = actual_sparsity(model)
        print(f"[structured_l2] filter_ratio={r:.2f} | actual_sparsity={sp:.4f} | acc={acc:.2f}%")
        results.append({"filter_prune_ratio": r, "actual_sparsity": sp, "accuracy_pct": acc})
    return results


def main():
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir, results_dir = get_paths()
    ckpt_path = os.path.join(results_dir, "oversized_cnn.pt")
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Baseline checkpoint missing at {ckpt_path}. Run train_baseline_cnn.py first.")

    train_loader, test_loader = load_data(data_dir)
    base_state = torch.load(ckpt_path, map_location=device, weights_only=True)

    sparsities = [0.0, 0.25, 0.5, 0.75, 0.9, 0.95]
    filter_ratios = [0.10, 0.25, 0.50]

    global_res = run_unstructured(base_state, sparsities, "global", train_loader, test_loader, device)
    layer_res = run_unstructured(base_state, sparsities, "per_layer", train_loader, test_loader, device)
    struct_res = run_structured(base_state, filter_ratios, train_loader, test_loader, device)

    summary = {
        "unstructured_global": global_res,
        "unstructured_per_layer": layer_res,
        "structured_l2_filters": struct_res,
    }
    json_path = os.path.join(results_dir, "pruning_results.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    plt.figure(figsize=(8, 5))
    plt.plot(
        [d["actual_sparsity"] * 100 for d in global_res],
        [d["accuracy_pct"] for d in global_res],
        marker="o",
        label="Unstructured Global (L1)",
    )
    plt.plot(
        [d["actual_sparsity"] * 100 for d in layer_res],
        [d["accuracy_pct"] for d in layer_res],
        marker="s",
        label="Unstructured Per-Layer (L1)",
    )
    plt.plot(
        [d["actual_sparsity"] * 100 for d in struct_res],
        [d["accuracy_pct"] for d in struct_res],
        marker="^",
        label="Structured Filters (L2, 10/25/50%)",
    )
    plt.xlabel("Overall Weight Sparsity (%)")
    plt.ylabel("Test Accuracy (%)")
    plt.title("Fashion-MNIST Accuracy vs. Sparsity")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()

    plot_path = os.path.join(results_dir, "pruning_accuracy_vs_sparsity.png")
    plt.savefig(plot_path, dpi=150)
    plt.close()
    print(f"Saved results to {json_path} and {plot_path}")


if __name__ == "__main__":
    main()