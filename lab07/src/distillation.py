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
import torch.nn.functional as F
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
        test_ds,
    )


class StudentCNN(nn.Module):

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 24, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(24, 48, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(48, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((2, 2)),
            nn.Flatten(),
            nn.Linear(64 * 2 * 2, 224),
            nn.ReLU(),
            nn.Linear(224, 64),
            nn.ReLU(),
            nn.Linear(64, 10),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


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


def train_standalone(
    model: nn.Module, train_loader: DataLoader, device: torch.device, epochs: int = 5
) -> None:
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()
    for epoch in range(1, epochs + 1):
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
        print(f"[Student Alone] Epoch {epoch}/{epochs} - loss: {total_loss / seen:.4f}")


def train_distilled(
    student: nn.Module,
    teacher: nn.Module,
    train_loader: DataLoader,
    device: torch.device,
    epochs: int = 5,
    temperature: float = 4.0,
    alpha: float = 0.5,
) -> None:
    optimizer = torch.optim.Adam(student.parameters(), lr=1e-3)
    teacher.eval()

    for epoch in range(1, epochs + 1):
        student.train()
        total_loss = 0.0
        seen = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()

            student_logits = student(x)
            with torch.no_grad():
                teacher_logits = teacher(x)

            ce_loss = F.cross_entropy(student_logits, y)
            kl_loss = F.kl_div(
                F.log_softmax(student_logits / temperature, dim=1),
                F.softmax(teacher_logits / temperature, dim=1),
                reduction="batchmean",
            )
            loss = alpha * ce_loss + (1.0 - alpha) * (temperature ** 2) * kl_loss

            loss.backward()
            optimizer.step()
            total_loss += loss.item() * y.size(0)
            seen += y.size(0)
        print(f"[Student Distilled] Epoch {epoch}/{epochs} - loss: {total_loss / seen:.4f}")


def collect_metrics(
    name: str,
    model: nn.Module,
    ckpt_path: str,
    test_loader: DataLoader,
    single_x: torch.Tensor,
    batch_x: torch.Tensor,
    device: torch.device,
) -> dict:
    torch.save(model.state_dict(), ckpt_path)
    return {
        "model": name,
        "test_accuracy_pct": evaluate(model, test_loader, device),
        "parameters": sum(p.numel() for p in model.parameters()),
        "model_size_mb": round(os.path.getsize(ckpt_path) / (1024 ** 2), 4),
        "single_sample_median_latency_ms": median_latency_ms(model, single_x, device, 100),
        "batch_median_latency_ms": median_latency_ms(model, batch_x, device, 10),
    }


def main():
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir, results_dir = get_paths()
    teacher_ckpt = os.path.join(results_dir, "oversized_cnn.pt")
    if not os.path.exists(teacher_ckpt):
        raise FileNotFoundError(f"Teacher checkpoint missing at {teacher_ckpt}. Run train_baseline_cnn.py first.")

    train_loader, test_loader, test_ds = load_data(data_dir)
    single_x, _ = test_ds[0]
    single_x = single_x.unsqueeze(0)
    batch_x, _ = next(iter(test_loader))

    teacher = OversizedFashionCNN().to(device)
    teacher.load_state_dict(torch.load(teacher_ckpt, map_location=device, weights_only=True))

    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    student_alone = StudentCNN().to(device)
    train_standalone(student_alone, train_loader, device, epochs=5)

    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    student_distilled = StudentCNN().to(device)
    train_distilled(student_distilled, teacher, train_loader, device, epochs=5, temperature=4.0, alpha=0.5)

    comparison = {
        "device": str(device),
        "T": 4.0,
        "alpha": 0.5,
        "teacher": collect_metrics(
            "OversizedFashionCNN (Teacher)",
            teacher,
            os.path.join(results_dir, "teacher_eval.pt"),
            test_loader,
            single_x,
            batch_x,
            device,
        ),
        "student_without_teacher": collect_metrics(
            "StudentCNN (Standalone)",
            student_alone,
            os.path.join(results_dir, "student_standalone.pt"),
            test_loader,
            single_x,
            batch_x,
            device,
        ),
        "student_with_teacher": collect_metrics(
            "StudentCNN (Distilled)",
            student_distilled,
            os.path.join(results_dir, "student_distilled.pt"),
            test_loader,
            single_x,
            batch_x,
            device,
        ),
    }

    out_path = os.path.join(results_dir, "distillation_comparison.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(comparison, f, indent=2)

    print(json.dumps(comparison, indent=2))


if __name__ == "__main__":
    main()