"""Shared result format, matching proje_A.py sonuclar_test.csv."""
import csv
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, top_k_accuracy_score

FIELDS = ("model", "accuracy", "top3", "macro_f1", "egitim_sn", "tahmin_ms", "train_accuracy")


def top3_accuracy(y, probs):
    probs = np.asarray(probs)
    n = probs.shape[1]
    if n <= 3:
        return 1.0
    return float(top_k_accuracy_score(y, probs, k=3, labels=np.arange(n)))


def write_test_result(out, model, accuracy, top3, macro_f1, egitim_sn, tahmin_ms, train_accuracy):
    row = dict(zip(FIELDS, (model, accuracy, top3, macro_f1, egitim_sn, tahmin_ms, train_accuracy)))
    with (Path(out) / "sonuclar_test.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerow({k: round(v, 3) if k != "model" else v for k, v in row.items()})
    return row


def sync(device):
    if device.type == "cuda":
        import torch
        torch.cuda.synchronize(device)


def evaluate_cnn(model, loader, criterion, device, collect_top3=True):
    """Evaluate clean images, timing only model forward and probability calculation."""
    import torch
    model.eval()
    ys, preds, probs = [], [], []
    total_loss = elapsed = 0.0
    with torch.inference_mode():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            sync(device)
            start = time.perf_counter()
            scores = model(x)
            probability = scores.softmax(dim=1)
            sync(device)
            elapsed += time.perf_counter() - start
            total_loss += criterion(scores, y).item() * len(y)
            ys.extend(y.cpu().tolist())
            preds.extend(scores.argmax(dim=1).cpu().tolist())
            if collect_top3:
                probs.append(probability.cpu().numpy())
    if not ys:
        raise ValueError("Empty evaluation set")
    return (total_loss / len(ys), float(accuracy_score(ys, preds)),
            float(f1_score(ys, preds, average="macro", zero_division=0)),
            ys, preds, top3_accuracy(ys, np.concatenate(probs)) if collect_top3 else None,
            elapsed / len(ys) * 1000)

def write_before_result(out, model, accuracy, top3, macro_f1, egitim_sn, tahmin_ms):
    row = dict(zip(FIELDS[:-1], (model, accuracy, top3, macro_f1, egitim_sn, tahmin_ms)))
    with (Path(out) / "sonuclar_oncesi.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS[:-1])
        writer.writeheader()
        writer.writerow({k: round(v, 3) if k != "model" else v for k, v in row.items()})
