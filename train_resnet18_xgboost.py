"""Train a hybrid ResNet18 + XGBoost classifier on the existing provisional split."""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.models import resnet18
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score, f1_score, classification_report, confusion_matrix, log_loss
)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from result_metrics import sync, top3_accuracy, write_test_result, write_before_result

from split_loader import load_split_csv, default_split_path

HERE = Path(__file__).resolve().parent
SEED = 42
CONFIGS = [
    dict(name="X1", max_depth=3, n_estimators=250, learning_rate=.05),
    dict(name="X2", max_depth=4, n_estimators=350, learning_rate=.05),
    dict(name="X3", max_depth=5, n_estimators=250, learning_rate=.05),
]


class Cars(Dataset):
    def __init__(self, rows, root, class_index):
        self.rows = rows.reset_index(drop=True)
        self.root = root
        self.class_index = class_index
        # Exactly the same preprocessing as ResNet18 validation/test.
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([.485, .456, .406], [.229, .224, .225]),
        ])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows.iloc[i]
        with Image.open(self.root / row.dosya) as image:
            x = self.transform(ImageOps.exif_transpose(image).convert("RGB"))
        return x, self.class_index[row.sinif]


def load_encoder(path, classes, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if list(checkpoint["classes"]) != classes:
        raise ValueError("Checkpoint sinif sirasi CSV ile uyusmuyor.")
    model = resnet18(weights=None)
    if checkpoint.get("architecture") == "resnet18_dropout_linear":
        model.fc = nn.Sequential(
            nn.Dropout(float(checkpoint["config"]["dropout"])),
            nn.Linear(model.fc.in_features, len(classes)),
        )
    elif "fc.weight" in checkpoint["model"]:
        model.fc = nn.Linear(model.fc.in_features, len(classes))
    else:
        raise ValueError("Desteklenmeyen ResNet18 checkpoint yapisi.")
    model.load_state_dict(checkpoint["model"], strict=True)
    # ResNet18's avgpool -> flatten output is the 512-dimensional embedding.
    model.fc = nn.Identity()
    model.eval()
    model.requires_grad_(False)
    return model.to(device), int(checkpoint["epoch"])


@torch.inference_mode()
def extract(model, rows, root, classes, device, batch_size, split, timed=False):
    idx = {name: i for i, name in enumerate(classes)}
    loader = DataLoader(Cars(rows, root, idx), batch_size=batch_size,
                        shuffle=False, num_workers=0,
                        pin_memory=device.type == "cuda")
    features, labels = [], []
    elapsed = 0.0
    for step, (x, y) in enumerate(loader, 1):
        x = x.to(device, non_blocking=True)
        if timed:
            sync(device)
            t = time.perf_counter()
        z = model(x)
        if z.ndim != 2 or z.shape[1] != 512:
            raise RuntimeError(f"Beklenen 512 ozellik, gelen: {tuple(z.shape)}")
        features.append(z.cpu().numpy().astype(np.float32, copy=False))
        if timed:
            sync(device)
            elapsed += time.perf_counter() - t
        labels.append(y.numpy())
        if step % 10 == 0 or step == len(loader):
            print(f"  {split}: batch {step}/{len(loader)}", flush=True)
    X, y = np.concatenate(features), np.concatenate(labels)
    if not np.isfinite(X).all():
        raise ValueError("Ozelliklerde NaN veya sonsuz deger bulundu.")
    print(f"{split}: {X.shape[0]} fotograf x {X.shape[1]} ozellik", flush=True)
    return (X, y, elapsed) if timed else (X, y)


def evaluate(model, X, y, count):
    t = time.perf_counter()
    probs = model.predict_proba(X)
    prediction_ms = (time.perf_counter() - t) / len(y) * 1000
    if probs.shape != (len(y), count):
        raise RuntimeError("XGBoost olasilik boyutu gecersiz.")
    pred = probs.argmax(axis=1)
    metrics = dict(accuracy=float(accuracy_score(y, pred)),
                   macro_f1=float(f1_score(y, pred, labels=list(range(count)),
                                          average="macro", zero_division=0)),
                   loss=float(log_loss(y, probs, labels=list(range(count)))),
                   top3=top3_accuracy(y, probs), prediction_ms=prediction_ms)
    return metrics, pred, probs


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=HERE)
    p.add_argument("--csv", type=Path, default=default_split_path(HERE))
    p.add_argument("--checkpoint", type=Path,default=HERE/"sonuclar"/"sonuclar_resnet18_optimized"/"best_resnet18.pt")
    p.add_argument("--output", type=Path, default=HERE / "sonuclar" / "sonuclar_resnet18_xgboost")
    p.add_argument("--batch-size", type=int, default=32,help="Ozellik cikarma batch size; CNN tekrar egitilmiyor.")
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 1))
    a = p.parse_args()
    if a.batch_size < 1 or a.jobs < 1:
        p.error("batch-size ve jobs pozitif olmali.")
    if a.output.exists():
        raise SystemExit("Sonuc klasoru zaten var. --output ile yeni klasor secin.")
    for path in (a.csv, a.checkpoint):
        if not path.is_file():
            raise SystemExit(f"Dosya bulunamadi: {path}")
    df = load_split_csv(a.csv)
    fields = ["dosya", "grup", "split", "sinif"]
    if not set(fields).issubset(df.columns) or df[fields].isna().any().any():
        raise SystemExit("CSV kolonlari eksik veya bos veri var.")
    if df.dosya.duplicated().any() or df.groupby("grup").split.nunique().max() != 1:
        raise SystemExit("Ayni fotograf veya grup birden fazla bolumde.")
    if not set(df.split).issubset({"train", "validation", "test"}):
        raise SystemExit("Gecersiz split.")
    if ((df.sinif == "unknown") & (df.split == "train")).any():
        raise SystemExit("Unknown train icinde.")
    known = df[df.sinif != "unknown"]
    classes = sorted(known.sinif.unique().tolist())
    splits = {s: known[known.split == s].reset_index(drop=True)
              for s in ("train", "validation", "test")}
    for s, rows in splits.items():
        if len(classes) < 2 or set(rows.sinif) != set(classes):
            raise SystemExit(f"Sinif eksik: {s}")
    missing = [path for path in known.dosya if not (a.root / path).is_file()]
    if missing:
        print("Eksik dosya ornekleri:", *missing[:8], sep="\n")
        raise SystemExit(f"{len(missing)} fotograf eksik.")
    device = torch.device("cuda" if a.device == "auto" and torch.cuda.is_available()
                          else "cpu" if a.device == "auto" else a.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA etkin degil.")
    start = time.perf_counter()
    model, epoch = load_encoder(a.checkpoint, classes, device)
    a.output.mkdir(parents=True)
    print(f"ResNet18 + XGBoost | gecici veri ayrimi | CNN epoch: {epoch}")
    print("CNN cihaz:", device, torch.cuda.get_device_name(0) if device.type == "cuda" else "")
    print("XGBoost cihaz: CPU")
    print(pd.crosstab(known.sinif, known.split).to_string(), flush=True)
    data = {}
    for split in ("train", "validation"):
        if split == "validation":
            X, y, val_feature_seconds = extract(model, splits[split], a.root, classes, device,
                                                a.batch_size, split, timed=True)
            data[split] = (X, y)
        else:
            data[split] = extract(model, splits[split], a.root, classes, device,
                                  a.batch_size, split)
        X, y = data[split]
        np.savez_compressed(a.output / f"features_{split}.npz", X=X, y=y,
                            filenames=splits[split].dosya.to_numpy(dtype=str))
    results = []
    best = None
    best_model = None
    n = len(classes)
    Xtr, ytr = data["train"]
    Xva, yva = data["validation"]
    for cfg in CONFIGS:
        args = {k: v for k, v in cfg.items() if k != "name"}
        clf = XGBClassifier(**args, objective="multi:softprob", num_class=n,
                            eval_metric="mlogloss", tree_method="hist",
                            subsample=.85, colsample_bytree=.7, reg_lambda=1.,
                            n_jobs=a.jobs, random_state=SEED)
        print(f"\n{cfg['name']} egitiliyor: {args}", flush=True)
        t = time.perf_counter()
        clf.fit(Xtr, ytr)
        training_seconds = time.perf_counter() - t
        tr, _, _ = evaluate(clf, Xtr, ytr, n)
        va, _, _ = evaluate(clf, Xva, yva, n)
        if cfg == CONFIGS[0]:
            write_before_result(a.output,"ResNet18+XGBoost",va["accuracy"],va["top3"],va["macro_f1"],
                                training_seconds,val_feature_seconds/len(yva)*1000+va["prediction_ms"])
        row = dict(**cfg, train_accuracy=tr["accuracy"], val_accuracy=va["accuracy"],
                   val_macro_f1=va["macro_f1"], val_loss=va["loss"],
                   seconds=time.perf_counter() - t, training_seconds=training_seconds)
        results.append(row)
        print(f"Train acc {tr['accuracy']:.2%} | Val acc {va['accuracy']:.2%} | "
              f"Val macro F1 {va['macro_f1']:.4f}", flush=True)
        if best is None or row["val_macro_f1"] > best["val_macro_f1"]:
            best, best_model = row, clf
        pd.DataFrame(results).to_csv(a.output / "comparison.csv", index=False)
    pd.DataFrame(results).sort_values("val_macro_f1", ascending=False).to_csv(
        a.output / "comparison.csv", index=False)
    best_model.save_model(str(a.output / "best_xgboost.json"))
    print(f"\nValidation ile secilen: {best['name']}", flush=True)
    # Test is only extracted and evaluated after choosing the winner.
    Xt, yt, feature_seconds = extract(model, splits["test"], a.root, classes, device,
                     a.batch_size, "test", timed=True)
    np.savez_compressed(a.output / "features_test.npz", X=Xt, y=yt,
                        filenames=splits["test"].dosya.to_numpy(dtype=str))
    test, pred, probs = evaluate(best_model, Xt, yt, n)
    feature_ms = feature_seconds / len(yt) * 1000
    tahmin_ms = feature_ms + test["prediction_ms"]
    write_test_result(a.output,"ResNet18+XGBoost",test["accuracy"],test["top3"],test["macro_f1"],
                      best["training_seconds"],tahmin_ms,best["train_accuracy"])
    report = classification_report(yt, pred, labels=list(range(n)),
                                   target_names=classes, output_dict=True, zero_division=0)
    pd.DataFrame(report).T.to_csv(a.output / "classification_report.csv")
    preds = splits["test"][["dosya", "grup", "sinif"]].copy()
    preds["prediction"] = [classes[i] for i in pred]
    preds["confidence"] = probs.max(axis=1)
    for i, name in enumerate(classes):
        preds["p_" + name] = probs[:, i]
    preds.to_csv(a.output / "test_predictions.csv", index=False, encoding="utf-8-sig")
    cm = confusion_matrix(yt, pred, labels=list(range(n)))
    pd.DataFrame(cm, index=classes, columns=classes).to_csv(a.output / "confusion_matrix.csv")
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(n), classes, rotation=45, ha="right")
    ax.set_yticks(range(n), classes)
    ax.set(xlabel="Tahmin", ylabel="Gercek", title="ResNet18 + XGBoost - Gecici test")
    for i in range(n):
        for j in range(n):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max()/2 else "black")
    fig.colorbar(im)
    fig.tight_layout()
    fig.savefig(a.output / "confusion_matrix.png", dpi=150)
    plt.close(fig)
    metrics = dict(model="ResNet18 + XGBoost", feature_dimension=512,
                   cnn_epoch=epoch, cnn_checkpoint=str(a.checkpoint),
                   cnn_checkpoint_sha256=sha256(a.checkpoint),
                   split_sha256=sha256(a.csv), classes=classes,
                   selected_config=best, test_accuracy=test["accuracy"],
                   test_macro_f1=test["macro_f1"], test_loss=test["loss"],
                   total_seconds=time.perf_counter()-start,
                   training_seconds=best["training_seconds"],train_accuracy=best["train_accuracy"],
                   test_top3=test["top3"],test_prediction_ms=tahmin_ms,
                   test_encoder_ms=feature_ms,test_xgboost_ms=test["prediction_ms"],
                   feature_device=str(device), xgboost_device="cpu",
                   provisional=True, unknown_evaluated=False,
                   selection="validation_macro_f1")
    (a.output / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    print("Sonuclar:", a.output)
    print("Unknown ve nihai gruplandirma bu denemeye dahil degil.")


if __name__ == "__main__":
    main()
