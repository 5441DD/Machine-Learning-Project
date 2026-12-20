"""Open-set car brand recognition with frozen ResNet18 and validation-only threshold selection."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision.models import resnet18
from torchvision import transforms
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    classification_report, confusion_matrix, roc_curve, roc_auc_score,
    precision_recall_curve, average_precision_score,
)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent


class Photos(Dataset):
    def __init__(self, rows, root):
        self.rows = rows.reset_index(drop=True)
        self.root = root
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)), transforms.ToTensor(),
            transforms.Normalize([.485,.456,.406], [.229,.224,.225]),
        ])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        with Image.open(self.root / self.rows.iloc[i].dosya) as im:
            return self.transform(ImageOps.exif_transpose(im).convert("RGB"))


@torch.inference_mode()
def predict(model, rows, root, device, batch_size, split, classes):
    loader = DataLoader(Photos(rows, root), batch_size=batch_size,
                        shuffle=False, num_workers=0, pin_memory=device.type=="cuda")
    all_probs = []
    for i, x in enumerate(loader, 1):
        p = torch.softmax(model(x.to(device, non_blocking=True)), dim=1)
        all_probs.append(p.cpu().numpy())
        if i % 10 == 0 or i == len(loader):
            print(f"{split}: batch {i}/{len(loader)}", flush=True)
    probs = np.concatenate(all_probs)
    if probs.shape != (len(rows), len(classes)) or not np.isfinite(probs).all():
        raise ValueError("Gecersiz softmax olasiliklari.")
    result = rows[["dosya", "marka", "grup", "sinif"]].copy().reset_index(drop=True)
    result["raw_prediction"] = np.asarray(classes)[probs.argmax(axis=1)]
    result["confidence"] = probs.max(axis=1).astype(np.float64)
    result["unknown_score"] = 1. - result.confidence
    for j, name in enumerate(classes):
        result["p_" + name] = probs[:, j]
    return result


def with_threshold(rows, threshold):
    # Reject a prediction as Unknown if maximum softmax confidence is below threshold.
    return np.where(rows.confidence.to_numpy() < threshold, "unknown",
                    rows.raw_prediction.to_numpy())


def measures(rows, threshold, labels):
    y = rows.sinif.to_numpy()
    pred = with_threshold(rows, threshold)
    known = y != "unknown"
    is_unknown = ~known
    rejected = pred == "unknown"
    accepted_known = known & ~rejected
    return dict(threshold=float(threshold),
                accuracy=float(accuracy_score(y, pred)),
                macro_f1=float(f1_score(y, pred, labels=labels, average="macro", zero_division=0)),
                unknown_precision=float(precision_score(is_unknown, rejected, zero_division=0)),
                unknown_recall=float(recall_score(is_unknown, rejected, zero_division=0)),
                unknown_f1=float(f1_score(is_unknown, rejected, zero_division=0)),
                known_rejection_rate=float(rejected[known].mean()),
                unknown_false_acceptance_rate=float((~rejected[is_unknown]).mean()),
                known_accuracy=float((pred[known] == y[known]).mean()),
                known_coverage=float((~rejected[known]).mean()),
                accepted_known_accuracy=float((pred[accepted_known] == y[accepted_known]).mean())
                if accepted_known.any() else None)


def binary_curves(rows, split, out):
    y = (rows.sinif == "unknown").astype(int).to_numpy()
    score = rows.unknown_score.to_numpy()
    fpr, tpr, rt = roc_curve(y, score)
    pr, re, pt = precision_recall_curve(y, score)
    auc = float(roc_auc_score(y, score))
    ap = float(average_precision_score(y, score))
    pd.DataFrame(dict(fpr=fpr,tpr=tpr,score_threshold=rt)).to_csv(out/f"roc_{split}.csv",index=False)
    pd.DataFrame(dict(recall=re,precision=pr,score_threshold=np.r_[pt,np.nan])).to_csv(
        out/f"pr_{split}.csv",index=False)
    fig, axes = plt.subplots(1,2,figsize=(11,4.5))
    axes[0].plot(fpr,tpr,label=f"ROC AUC = {auc:.3f}")
    axes[0].plot([0,1],[0,1],"--",color="gray")
    axes[0].set(xlabel="False positive rate",ylabel="True positive rate",title=f"Unknown ROC - {split}")
    axes[1].plot(re,pr,label=f"Average precision = {ap:.3f}")
    axes[1].axhline(y.mean(),linestyle="--",color="gray",label="Unknown prevalence")
    axes[1].set(xlabel="Recall",ylabel="Precision",title=f"Unknown PR - {split}")
    for ax in axes:
        ax.set(xlim=(0,1),ylim=(0,1.02))
        ax.legend()
        ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(out/f"roc_pr_{split}.png",dpi=150)
    plt.close(fig)
    return dict(roc_auc=auc,average_precision=ap)


def confusion(rows, labels, threshold, out):
    y, pred = rows.sinif, with_threshold(rows, threshold)
    cm = confusion_matrix(y,pred,labels=labels)
    pd.DataFrame(cm,index=labels,columns=labels).to_csv(out/"confusion_matrix.csv")
    report = classification_report(y,pred,labels=labels,output_dict=True,zero_division=0)
    pd.DataFrame(report).T.to_csv(out/"classification_report.csv")
    fig, ax = plt.subplots(figsize=(11,9))
    im = ax.imshow(cm,cmap="Blues")
    n = len(labels)
    ax.set_xticks(range(n),labels,rotation=45,ha="right")
    ax.set_yticks(range(n),labels)
    ax.set(xlabel="Predicted",ylabel="Actual",title="Open-set ResNet18 - provisional test")
    for i in range(n):
        for j in range(n):
            ax.text(j,i,str(cm[i,j]),ha="center",va="center",
                    color="white" if cm[i,j]>cm.max()/2 else "black")
    fig.colorbar(im)
    fig.tight_layout()
    fig.savefig(out/"confusion_matrix.png",dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=HERE)
    p.add_argument("--csv",type=Path,default=HERE/"split_deneme.csv")
    p.add_argument("--checkpoint",type=Path,default=HERE/"sonuclar_resnet18_C30"/"best_resnet18.pt")
    p.add_argument("--output",type=Path,default=HERE/"sonuclar_unknown")
    p.add_argument("--device",choices=["auto","cpu","cuda"],default="auto")
    p.add_argument("--batch-size",type=int,default=32)
    a = p.parse_args()
    if a.batch_size<1:
        p.error("batch-size pozitif olmali.")
    if a.output.exists():
        raise SystemExit("Sonuc klasoru zaten var. --output ile yeni klasor secin.")
    for path in (a.csv,a.checkpoint):
        if not path.is_file():
            raise SystemExit(f"Dosya bulunamadi: {path}")
    df = pd.read_csv(a.csv)
    req = ["dosya","marka","grup","sinif","split"]
    if not set(req).issubset(df.columns) or df[req].isna().any().any():
        raise SystemExit("CSV kolonlari eksik veya bos.")
    if df.dosya.duplicated().any() or df.groupby("grup").split.nunique().max()!=1:
        raise SystemExit("Ayni fotograf veya grup birden fazla bolumde.")
    if not set(df.split).issubset({"train","validation","test"}):
        raise SystemExit("Gecersiz split.")
    if ((df.sinif=="unknown") & (df.split=="train")).any():
        raise SystemExit("Unknown train icinde.")
    classes = sorted(df.loc[df.sinif!="unknown","sinif"].unique().tolist())
    labels = classes + ["unknown"]
    rows = {s:df[df.split==s].reset_index(drop=True) for s in ("validation","test")}
    for s, data in rows.items():
        if set(data.sinif)!=set(labels):
            raise SystemExit(f"{s}: sinif eksik.")
    missing = [f for f in pd.concat(list(rows.values())).dosya if not (a.root/f).is_file()]
    if missing:
        print("Eksik dosya ornekleri:",*missing[:8],sep="\n")
        raise SystemExit(f"{len(missing)} fotograf eksik.")
    device = torch.device("cuda" if a.device=="auto" and torch.cuda.is_available()
                          else "cpu" if a.device=="auto" else a.device)
    if device.type=="cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA etkin degil.")
    ck = torch.load(a.checkpoint,map_location="cpu",weights_only=True)
    if list(ck["classes"]) != classes:
        raise SystemExit("Checkpoint sinif sirasi CSV ile uyusmuyor.")
    model = resnet18(weights=None)
    if ck.get("architecture")=="resnet18_dropout_linear":
        model.fc = nn.Sequential(nn.Dropout(float(ck["config"]["dropout"])),
                                 nn.Linear(model.fc.in_features,len(classes)))
    elif "fc.weight" in ck["model"]:
        model.fc = nn.Linear(model.fc.in_features,len(classes))
    else:
        raise SystemExit("Bilinmeyen checkpoint yapisi.")
    model.load_state_dict(ck["model"],strict=True)
    model.to(device).eval()
    start = time.perf_counter()
    a.output.mkdir(parents=True)
    print(f"UNKNOWN DENEMESI | ResNet18 epoch {ck['epoch']} | cihaz: {device}")
    print(pd.crosstab(df.sinif,df.split).to_string(),flush=True)
    val = predict(model,rows["validation"],a.root,device,a.batch_size,"validation",classes)
    # Predeclared grid; test is not used for threshold selection.
    # Include 0 and a reject-all boundary in case of saturated confidence.
    thresholds = np.r_[np.linspace(0.,1.,101), np.nextafter(1.,2.)]
    candidates = [measures(val,t,labels) for t in thresholds]
    table = pd.DataFrame(candidates)
    table.to_csv(a.output/"threshold_validation.csv",index=False)
    # Select by 11-class macro F1, then higher known coverage (lower threshold).
    best = max(candidates,key=lambda r:(r["macro_f1"],-r["threshold"]))
    threshold = best["threshold"]
    val["prediction"] = with_threshold(val,threshold)
    val.to_csv(a.output/"validation_predictions.csv",index=False,encoding="utf-8-sig")
    print("\nSecilen esik (validation):",threshold,flush=True)
    print(json.dumps(best,indent=2),flush=True)
    fig,ax = plt.subplots(figsize=(9,5))
    for col, name in [("macro_f1","11-class Macro F1"),("unknown_recall","Unknown recall"),
                      ("known_coverage","Known acceptance")]:
        ax.plot(table.threshold,table[col],label=name)
    ax.axvline(threshold,color="gray",linestyle="--",label=f"Selected {threshold:.2f}")
    ax.set(xlabel="Confidence threshold",ylabel="Score",ylim=(0,1.02))
    ax.legend()
    ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(a.output/"threshold_validation.png",dpi=150)
    plt.close(fig)
    val_auc = binary_curves(val,"validation",a.output)
    # Freeze threshold, then evaluate the test set once.
    test = predict(model,rows["test"],a.root,device,a.batch_size,"test",classes)
    test["prediction"] = with_threshold(test,threshold)
    test.to_csv(a.output/"test_predictions.csv",index=False,encoding="utf-8-sig")
    test_auc = binary_curves(test,"test",a.output)
    confusion(test,labels,threshold,a.output)
    unknown = test[test.sinif=="unknown"].copy()
    unknown["correct_rejection"] = unknown.prediction=="unknown"
    unknown.groupby("marka")["correct_rejection"].agg(["count","sum","mean"]).to_csv(
        a.output/"unknown_by_brand.csv")
    final = dict(model="ResNet18",epoch=int(ck["epoch"]),classes=labels,
                 threshold=threshold,selection="validation_11_class_macro_f1",
                 validation=best,validation_unknown_detection=val_auc,
                 test=measures(test,threshold,labels),test_unknown_detection=test_auc,
                 test_without_rejection=measures(test,0.,labels),
                 n_validation=len(val),n_test=len(test),
                 n_unknown_validation=int((val.sinif=="unknown").sum()),
                 n_unknown_test=int((test.sinif=="unknown").sum()),
                 total_seconds=time.perf_counter()-start,device=str(device),provisional=True,
                 unknown_evaluated=True)
    (a.output/"metrics.json").write_text(json.dumps(final,indent=2),encoding="utf-8")
    print(json.dumps(final,indent=2))
    print("Sonuclar:",a.output)
    print("Esik gecici veri ayrimina aittir; nihai veri setinde yeniden validation ile secilmeli.")


if __name__=="__main__":
    main()
