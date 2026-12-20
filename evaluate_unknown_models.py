"""Unknown threshold evaluation for seven trained classifiers; shared frozen-model helpers."""
import argparse
import hashlib
import json
import time
from pathlib import Path
from functools import lru_cache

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

from split_loader import load_split_csv, default_split_path

HERE = Path(__file__).resolve().parent


CLASSIC_MODELS = ("RandomForest", "XGBoost", "MLP")
GRADCAM_MODELS = ("CNN", "ResNet18", "ResNet18_Optimized")

def source_orientation(path):
    with Image.open(path) as im:
        return im.getexif().get(274, 1)

def raw64(im, orientation=1):
    # A trained on raw orientation, not EXIF-corrected pixels.
    reverse = {2: Image.Transpose.FLIP_LEFT_RIGHT, 3: Image.Transpose.ROTATE_180,
               4: Image.Transpose.FLIP_TOP_BOTTOM, 5: Image.Transpose.TRANSPOSE,
               6: Image.Transpose.ROTATE_90, 7: Image.Transpose.TRANSVERSE,
               8: Image.Transpose.ROTATE_270}
    if orientation in reverse:
        im = im.transpose(reverse[orientation])
    return np.asarray(im.convert("RGB").resize((64,64)), dtype=np.float32).reshape(-1) / np.float32(255)

@lru_cache(maxsize=1)
def read_classic(path):
    import joblib
    if not path.is_file():
        raise SystemExit(f"Klasik model dosyasi yok: {path}")
    # Only load a trusted, locally trained joblib file.
    d = joblib.load(path)
    aliases = {"BOYUT":"image_size", "le":"label_encoder", "rf":"random_forest", "xgb":"xgboost"}
    for key, alternate in aliases.items():
        if key not in d and alternate in d: d[key] = d[alternate]
    required = {"BOYUT","scaler","pca","le","rf","xgb","mlp"}
    if not required.issubset(d):
        raise SystemExit(f"Klasik model dosyasinda eksik anahtarlar: {required-set(d)}")
    if d["BOYUT"] != 64 or d["scaler"].n_features_in_ != 64*64*3 or d["pca"].n_features_in_ != 64*64*3:
        raise SystemExit("Klasik model ozellik boyutu uyusmuyor.")
    return d

def classic_verified(a, split_hash):
    d = read_classic(a.a_model)
    saved = d.get("split_sha256")
    if saved is not None and saved != split_hash:
        raise SystemExit("A modellerinin egitim CSV hash'i farkli.")
    if saved is None and not a.allow_unverified_a:
        raise SystemExit("A kaydinda CSV hash'i yok. Yalnizca ayni split ile egitildiginden eminseniz --allow-unverified-a kullanin.")
    return saved == split_hash

class ClassicModel:
    def __init__(self, d, name, classes):
        self.scaler, self.pca = d["scaler"], d["pca"]
        self.estimator = d[{"RandomForest":"rf", "XGBoost":"xgb", "MLP":"mlp"}[name]]
        labels = self.estimator.classes_
        if name == "XGBoost":
            labels = d["le"].inverse_transform(np.asarray(labels, dtype=int))
        labels = list(labels)
        if set(labels) != set(classes) or len(labels) != len(classes):
            raise SystemExit(f"{name}: egitim siniflari CSV ile farkli.")
        if self.estimator.n_features_in_ != self.pca.n_components_:
            raise SystemExit(f"{name}: PCA ve model boyutu farkli.")
        self.order = [labels.index(c) for c in classes]

    def predict_proba(self, x):
        z = self.pca.transform(self.scaler.transform(x))
        return np.asarray(self.estimator.predict_proba(z))[:, self.order]


class Photos(Dataset):
    def __init__(self, rows, root, classic=False):
        self.classic = classic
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
            return raw64(im) if self.classic else self.transform(ImageOps.exif_transpose(im).convert("RGB"))


@torch.inference_mode()
def predict(model, rows, root, device, batch_size, split, classes, hybrid=None):
    loader = DataLoader(Photos(rows, root, isinstance(model, ClassicModel)), batch_size=batch_size,
                        shuffle=False, num_workers=0, pin_memory=device.type=="cuda")
    all_probs = []
    for i, x in enumerate(loader, 1):
        p = batch_probs(model, hybrid, x, device)
        all_probs.append(p)
        if i % 10 == 0 or i == len(loader):
            print(f"{split}: batch {i}/{len(loader)}", flush=True)
    probs = np.concatenate(all_probs)
    if probs.shape != (len(rows), len(classes)) or not np.isfinite(probs).all():
        raise ValueError("Gecersiz model olasiliklari.")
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


def confusion(rows, labels, threshold, out, model_name):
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
    ax.set(xlabel="Predicted",ylabel="Actual",title=f"Open-set {model_name} - test")
    for i in range(n):
        for j in range(n):
            ax.text(j,i,str(cm[i,j]),ha="center",va="center",
                    color="white" if cm[i,j]>cm.max()/2 else "black")
    fig.colorbar(im)
    fig.tight_layout()
    fig.savefig(out/"confusion_matrix.png",dpi=150)
    plt.close(fig)


def evaluate_model(model, hybrid, model_name, out, a, rows, df, classes, labels, device, ck, split_hash, ck_hash):
    start = time.perf_counter()
    out.mkdir(parents=True)
    print(f"UNKNOWN DENEMESI | {model_name} epoch {ck['epoch']} | cihaz: {device}")
    print(pd.crosstab(df.sinif,df.split).to_string(),flush=True)
    val = predict(model,rows["validation"],a.root,device,a.batch_size,"validation",classes,hybrid)
    # Predeclared grid; test is not used for threshold selection.
    # Include 0 and a reject-all boundary in case of saturated confidence.
    thresholds = np.r_[np.linspace(0.,1.,101), np.nextafter(1.,2.)]
    candidates = [measures(val,t,labels) for t in thresholds]
    table = pd.DataFrame(candidates)
    table.to_csv(out/"threshold_validation.csv",index=False)
    # Select by all-class macro F1, then higher known coverage (lower threshold).
    best = max(candidates,key=lambda r:(r["macro_f1"],-r["threshold"]))
    threshold = best["threshold"]
    val["prediction"] = with_threshold(val,threshold)
    val.to_csv(out/"validation_predictions.csv",index=False,encoding="utf-8-sig")
    print("\nSecilen esik (validation):",threshold,flush=True)
    print(json.dumps(best,indent=2),flush=True)
    fig,ax = plt.subplots(figsize=(9,5))
    for col, name in [("macro_f1",f"{len(labels)}-class Macro F1"),("unknown_recall","Unknown recall"),
                      ("known_coverage","Known acceptance")]:
        ax.plot(table.threshold,table[col],label=name)
    ax.axvline(threshold,color="gray",linestyle="--",label=f"Selected {threshold:.2f}")
    ax.set(xlabel="Confidence threshold",ylabel="Score",ylim=(0,1.02))
    ax.legend()
    ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(out/"threshold_validation.png",dpi=150)
    plt.close(fig)
    val_auc = binary_curves(val,"validation",out)
    # Freeze threshold, then evaluate the test set once.
    test = predict(model,rows["test"],a.root,device,a.batch_size,"test",classes,hybrid)
    test["prediction"] = with_threshold(test,threshold)
    test.to_csv(out/"test_predictions.csv",index=False,encoding="utf-8-sig")
    test_auc = binary_curves(test,"test",out)
    confusion(test,labels,threshold,out,model_name)
    unknown = test[test.sinif=="unknown"].copy()
    unknown["correct_rejection"] = unknown.prediction=="unknown"
    unknown.groupby("marka")["correct_rejection"].agg(["count","sum","mean"]).to_csv(
        out/"unknown_by_brand.csv")
    final = dict(model=model_name,split_sha256=split_hash,cnn_checkpoint_sha256=ck_hash,epoch=ck["epoch"],classes=labels,
                 threshold=threshold,selection=f"validation_{len(labels)}_class_macro_f1",
                 validation=best,validation_unknown_detection=val_auc,
                 test=measures(test,threshold,labels),test_unknown_detection=test_auc,
                 test_without_rejection=measures(test,0.,labels),
                 n_validation=len(val),n_test=len(test),
                 n_unknown_validation=int((val.sinif=="unknown").sum()),
                 n_unknown_test=int((test.sinif=="unknown").sum()),
                 total_seconds=time.perf_counter()-start,device=str(device),provisional=True,
                 unknown_evaluated=True)
    (out/"metrics.json").write_text(json.dumps(final,indent=2),encoding="utf-8")
    print(json.dumps(final,indent=2))
    print("Sonuclar:",out)
    return final


class CNN(nn.Module):
    def __init__(self, n):
        super().__init__()
        layers = []
        c = 3
        for k in (16, 32, 64, 128):
            layers += [nn.Conv2d(c,k,3,padding=1),nn.BatchNorm2d(k), nn.ReLU(),nn.MaxPool2d(2)]
            c = k
        self.features = nn.Sequential(*layers)
        self.classifier = nn.Sequential(nn.AdaptiveAvgPool2d((4,4)),nn.Flatten(),
                                        nn.Linear(128*4*4,128),nn.ReLU(),nn.Dropout(.3),nn.Linear(128,n))
    def forward(self, x):
        return self.classifier(self.features(x))

def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def load_json(path):
    if not path.is_file():
        raise SystemExit(f"Dosya bulunamadi: {path}")
    return json.loads(path.read_text(encoding="utf-8-sig"))

def save_json(path,data):
    path.write_text(json.dumps(data,indent=2,ensure_ascii=False),encoding="utf-8")

def load_trained(a, name, classes, split_hash, device):
    if name in CLASSIC_MODELS:
        verified = classic_verified(a, split_hash)
        if not verified:
            print(f"UYARI: {name} egitim CSV hash'i kaydedilmemis; kullanici ayni split oldugunu onayladi.")
        return ClassicModel(read_classic(a.a_model), name, classes), None, {"epoch":None}, digest(a.a_model)
    folder={"CNN":a.cnn_dir,"ResNet18":a.baseline_dir,"ResNet18_Optimized":a.optimized_dir,
            "ResNet18_XGBoost":a.hybrid_dir}[name]
    meta=load_json(folder/"metrics.json")
    if meta.get("split_sha256")!=split_hash or meta.get("classes")!=classes:
        raise SystemExit(f"{name}: egitim CSV veya sinif sirasi farkli.")
    cp=(a.optimized_dir if name=="ResNet18_XGBoost" else folder)/("best_cnn.pt" if name=="CNN" else "best_resnet18.pt")
    if name in ("ResNet18_Optimized","ResNet18_XGBoost") and a.checkpoint is not None: cp=a.checkpoint
    if not cp.is_file():
        raise SystemExit(f"Checkpoint yok: {cp}")
    ck_hash=digest(cp)
    ck=torch.load(cp,map_location="cpu",weights_only=True)
    if list(ck["classes"])!=classes:
        raise SystemExit(f"{name}: checkpoint siniflari farkli.")
    if name=="CNN":
        net=CNN(len(classes))
    else:
        net=resnet18(weights=None)
        if ck.get("architecture")=="resnet18_dropout_linear":
            net.fc=nn.Sequential(nn.Dropout(float(ck["config"]["dropout"])),nn.Linear(net.fc.in_features,len(classes)))
        elif "fc.weight" in ck["model"]:
            net.fc=nn.Linear(net.fc.in_features,len(classes))
        else:
            raise SystemExit("Bilinmeyen checkpoint yapisi.")
    net.load_state_dict(ck["model"],strict=True)
    hybrid=None
    if name=="ResNet18_XGBoost":
        if meta.get("cnn_checkpoint_sha256")!=ck_hash:
            raise SystemExit("Hybrid farkli CNN checkpoint ile egitilmis.")
        xgb_path=folder/"best_xgboost.json"
        if not xgb_path.is_file(): raise SystemExit(f"Dosya bulunamadi: {xgb_path}")
        from xgboost import XGBClassifier
        hybrid=XGBClassifier()
        hybrid.load_model(str(xgb_path))
        if not np.array_equal(hybrid.classes_,np.arange(len(classes))) or hybrid.n_features_in_!=512:
            raise SystemExit("Hybrid model sinif veya ozellik boyutu uyusmuyor.")
        net.fc=nn.Identity()
    net.requires_grad_(False)
    return net.to(device).eval(),hybrid,ck,ck_hash

def batch_probs(net,hybrid,x,device):
    if isinstance(net, ClassicModel):
        p = net.predict_proba(x.cpu().numpy())
    else:
        z=net(x.to(device))
        p=z.softmax(1).cpu().numpy() if hybrid is None else np.asarray(hybrid.predict_proba(z.cpu().numpy()))
    if not np.isfinite(p).all(): raise ValueError("Gecersiz olasilik.")
    return p

def summary_plot(table,path,cols,title):
    ax=table.set_index("model")[cols].T.plot.bar(rot=20,ylim=(0,1.05),figsize=(11,5))
    ax.set(ylabel="Score",title=title)
    fig=ax.figure;fig.tight_layout();fig.savefig(path,dpi=150);plt.close(fig)

MODELS=GRADCAM_MODELS+("ResNet18_XGBoost",)+CLASSIC_MODELS

def add_model_arguments(p):
    p.add_argument("--a-model",type=Path,default=HERE/"sonuclar"/"model"/"klasik_modeller.joblib")
    p.add_argument("--allow-unverified-a",action="store_true", default=True,help="A kaydinda hash yoksa ayni egitim splitini kullandiginizi onaylayin.")
    p.add_argument("--cnn-dir",type=Path,default=HERE/"sonuclar"/"sonuclar_cnn")
    p.add_argument("--baseline-dir",type=Path,default=HERE/"sonuclar"/"sonuclar_resnet18")
    p.add_argument("--optimized-dir",type=Path,default=HERE/"sonuclar"/"sonuclar_resnet18_optimized")
    p.add_argument("--hybrid-dir",type=Path,default=HERE/"sonuclar"/"sonuclar_resnet18_xgboost")
    p.add_argument("--checkpoint",type=Path,help="Istege bagli optimize ResNet18 checkpoint yolu")
    p.add_argument("--models",nargs="+",choices=MODELS)

def prepare(a,p,mode,df=None):
    if a.batch_size<1: p.error("batch-size pozitif olmali.")
    if a.output.exists(): p.error(f"Sonuc klasoru zaten var: {a.output}. --output ile yeni klasor secin.")
    if df is None: df=load_split_csv(a.csv)
    classes=sorted(df.loc[df.sinif!="unknown","sinif"].unique().tolist())
    selected=list(dict.fromkeys(a.models or (GRADCAM_MODELS if mode=="gradcam" else MODELS)))
    if mode=="gradcam" and set(selected)-set(GRADCAM_MODELS): p.error("Standart Grad-CAM yalnizca CNN ve ResNet18 modellerine uygulanir.")
    device=torch.device("cuda" if a.device=="auto" and torch.cuda.is_available() else "cpu" if a.device=="auto" else a.device)
    if device.type=="cuda" and not torch.cuda.is_available(): p.error("CUDA etkin degil.")
    return df,classes,selected,device,digest(a.csv)

def check_photos(root,paths):
    missing=[f for f in paths if not (root/f).is_file()]
    if missing: raise SystemExit(f"{len(missing)} eksik fotograf: {missing[:3]}")

def begin(a,mode,selected,classes,device,split_hash,annotations=False):
    # Verify every model before writing outputs; load once more individually to limit VRAM use.
    for name in selected:
        net,hybrid,ck,ck_hash=load_trained(a,name,classes,split_hash,device)
        del net,hybrid,ck
    a.output.mkdir(parents=True)
    save_json(a.output/"run_info.json",dict(split_sha256=split_hash,models=selected,mode=mode,
        annotations_sha256=digest(a.annotations) if annotations else None))

def source_info(dest,a,name,split_hash,ck_hash,hybrid):
    save_json(dest/"source.json",dict(model=name,split_sha256=split_hash,checkpoint_sha256=ck_hash,
        xgboost_sha256=digest(a.hybrid_dir/"best_xgboost.json") if hybrid is not None else None,
        training_split_verified=classic_verified(a,split_hash) if name in CLASSIC_MODELS else True))

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=HERE)
    p.add_argument("--csv",type=Path,default=default_split_path(HERE))
    add_model_arguments(p)
    p.add_argument("--device",choices=["auto","cpu","cuda"],default="auto")
    p.add_argument("--batch-size",type=int,default=32)
    p.add_argument("--output",type=Path,default=HERE/"sonuclar"/"sonuclar_unknown_karsilastirma"/"tum_modeller_7")
    a=p.parse_args()
    df,classes,selected,device,split_hash=prepare(a,p,"unknown")
    labels=classes+["unknown"]
    rows={s:df[df.split==s].reset_index(drop=True) for s in ("validation","test")}
    for s,r in rows.items():
        if set(r.sinif)!=set(labels): p.error(f"{s}: eksik sinif.")
    check_photos(a.root,pd.concat(list(rows.values())).dosya)
    begin(a,"unknown",selected,classes,device,split_hash)
    results=[]
    for name in selected:
        net,hybrid,ck,ck_hash=load_trained(a,name,classes,split_hash,device)
        dest=a.output/name
        m=evaluate_model(net,hybrid,name,dest,a,rows,df,classes,labels,device,ck,split_hash,ck_hash)
        source_info(dest,a,name,split_hash,ck_hash,hybrid)
        results.append(dict(model=name,threshold=m["threshold"],test_accuracy=m["test"]["accuracy"],test_macro_f1=m["test"]["macro_f1"],
            unknown_precision=m["test"]["unknown_precision"],unknown_recall=m["test"]["unknown_recall"],unknown_f1=m["test"]["unknown_f1"],
            known_rejection_rate=m["test"]["known_rejection_rate"],unknown_false_acceptance_rate=m["test"]["unknown_false_acceptance_rate"],
            roc_auc=m["test_unknown_detection"]["roc_auc"],average_precision=m["test_unknown_detection"]["average_precision"]))
        del net,hybrid,ck
    table=pd.DataFrame(results)
    table.to_csv(a.output/"unknown_comparison.csv",index=False)
    summary_plot(table,a.output/"unknown_comparison.png",["test_accuracy","test_macro_f1","unknown_recall","unknown_f1","roc_auc","average_precision"],"Unknown: same test split")
    print(table.to_string(index=False),flush=True);print("Sonuclar:",a.output)


if __name__=="__main__":
    main()
