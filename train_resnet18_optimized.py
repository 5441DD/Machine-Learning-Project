"""ResNet18: ayni gecici veri ayriminda 3 duzenlilestirme denemesi."""
import argparse
import hashlib
import json
import random
import time
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.models import resnet18, ResNet18_Weights
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from result_metrics import evaluate_cnn, sync, write_test_result

from split_loader import load_split_csv, default_split_path

HERE = Path(__file__).resolve().parent
SEED = 42

class Cars(Dataset):
    def __init__(self, rows, root, classes, training=False):
        self.rows = rows.reset_index(drop=True)
        self.root = root
        self.classes = classes
        ops = [transforms.Resize((224, 224))]
        if training:
            ops += [transforms.RandomAffine(degrees=10, translate=(.05,.05), scale=(.90,1.05)),
                    transforms.ColorJitter(brightness=.2, contrast=.2, saturation=.1)]
        ops += [transforms.ToTensor(), transforms.Normalize([.485,.456,.406],[.229,.224,.225])]
        self.transform = transforms.Compose(ops)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows.iloc[i]
        with Image.open(self.root / row.dosya) as image:
            image = self.transform(ImageOps.exif_transpose(image).convert("RGB"))
        return image, self.classes[row.sinif]

def build_model(n, dropout):
    print("ImageNet on egitimli ResNet18 agirliklari yukleniyor.", flush=True)
    print("Ilk calistirmada internetten indirilebilir.", flush=True)
    model = resnet18(weights=ResNet18_Weights.DEFAULT)
    for p in model.parameters():
        p.requires_grad = False
    model.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(model.fc.in_features, n))
    return model

def run_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    # Dondurulan katmanlarda BatchNorm istatistikleri de sabit kalir.
    if training:
        for module in model.modules():
            if isinstance(module, nn.BatchNorm2d) and not any(p.requires_grad for p in module.parameters()):
                module.eval()
    losses, ys, preds = 0., [], []
    for step, (x,y) in enumerate(loader, 1):
        x,y = x.to(device, non_blocking=True),y.to(device, non_blocking=True)
        with torch.set_grad_enabled(training):
            scores = model(x)
            loss = criterion(scores,y)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        losses += loss.item()*len(y)
        ys.extend(y.cpu().tolist())
        preds.extend(scores.detach().argmax(1).cpu().tolist())
        if training and (step % 10 == 0 or step == len(loader)):
            print(f"  Batch {step}/{len(loader)} - loss {loss.item():.4f}",flush=True)
    return losses/len(ys), accuracy_score(ys,preds), f1_score(ys,preds,average="macro",zero_division=0), ys, preds

# Kucuk, kontrollu parametre aramasi (tam faktoriyel grid degildir).
CONFIGS = [
    dict(name="A", batch_size=32, dropout=.3, lr=.0003, backbone_lr=.00003),
    dict(name="B", batch_size=32, dropout=.5, lr=.0003, backbone_lr=.00003),
    dict(name="C", batch_size=16, dropout=.3, lr=.0003, backbone_lr=.00003),
]
HEAD_EPOCHS = 3
WEIGHT_DECAY = .0001
PATIENCE = 4

def seed_all():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

def train_one(cfg, a, subsets, classes, device, out):
    seed_all()
    out.mkdir()
    idx = {name:i for i,name in enumerate(classes)}
    loaders = {
        s:DataLoader(Cars(subsets[s],a.root,idx,s=="train"),
                     batch_size=cfg["batch_size"],shuffle=s=="train",
                     num_workers=0,pin_memory=device.type=="cuda")
        for s in ("train","validation")
    }
    model = build_model(len(classes),cfg["dropout"]).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW([
        {"params":model.fc.parameters(),"lr":cfg["lr"]},
        {"params":model.layer4.parameters(),"lr":cfg["backbone_lr"]},
    ],weight_decay=WEIGHT_DECAY)
    best, stale, history = -1., 0, []
    start = time.perf_counter()
    training_seconds = 0.0
    for epoch in range(1,a.epochs+1):
        if epoch == HEAD_EPOCHS+1:
            for param in model.layer4.parameters():
                param.requires_grad = True
            stale = 0
            print("Fine-tuning: son ResNet blogu acildi.",flush=True)
        print(f"\nDeneme {cfg['name']} | Epoch {epoch}/{a.epochs}",flush=True)
        sync(device)
        t_train = time.perf_counter()
        tl,ta,tf,*_ = run_epoch(model,loaders["train"],criterion,device,optimizer)
        sync(device)
        training_seconds += time.perf_counter()-t_train
        vl,va,vf,*_ = run_epoch(model,loaders["validation"],criterion,device)
        history.append(dict(epoch=epoch,phase="head" if epoch<=HEAD_EPOCHS else "fine_tune",
                            train_loss=tl,train_accuracy=ta,train_f1_macro=tf,
                            val_loss=vl,val_accuracy=va,val_f1_macro=vf))
        pd.DataFrame(history).to_csv(out/"history.csv",index=False)
        print(f"Train acc {ta:.2%} | Val acc {va:.2%} | Val macro F1 {vf:.4f}",flush=True)
        if vf > best:
            best = vf
            best_row = history[-1].copy()
            stale = 0
            torch.save({"model":model.state_dict(),"classes":classes,"epoch":epoch,
                        "config":cfg,"architecture":"resnet18_dropout_linear"},out/"best_resnet18.pt")
        elif epoch>HEAD_EPOCHS:
            stale += 1
        if stale >= PATIENCE:
            print("Early stopping: dogrulama Macro F1 gelismedi.",flush=True)
            break
    h = pd.DataFrame(history)
    fig,axes = plt.subplots(1,3,figsize=(14,4))
    for ax,metric in zip(axes,("loss","accuracy","f1_macro")):
        ax.plot(h.epoch,h["train_"+metric],label="Train")
        ax.plot(h.epoch,h["val_"+metric],label="Validation")
        ax.axvline(best_row["epoch"],ls="--",color="gray")
        ax.set(xlabel="Epoch",title=metric)
        ax.legend()
    fig.tight_layout()
    fig.savefig(out/"learning_curves.png",dpi=150)
    plt.close(fig)
    result = dict(**cfg,best_epoch=best_row["epoch"],epochs_run=len(history),
                  val_accuracy=best_row["val_accuracy"],val_f1_macro=best,
                  train_accuracy=best_row["train_accuracy"],val_loss=best_row["val_loss"],
                  seconds=time.perf_counter()-start,training_seconds=training_seconds)
    (out/"metrics_validation.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    return result

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=HERE)
    p.add_argument("--csv",type=Path,default=default_split_path(HERE))
    p.add_argument("--epochs",type=int,default=15)
    p.add_argument("--device",choices=["auto","cpu","cuda"],default="auto")
    p.add_argument("--output",type=Path,default=HERE/ "sonuclar" /"sonuclar_resnet18_optimized")
    a=p.parse_args()
    if a.epochs<=HEAD_EPOCHS:
        p.error("--epochs en az 4 olmali.")
    device=torch.device("cuda" if a.device=="auto" and torch.cuda.is_available() else "cpu" if a.device=="auto" else a.device)
    if device.type=="cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA etkin degil.")
    if a.output.exists():
        raise SystemExit("Sonuc klasoru zaten var. Eskileri korumak icin --output ile yeni klasor secin.")
    df=load_split_csv(a.csv)
    if df[["dosya","grup","split","sinif"]].isna().any().any():
        raise SystemExit("CSV'de bos etiket, grup, split veya dosya yolu.")
    if df.dosya.duplicated().any() or df.groupby("grup").split.nunique().max()!=1:
        raise SystemExit("Ayni foto veya grup birden fazla bolumde.")
    if not set(df.split).issubset({"train","validation","test"}):
        raise SystemExit("Gecersiz split.")
    if ((df.sinif=="unknown")&(df.split=="train")).any():
        raise SystemExit("Unknown train icinde!")
    known=df[df.sinif!="unknown"]
    missing=[path for path in known.dosya if not (a.root/path).is_file()]
    if missing:
        print("Eksik dosya ornekleri:",*missing[:8],sep="\n")
        raise SystemExit(f"{len(missing)} dosya eksik. --root kontrol edin.")
    classes=sorted(known.sinif.unique())
    subsets={s:known[known.split==s] for s in ("train","validation","test")}
    for s,rows in subsets.items():
        if set(rows.sinif)!=set(classes):
            raise SystemExit(f"{s}: sinif eksik.")
    a.output.mkdir(parents=True)
    print("GECICI VERI AYRIMI / ResNet18 optimizasyonu")
    print("Cihaz:",device,torch.cuda.get_device_name(0) if device.type=="cuda" else "")
    print(pd.crosstab(df.sinif,df.split).to_string(),flush=True)
    print("3 deneme; secim sadece validation Macro F1 ile.",flush=True)
    start=time.perf_counter()
    results=[]
    for cfg in CONFIGS:
        print("\nParametreler:",cfg,flush=True)
        result=train_one(cfg,a,subsets,classes,device,a.output/cfg["name"])
        results.append(result)
        pd.DataFrame(results).to_csv(a.output/"comparison.csv",index=False)
        if device.type=="cuda":
            torch.cuda.empty_cache()
    ranking=pd.DataFrame(results).sort_values("val_f1_macro",ascending=False,kind="stable")
    ranking.to_csv(a.output/"comparison.csv",index=False)
    print("\nDOGRULAMA KARSILASTIRMASI")
    print(ranking.to_string(index=False),flush=True)
    winner=max(results,key=lambda r:r["val_f1_macro"])
    print("Secilen:",winner["name"],flush=True)
    import shutil
    checkpoint_path=a.output/"best_resnet18.pt"
    shutil.copy2(a.output/winner["name"]/"best_resnet18.pt",checkpoint_path)
    checkpoint=torch.load(checkpoint_path,map_location=device,weights_only=True)
    # Test yalnizca validation ile secilen aday icin kullanilir.
    model=resnet18(weights=None)
    model.fc=nn.Sequential(nn.Dropout(checkpoint["config"]["dropout"]),nn.Linear(model.fc.in_features,len(classes)))
    model.load_state_dict(checkpoint["model"])
    model.to(device)
    index={name:i for i,name in enumerate(classes)}
    test_loader=DataLoader(Cars(subsets["test"],a.root,index),batch_size=winner["batch_size"],
                           shuffle=False,num_workers=0,pin_memory=device.type=="cuda")
    criterion=nn.CrossEntropyLoss()
    loss,acc,f1,y,pred,top3,tahmin_ms=evaluate_cnn(model,test_loader,criterion,device)
    train_eval=DataLoader(Cars(subsets["train"],a.root,index),batch_size=winner["batch_size"],shuffle=False,num_workers=0,pin_memory=device.type=="cuda")
    _,train_acc,*_=evaluate_cnn(model,train_eval,criterion,device,collect_top3=False)
    write_test_result(a.output,"ResNet18-Optimized",acc,top3,f1,winner["training_seconds"],tahmin_ms,train_acc)
    report=classification_report(y,pred,labels=range(len(classes)),target_names=classes,output_dict=True,zero_division=0)
    pd.DataFrame(report).T.to_csv(a.output/"classification_report.csv")
    cm=confusion_matrix(y,pred,labels=range(len(classes)))
    pd.DataFrame(cm,index=classes,columns=classes).to_csv(a.output/"confusion_matrix.csv")
    fig,ax=plt.subplots(figsize=(10,8))
    im=ax.imshow(cm,cmap="Blues")
    ax.set_xticks(range(len(classes)),classes,rotation=45,ha="right")
    ax.set_yticks(range(len(classes)),classes)
    ax.set(xlabel="Tahmin",ylabel="Gercek",title="Optimized ResNet18 - gecici test")
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j,i,str(cm[i,j]),ha="center",va="center",color="white" if cm[i,j]>cm.max()/2 else "black")
    fig.colorbar(im)
    fig.tight_layout()
    fig.savefig(a.output/"confusion_matrix.png",dpi=150)
    plt.close(fig)
    metrics=dict(split_sha256=hashlib.sha256(a.csv.read_bytes()).hexdigest(),classes=classes,model="ResNet18",pretrained="ImageNet",selected_config=winner,
                 test_accuracy=acc,test_macro_f1=f1,test_loss=loss,
                 total_seconds=time.perf_counter()-start,device=str(device),
                 training_seconds=winner["training_seconds"],test_top3=top3,test_prediction_ms=tahmin_ms,train_accuracy=train_acc,
                 provisional=True,unknown_evaluated=False,selection="validation_f1_macro")
    (a.output/"metrics.json").write_text(json.dumps(metrics,indent=2),encoding="utf-8")
    print(json.dumps(metrics,indent=2))
    print("Sonuclar:",a.output)
    print("Unknown ve nihai gruplandirma bu denemeye dahil degil.")

if __name__=="__main__":
    main()
