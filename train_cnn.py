"""Ortak A/B CSV ile sifirdan CNN egitimi. Unknown egitim disindadir."""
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
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from split_loader import load_split_csv, default_split_path
from result_metrics import sync, evaluate_cnn, write_test_result, write_before_result

HERE = Path(__file__).resolve().parent
SEED = 42

class Cars(Dataset):
    def __init__(self, rows, root, classes, training=False):
        self.rows = rows.reset_index(drop=True)
        self.root = root
        self.classes = classes
        ops = [transforms.Resize((224, 224))]
        if training:
            ops += [transforms.RandomRotation(8), transforms.ColorJitter(brightness=.15, contrast=.15)]
        ops += [transforms.ToTensor(), transforms.Normalize([.485,.456,.406],[.229,.224,.225])]
        self.transform = transforms.Compose(ops)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows.iloc[i]
        with Image.open(self.root / row.dosya) as image:
            image = self.transform(ImageOps.exif_transpose(image).convert("RGB"))
        return image, self.classes[row.sinif]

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

def run_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    losses, ys, preds = 0., [], []
    for step, (x,y) in enumerate(loader, 1):
        x,y = x.to(device),y.to(device)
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

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=HERE, help="data/fotograflar klasorunun bulundugu proje klasoru")
    p.add_argument("--csv", type=Path, default=default_split_path(HERE))
    p.add_argument("--epochs",type=int,default=10)
    p.add_argument("--batch-size",type=int,default=32)
    p.add_argument("--lr",type=float,default=.001)
    p.add_argument("--device",choices=["auto","cpu","cuda"],default="auto")
    p.add_argument("--output", type=Path, default=HERE/"sonuclar"/"sonuclar_cnn")
    a = p.parse_args()
    if min(a.epochs,a.batch_size) < 1 or a.lr <= 0: p.error("epochs, batch-size ve lr pozitif olmali.")
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(SEED)
    device=torch.device("cuda" if a.device=="auto" and torch.cuda.is_available() else "cpu" if a.device=="auto" else a.device)
    if device.type=="cuda" and not torch.cuda.is_available(): raise SystemExit("CUDA etkin degil. --device cpu kullanin.")
    df=load_split_csv(a.csv)
    if df.dosya.duplicated().any() or df.groupby("grup").split.nunique().max()!=1:
        raise SystemExit("Ayni foto veya grup birden fazla bolumde.")
    if ((df.sinif=="unknown")&(df.split=="train")).any(): raise SystemExit("Unknown train icinde!")
    missing=[p for p in df.dosya if not (a.root/p).is_file()]
    if missing:
        print("Eksik dosya ornekleri:",*missing[:8],sep="\n")
        raise SystemExit(f"{len(missing)} dosya eksik. --root proje klasorunu kontrol edin.")
    classes=sorted(df.loc[df.sinif!="unknown","sinif"].unique())
    index={name:i for i,name in enumerate(classes)}
    known=df[df.sinif!="unknown"]
    subsets={s:known[known.split==s] for s in ("train","validation","test")}
    for s,rows in subsets.items():
        if set(rows.sinif)!=set(classes): raise SystemExit(f"{s}: sinif eksik.")
    pin=device.type=="cuda"
    loaders={s:DataLoader(Cars(rows,a.root,index,s=="train"),batch_size=a.batch_size,shuffle=s=="train",
                            num_workers=0,pin_memory=pin) for s,rows in subsets.items()}
    print("DENEME / gecici veri ayrimi")
    print("Cihaz:",device,torch.cuda.get_device_name(0) if pin else "")
    print(pd.crosstab(df.sinif,df.split).to_string(),flush=True)
    if a.output.exists():
        p.error("Sonuc klasoru zaten var. Eskileri korumak icin --output ile yeni klasor secin.")
    a.output.mkdir(parents=True)
    model=CNN(len(classes)).to(device)
    criterion=nn.CrossEntropyLoss()
    opt=torch.optim.Adam(model.parameters(),lr=a.lr)
    best=-1.; history=[]; start=time.perf_counter(); training_seconds=0.0
    for epoch in range(1,a.epochs+1):
        print(f"\nEpoch {epoch}/{a.epochs}",flush=True)
        sync(device)
        t_train=time.perf_counter()
        tl,ta,tf,*_=run_epoch(model,loaders["train"],criterion,device,opt)
        sync(device)
        training_seconds += time.perf_counter()-t_train
        vl,va,vf,*_=run_epoch(model,loaders["validation"],criterion,device)
        history.append(dict(epoch=epoch,train_loss=tl,train_accuracy=ta,train_f1_macro=tf,
                            val_loss=vl,val_accuracy=va,val_f1_macro=vf))
        pd.DataFrame(history).to_csv(a.output/"history.csv",index=False)
        print(f"Train acc {ta:.2%} | Val acc {va:.2%} | Val macro F1 {vf:.4f}",flush=True)
        if vf>best:
            best=vf
            torch.save({"model":model.state_dict(),"classes":classes,"epoch":epoch},a.output/"best_cnn.pt")
    checkpoint=torch.load(a.output/"best_cnn.pt",map_location=device,weights_only=True)
    model.load_state_dict(checkpoint["model"])
    _,val_acc,val_f1,_,_,val_top3,val_ms=evaluate_cnn(model,loaders["validation"],criterion,device)
    write_before_result(a.output,"CNN",val_acc,val_top3,val_f1,training_seconds,val_ms)
    loss,acc,f1,y,pred,top3,tahmin_ms=evaluate_cnn(model,loaders["test"],criterion,device)
    train_eval=DataLoader(Cars(subsets["train"],a.root,index),batch_size=a.batch_size,shuffle=False,num_workers=0,pin_memory=pin)
    _,train_acc,*_=evaluate_cnn(model,train_eval,criterion,device,collect_top3=False)
    write_test_result(a.output,"CNN",acc,top3,f1,training_seconds,tahmin_ms,train_acc)
    report=classification_report(y,pred,labels=range(len(classes)),target_names=classes,output_dict=True,zero_division=0)
    pd.DataFrame(report).T.to_csv(a.output/"classification_report.csv")
    cm=confusion_matrix(y,pred,labels=range(len(classes)))
    pd.DataFrame(cm,index=classes,columns=classes).to_csv(a.output/"confusion_matrix.csv")
    fig,ax=plt.subplots(figsize=(10,8)); im=ax.imshow(cm,cmap="Blues")
    ax.set_xticks(range(len(classes)),classes,rotation=45,ha="right");ax.set_yticks(range(len(classes)),classes)
    ax.set(xlabel="Tahmin",ylabel="Gercek",title="CNN deneme - karisiklik matrisi")
    for i in range(len(classes)):
        for j in range(len(classes)): ax.text(j,i,str(cm[i,j]),ha="center",va="center",color="white" if cm[i,j]>cm.max()/2 else "black")
    fig.colorbar(im);fig.tight_layout();fig.savefig(a.output/"confusion_matrix.png",dpi=150);plt.close(fig)
    h=pd.DataFrame(history)
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for ax,metric in zip(axes,("loss","accuracy")):
        ax.plot(h.epoch,h["train_"+metric],label="Train"); ax.plot(h.epoch,h["val_"+metric],label="Validation")
        ax.set(xlabel="Epoch",title=metric); ax.legend()
    fig.tight_layout();fig.savefig(a.output/"learning_curves.png",dpi=150);plt.close(fig)
    results=dict(split_sha256=hashlib.sha256(a.csv.read_bytes()).hexdigest(),classes=classes,
                 test_accuracy=acc,test_macro_f1=f1,test_loss=loss,best_epoch=checkpoint["epoch"],
                 seconds=time.perf_counter()-start,training_seconds=training_seconds,test_top3=top3,
                 test_prediction_ms=tahmin_ms,train_accuracy=train_acc,device=str(device),
                 model="CNN",pretrained=False,provisional=True,unknown_evaluated=False)
    (a.output/"metrics.json").write_text(json.dumps(results,indent=2),encoding="utf-8")
    print(json.dumps(results,indent=2))
    print("Sonuclar:",a.output)
    print("Unknown esik testi ve nihai gruplandirma bu denemeye dahil degil.")

if __name__=="__main__":
    main()
