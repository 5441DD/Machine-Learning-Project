"""Evaluate existing checkpoints on identical synthetic corruptions; no training."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image, ImageOps, ImageEnhance, ImageFilter
import matplotlib
matplotlib.use("Agg")
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, f1_score
from logo_test import read_image
from evaluate_unknown_models import (ClassicModel, raw64, source_orientation, MODELS, Photos, add_model_arguments, prepare, check_photos, begin, source_info, load_trained, batch_probs, summary_plot, save_json)
import matplotlib.pyplot as plt

from split_loader import load_split_csv, default_split_path

HERE = Path(__file__).resolve().parent
CONDITIONS = ("normal", "karanlik", "bulanik", "uzak")


def corrupt(im, condition):
    if condition == "normal":
        return im
    if condition == "karanlik":
        return ImageEnhance.Brightness(im).enhance(.3)
    if condition == "bulanik":
        return im.filter(ImageFilter.GaussianBlur(radius=im.width/100))
    if condition == "uzak":
        return im.resize((max(1,im.width//8),max(1,im.height//8))).resize(im.size)
    raise ValueError(condition)



class ConditionPhotos(Photos):
    def __init__(self,rows,root,condition,classic=False):
        super().__init__(rows,root,classic)
        self.condition=condition
    def __getitem__(self,i):
        im=read_image(self.root,self.rows.iloc[i].dosya)
        im=corrupt(im,self.condition)
        if self.classic:
            return raw64(im,source_orientation(self.root/self.rows.iloc[i].dosya))
        return self.transform(im)

def hard_test(net,hybrid,name,out,a,known,classes,device):
    out.mkdir(parents=True)
    labels=known.sinif.to_numpy()
    rows=[]; per=[]; predictions=[]
    for condition in CONDITIONS:
        loader=DataLoader(ConditionPhotos(known,a.root,condition,isinstance(net,ClassicModel)),batch_size=a.batch_size,shuffle=False,num_workers=0)
        probs=np.concatenate([batch_probs(net,hybrid,x,device) for x in loader])
        pred=np.asarray(classes)[probs.argmax(1)]
        rows.append(dict(model=name,kosul=condition,n=len(labels),accuracy=accuracy_score(labels,pred),
                         macro_f1=f1_score(labels,pred,labels=classes,average="macro",zero_division=0)))
        for c in classes:
            sel=labels==c
            per.append(dict(model=name,marka=c,kosul=condition,n=int(sel.sum()),accuracy=float((labels[sel]==pred[sel]).mean())))
        predictions.append(pd.DataFrame(dict(dosya=known.dosya,sinif=labels,kosul=condition,prediction=pred)))
    pd.concat(predictions).to_csv(out/"predictions.csv",index=False)
    pd.DataFrame(per).to_csv(out/"per_brand.csv",index=False)
    table=pd.DataFrame(rows)
    table.to_csv(out/"metrics.csv",index=False)
    pivot=pd.DataFrame(per).pivot(index="marka",columns="kosul",values="accuracy").reindex(columns=CONDITIONS)
    fig,ax=plt.subplots(figsize=(7,max(4,len(classes)*.4)))
    im=ax.imshow(pivot,cmap="Blues",vmin=0,vmax=1,aspect="auto")
    ax.set_xticks(range(len(CONDITIONS)),CONDITIONS);ax.set_yticks(range(len(pivot)),pivot.index)
    fig.colorbar(im,ax=ax,label="Accuracy");ax.set_title(name)
    fig.tight_layout();fig.savefig(out/"per_brand.png",dpi=150);plt.close(fig)
    return table

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=HERE)
    p.add_argument("--csv",type=Path,default=default_split_path(HERE))
    add_model_arguments(p)
    p.add_argument("--device",choices=["auto","cpu","cuda"],default="auto")
    p.add_argument("--batch-size",type=int,default=32)
    p.add_argument("--output",type=Path,default=HERE/"sonuclar"/"sonuclar_zor_kosullar"/"tum_modeller_7")
    a=p.parse_args()
    df,classes,selected,device,split_hash=prepare(a,p,"hard")
    known=df[(df.split=="test")&(df.sinif!="unknown")].reset_index(drop=True)
    if set(known.sinif)!=set(classes): p.error("Test sinif eksik.")
    check_photos(a.root,known.dosya)
    begin(a,"hard",selected,classes,device,split_hash)
    results=[]
    for name in selected:
        net,hybrid,ck,ck_hash=load_trained(a,name,classes,split_hash,device)
        dest=a.output/name
        results.append(hard_test(net,hybrid,name,dest,a,known,classes,device))
        source_info(dest,a,name,split_hash,ck_hash,hybrid)
        del net,hybrid,ck
    table=pd.concat(results,ignore_index=True)
    table.to_csv(a.output/"comparison.csv",index=False)
    t=a.output/"tablolar"; g=a.output/"grafikler"; t.mkdir();g.mkdir()
    wide=table.pivot(index="kosul",columns="model",values="accuracy").reindex(CONDITIONS)
    wide.to_csv(t/"zor_kosullar.csv")
    table.to_csv(t/"zor_kosullar_detay.csv",index=False)
    ax=wide.plot.bar(rot=0,ylim=(0,1.05),figsize=(10,5))
    ax.set(ylabel="Accuracy",title="Hard conditions: same test photos")
    fig=ax.figure;fig.tight_layout();fig.savefig(g/"zor_kosullar.png",dpi=150);plt.close(fig)
    for name in selected:
        per=pd.read_csv(a.output/name/"per_brand.csv")
        per.pivot(index="marka",columns="kosul",values="accuracy").reindex(columns=CONDITIONS).to_csv(t/f"zor_kosullar_marka_{name}.csv")
    print(table.to_string(index=False));print("Sonuclar:",a.output)


if __name__=="__main__":
    main()
