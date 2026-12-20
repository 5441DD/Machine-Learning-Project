"""Manual logo occlusion experiment on a fixed, stratified test subset."""
import argparse
import json
import random
from pathlib import Path

import pandas as pd
import numpy as np
import torch
from torchvision import transforms
from sklearn.metrics import accuracy_score, f1_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from evaluate_unknown_models import (ClassicModel, raw64, source_orientation, MODELS, Photos, add_model_arguments, prepare, check_photos, begin, source_info, load_trained, batch_probs, summary_plot, save_json)
from evaluate_unknown_models import load_json
from PIL import Image, ImageOps, ImageDraw

from split_loader import load_split_csv, default_split_path

HERE = Path(__file__).resolve().parent
SEED = 42


def read_image(root, name):
    with Image.open(root/name) as im:
        return ImageOps.exif_transpose(im).convert("RGB")


def write_state(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    temp.replace(path)


def make_sample(df, per_class):
    rows = df[(df.split=="test") & (df.sinif!="unknown")]
    rng = random.Random(SEED)
    selected = []
    for name, group in rows.groupby("sinif", sort=True):
        grouped = [g for _,g in group.groupby("grup",sort=True)]
        rng.shuffle(grouped)
        for g in grouped[:per_class]:
            row = g.iloc[rng.randrange(len(g))]
            selected.append(dict(dosya=row.dosya,sinif=name,grup=str(row.grup),
                                 status="pending",boxes=[]))
    rng.shuffle(selected)
    return selected


def annotate(records, state_path, root):
    import tkinter as tk
    from tkinter import messagebox
    from PIL import ImageTk
    win = tk.Tk()
    win.title("Logo isaretleme - arac marka projesi")
    w = min(1000, max(400,win.winfo_screenwidth()-100))
    h = min(640, max(220,win.winfo_screenheight()-240))
    index = next((i for i,r in enumerate(records) if r["status"]=="pending"),0)
    boxes, start, preview, photo, bounds = [], None, None, None, (0,0,1,1)
    header = tk.Label(win,font=("Segoe UI",12),wraplength=w)
    header.pack(pady=5)
    tk.Label(win,text="Fareyle gorunen marka amblemlerini ve marka yazilarini kutuya al. Model yazilarini degil.",
             wraplength=w).pack()
    canvas = tk.Canvas(win,width=w,height=h,bg="#202020",highlightthickness=0)
    canvas.pack()
    status = tk.Label(win)
    status.pack()
    buttons = tk.Frame(win)
    buttons.pack(pady=5)

    def render():
        nonlocal boxes,photo,bounds,start,preview
        start,preview=None,None
        row=records[index]
        im=read_image(root,row["dosya"])
        im.thumbnail((w,h),Image.Resampling.LANCZOS)
        iw,ih=im.size
        x,y=(w-iw)//2,(h-ih)//2
        bounds=(x,y,iw,ih)
        photo=ImageTk.PhotoImage(im)
        canvas.delete("all")
        canvas.create_image(x,y,anchor="nw",image=photo)
        boxes=[list(b) for b in row["boxes"]]
        redraw()
        done=sum(r["status"]!="pending" for r in records)
        header.config(text=f"{index+1}/{len(records)} | {row['sinif']} | {Path(row['dosya']).name}")
        status.config(text=f"Tamamlanan: {done}/{len(records)} | Kutular: {len(boxes)} | Durum: {row['status']}")

    def redraw():
        canvas.delete("box")
        x,y,iw,ih=bounds
        for a,b,c,d in boxes:
            canvas.create_rectangle(x+a*iw,y+b*ih,x+c*iw,y+d*ih,
                                    outline="#00ff70",width=2,tags="box")

    def point(e):
        x,y,iw,ih=bounds
        return (max(x,min(x+iw,e.x)),max(y,min(y+ih,e.y)))

    def press(e):
        nonlocal start,preview
        x,y,iw,ih=bounds
        if not (x<=e.x<=x+iw and y<=e.y<=y+ih):
            return
        start=point(e)
        preview=canvas.create_rectangle(*start,*start,outline="#ffff44",width=2)

    def drag(e):
        if start is not None and preview is not None:
            canvas.coords(preview,*start,*point(e))

    def release(e):
        nonlocal start,preview
        if start is None:
            return
        x,y,iw,ih=bounds
        xx,yy=point(e)
        x0,x1=sorted([start[0],xx]);y0,y1=sorted([start[1],yy])
        if x1-x0>=3 and y1-y0>=3:
            boxes.append([(x0-x)/iw,(y0-y)/ih,(x1-x)/iw,(y1-y)/ih])
        if preview is not None:
            canvas.delete(preview)
        start,preview=None,None
        redraw()
        status.config(text=f"Kutular: {len(boxes)}. Kaydet ile onayla.")

    def commit(kind):
        nonlocal index
        if kind=="marked" and not boxes:
            messagebox.showwarning("Logo yok","En az bir kutu ciz veya Logo yok sec.")
            return
        records[index]["status"]=kind
        records[index]["boxes"]=[list(b) for b in boxes] if kind=="marked" else []
        write_state(state_path,records)
        pending=[i for i,r in enumerate(records) if r["status"]=="pending"]
        if not pending:
            messagebox.showinfo("Tamamlandi","Isaretleme tamamlandi. Simdi test komutunu calistir.")
            win.destroy()
            return
        index=next((i for i in pending if i>index),pending[0])
        render()

    def prev():
        nonlocal index
        index=max(0,index-1)
        render()

    def undo():
        if boxes:
            boxes.pop()
            redraw()
            status.config(text=f"Kutular: {len(boxes)}")

    def clear():
        boxes.clear()
        redraw()
        status.config(text="Kutular temizlendi.")

    canvas.bind("<ButtonPress-1>",press)
    canvas.bind("<B1-Motion>",drag)
    canvas.bind("<ButtonRelease-1>",release)
    for label,action in [
        ("Onceki",prev),("Son kutuyu sil",undo),("Temizle",clear),
        ("Logo yok / gorunmuyor",lambda:commit("no_logo")),
        ("Kaydet ve ilerle",lambda:commit("marked")),
        ("Kapat",win.destroy)
    ]:
        tk.Button(buttons,text=label,command=action,padx=7,pady=5).pack(side="left",padx=3)
    render()
    win.mainloop()


def overlap(a,b):
    return a[0]<b[2] and a[2]>b[0] and a[1]<b[3] and a[3]>b[1]


def control_boxes(boxes, seed):
    rng=random.Random(seed)
    result=[]
    for a,b,c,d in boxes:
        w,h=c-a,d-b
        for _ in range(2000):
            x=rng.uniform(0,1-w);y=rng.uniform(0,1-h)
            candidate=[x,y,x+w,y+h]
            if not any(overlap(candidate,other) for other in boxes+result):
                result.append(candidate)
                break
        else:
            return None
    return result


def mask(im, boxes):
    out=im.copy()
    draw=ImageDraw.Draw(out)
    w,h=im.size
    for a,b,c,d in boxes:
        x0=max(0,min(w-1,int(a*w)))
        y0=max(0,min(h-1,int(b*h)))
        x1=max(x0,min(w-1,int(c*w)))
        y1=max(y0,min(h-1,int(d*h)))
        draw.rectangle((x0,y0,x1,y1),fill=(127,127,127))
    return out



TRANSFORM=transforms.Compose([transforms.Resize((224,224)),transforms.ToTensor(),transforms.Normalize([.485,.456,.406],[.229,.224,.225])])

def get_records(a,df,classes,create=False):
    valid=df[(df.split=="test")&(df.sinif!="unknown")].set_index("dosya")
    if a.annotations.exists():
        records=load_json(a.annotations)
    elif create:
        records=make_sample(df,a.per_class)
        a.annotations.parent.mkdir(parents=True,exist_ok=True)
        write_state(a.annotations,records)
    else:
        raise SystemExit("Once --mode annotate ile logo isaretleyin.")
    if not records or len({r["dosya"] for r in records})!=len(records):
        raise SystemExit("Bos veya tekrarli isaretleme.")
    for r in records:
        if r["dosya"] not in valid.index or valid.loc[r["dosya"],"sinif"]!=r["sinif"] or str(valid.loc[r["dosya"],"grup"])!=str(r["grup"]):
            raise SystemExit("Isaretleme guncel test ayrimi ile uyusmuyor.")
        if not (a.root/r["dosya"]).is_file(): raise SystemExit(f"Eksik fotograf: {r['dosya']}")
        if r["status"] not in (("marked","no_logo","pending") if create else ("marked","no_logo")):
            raise SystemExit("Isaretleme tamamlanmamis.")
        if r["status"]=="marked":
            if not r["boxes"] or not all(len(b)==4 and 0<=b[0]<b[2]<=1 and 0<=b[1]<b[3]<=1 for b in r["boxes"]):
                raise SystemExit("Gecersiz logo kutulari.")
    return records

def logo_test(net,hybrid,name,out,a,records,classes,device):
    marked=[r for r in records if r["status"]=="marked"]
    if not marked: raise SystemExit("Isaretlenmis logo yok.")
    out.mkdir(parents=True)
    results=[]
    for i,r in enumerate(marked):
        im=read_image(a.root,r["dosya"])
        ctrl=control_boxes(r["boxes"],42+i)
        imgs=[im,mask(im,r["boxes"])]+([mask(im,ctrl)] if ctrl is not None else [])
        if isinstance(net, ClassicModel):
            orientation=source_orientation(a.root/r["dosya"])
            batch=torch.stack([torch.from_numpy(raw64(x,orientation)) for x in imgs])
        else:
            batch=torch.stack([TRANSFORM(x) for x in imgs])
        probs=batch_probs(net,hybrid,batch,device)
        result=dict(dosya=r["dosya"],sinif=r["sinif"],grup=r["grup"],logo_boxes=json.dumps(r["boxes"]),control_boxes=json.dumps(ctrl))
        for variant,pr in zip(("original","logo_masked","control_masked"),probs):
            result[variant+"_prediction"]=classes[int(pr.argmax())]
            result[variant+"_true_confidence"]=float(pr[classes.index(r["sinif"])])
        results.append(result)
    df=pd.DataFrame(results)
    df.to_csv(out/"logo_predictions.csv",index=False)
    pd.DataFrame(records).to_csv(out/"sample_status.csv",index=False)
    def score(d,variant):
        return dict(n=len(d),accuracy=float(accuracy_score(d.sinif,d[variant+"_prediction"])),
             macro_f1=float(f1_score(d.sinif,d[variant+"_prediction"],labels=sorted(d.sinif.unique()),average="macro",zero_division=0)),
             mean_true_confidence=float(d[variant+"_true_confidence"].mean()))
    o=score(df,"original"); m=score(df,"logo_masked")
    summary=dict(model=name,sampled=len(records),annotated=len(marked),no_visible_logo=len(records)-len(marked),
                 original=o,logo_masked=m,accuracy_drop_percentage_points=100*(o["accuracy"]-m["accuracy"]))
    if "control_masked_prediction" in df:
        paired=df[df.control_masked_prediction.notna()]
        if len(paired):
            summary["random_control_matched_subset"]={k:score(paired,k) for k in ("original","logo_masked","control_masked")}
    per=[]
    for c,g in df.groupby("sinif"):
        per.append(dict(sinif=c,n=len(g),original_accuracy=score(g,"original")["accuracy"],logo_masked_accuracy=score(g,"logo_masked")["accuracy"]))
    pd.DataFrame(per).to_csv(out/"per_brand.csv",index=False)
    save_json(out/"metrics.json",summary)
    plot_table=pd.DataFrame([dict(condition="original",accuracy=o["accuracy"]),dict(condition="logo_masked",accuracy=m["accuracy"])])
    ax=plot_table.set_index("condition").plot.bar(rot=0,ylim=(0,1.05),legend=False,title=name)
    fig=ax.figure;fig.tight_layout();fig.savefig(out/"logo_comparison.png",dpi=150);plt.close(fig)
    row=dict(model=name,n=len(df),original_accuracy=o["accuracy"],logo_masked_accuracy=m["accuracy"],
             drop_pp=summary["accuracy_drop_percentage_points"],original_macro_f1=o["macro_f1"],logo_macro_f1=m["macro_f1"])
    control=summary.get("random_control_matched_subset")
    if control:
        row.update(control_n=control["original"]["n"],control_original_accuracy=control["original"]["accuracy"],
                   control_logo_accuracy=control["logo_masked"]["accuracy"],control_masked_accuracy=control["control_masked"]["accuracy"])
    return row

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=HERE)
    p.add_argument("--csv",type=Path,default=default_split_path(HERE))
    add_model_arguments(p)
    p.add_argument("--device",choices=["auto","cpu","cuda"],default="auto")
    p.add_argument("--batch-size",type=int,default=32)
    p.add_argument("--output",type=Path,default=HERE/"sonuclar"/"sonuclar_logo"/"tum_modeller_7")
    p.add_argument("--mode",choices=["annotate","test"],default="annotate")
    p.add_argument("--annotations",type=Path,default=HERE/"sonuclar"/"sonuclar_logo"/"annotations.json")
    p.add_argument("--per-class",type=int,default=5)
    a=p.parse_args()
    df=load_split_csv(a.csv)
    classes=sorted(df.loc[df.sinif!="unknown","sinif"].unique().tolist())
    if a.per_class<1: p.error("per-class pozitif olmali.")
    if a.mode=="annotate":
        annotate(get_records(a,df,classes,create=True),a.annotations,a.root)
        return
    df,classes,selected,device,split_hash=prepare(a,p,"logo",df)
    records=get_records(a,df,classes)
    if not any(r["status"]=="marked" for r in records): p.error("Isaretlenmis logo yok.")
    begin(a,"logo",selected,classes,device,split_hash,annotations=True)
    results=[]
    for name in selected:
        net,hybrid,ck,ck_hash=load_trained(a,name,classes,split_hash,device)
        dest=a.output/name
        results.append(logo_test(net,hybrid,name,dest,a,records,classes,device))
        source_info(dest,a,name,split_hash,ck_hash,hybrid)
        del net,hybrid,ck
    table=pd.DataFrame(results)
    table.to_csv(a.output/"comparison.csv",index=False)
    summary_plot(table,a.output/"comparison.png",["original_accuracy","logo_masked_accuracy"],"Logo occlusion: same photos")
    print(table.to_string(index=False));print("Sonuclar:",a.output)


if __name__=="__main__":
    main()
