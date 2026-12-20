"""Grad-CAM for the three CNN classifiers, using one shared logo-test sample."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps, ImageDraw
import torch
from torch import nn
from torch.nn import functional as F
from torchvision import transforms
from torchvision.models import resnet18
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from split_loader import load_split_csv, default_split_path
from evaluate_unknown_models import (MODELS, Photos, add_model_arguments, prepare, check_photos, begin, source_info, load_trained, batch_probs, summary_plot, save_json)
from evaluate_unknown_models import CNN
from logo_test import get_records, read_image, mask

HERE = Path(__file__).resolve().parent
SIZE = 224
TRANSFORM = transforms.Compose([
    transforms.Resize((SIZE, SIZE)), transforms.ToTensor(),
    transforms.Normalize([.485, .456, .406], [.229, .224, .225]),
])


def gradcam(model, image, device, target=None):
    """CAM on the final spatial block, using the class logit, not softmax."""
    captured = {}
    def capture(_module, _inputs, output):
        captured["activation"] = output
    handle = (model.features[-2] if isinstance(model,CNN) else model.layer4[-1]).register_forward_hook(capture)
    try:
        with torch.enable_grad():
            x = TRANSFORM(image).unsqueeze(0).to(device).requires_grad_(True)
            logits = model(x)
            probs = logits.detach().softmax(dim=1)[0]
            pred = int(probs.argmax().item())
            target = pred if target is None else int(target)
            act = captured["activation"]
            grad = torch.autograd.grad(logits[0,target], act)[0]
            weights = grad.mean(dim=(2,3), keepdim=True)
            raw = (weights*act).sum(dim=1,keepdim=True).relu()
            cam = F.interpolate(raw, size=(SIZE,SIZE), mode="bilinear",
                                align_corners=False)[0,0].detach().cpu().numpy()
            if not np.isfinite(cam).all():
                raise RuntimeError("Grad-CAM NaN veya sonsuz deger iceriyor.")
            # Normalise each map separately for visualisation; intensities are relative.
            top = float(cam.max())
            cam = cam/top if top>0 else np.zeros_like(cam)
            return cam, pred, float(probs[pred]), float(probs[target]), target, top
    finally:
        handle.remove()

def overlay(image, cam):
    rgb = np.asarray(image.resize((SIZE,SIZE),Image.Resampling.BILINEAR),
                     dtype=np.float32)/255.
    cmap = plt.get_cmap("turbo")(np.clip(cam,0,1))[...,:3]
    alpha = .55*np.clip(cam,0,1)[...,None]
    return np.clip(rgb*(1-alpha)+cmap*alpha,0,1)

def logo_mass(cam, boxes):
    """Fraction of relative positive CAM inside annotated logo boxes (descriptive)."""
    if not boxes or cam.sum()<=0:
        return None,None
    region = np.zeros(cam.shape,dtype=bool)
    for a,b,c,d in boxes:
        x0,y0 = max(0,int(a*SIZE)),max(0,int(b*SIZE))
        x1,y1 = min(SIZE,int(np.ceil(c*SIZE))),min(SIZE,int(np.ceil(d*SIZE)))
        region[y0:y1,x0:x1] = True
    return float(cam[region].sum()/cam.sum()),float(region.mean())

def render(path, image, cam, masked, masked_cam, true_name, pred, prob,
           masked_pred, masked_prob, target, zero, masked_zero, model_name):
    cols = 4 if masked is not None else 2
    fig, axes = plt.subplots(1,cols,figsize=(3.4*cols,4.1),squeeze=False)
    axes=axes.ravel()
    axes[0].imshow(image.resize((SIZE,SIZE)))
    axes[0].set_title(f"Original\nTrue: {true_name}")
    axes[1].imshow(overlay(image,cam))
    axes[1].set_title(f"Grad-CAM: {target}\nPred: {pred} ({prob:.1%})" + ("\nNo positive CAM" if zero else ""))
    if masked is not None:
        axes[2].imshow(masked.resize((SIZE,SIZE)))
        axes[2].set_title("Logo masked")
        axes[3].imshow(overlay(masked,masked_cam))
        axes[3].set_title(f"Same target: {target}\nPred: {masked_pred} ({masked_prob:.1%})" +
                          ("\nNo positive CAM" if masked_zero else ""))
    for ax in axes:
        ax.axis("off")
    fig.suptitle(f"{model_name} | Grad-CAM",fontsize=13)
    fig.text(.5,.015,"224 x 224 model input; each heatmap scaled independently. Warm regions = positive class evidence.",
             ha="center",fontsize=8)
    fig.tight_layout(rect=(0,.055,1,.91))
    fig.savefig(path,dpi=135,bbox_inches="tight")
    plt.close(fig)

def gallery(rows, output, title):
    if not rows:
        return
    ncols=4
    nrows=(len(rows)+ncols-1)//ncols
    fig,axes=plt.subplots(nrows,ncols,figsize=(3*ncols,3.2*nrows),squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax,row in zip(axes.ravel(),rows):
        ax.imshow(plt.imread(output/row["overlay_file"]))
        ax.set_title(f"{row['sinif']} -> {row['prediction']}\n{row['confidence']:.1%}",
                     fontsize=9,color="#207044" if row["correct"] else "#b02525")
    fig.suptitle(title,fontsize=15)
    fig.tight_layout(rect=(0,0,1,.95))
    fig.savefig(output/(title.replace(" ","_")+".png"),dpi=130,bbox_inches="tight")
    plt.close(fig)

def cam_test(net,name,out,a,records,classes,device):
    out.mkdir(parents=True); (out/"images").mkdir(); (out/"overlays").mkdir()
    result=[]
    for i,r in enumerate(records,1):
        im=read_image(a.root,r["dosya"])
        cam,pred,prob,tp,target,scale=gradcam(net,im,device)
        boxes=r["boxes"] if r["status"]=="marked" else []
        masked=mask(im,boxes) if boxes else None
        masked_cam=mp=mp_prob=mp_target=None; masked_scale=0.
        if masked is not None:
            masked_cam,mp,mp_prob,mp_target,_,masked_scale=gradcam(net,masked,device,target)
        mass,area=logo_mass(cam,boxes)
        file=f"{i:03d}_{Path(r['dosya']).stem}.png"
        render(out/"images"/file,im,cam,masked,masked_cam,r["sinif"],classes[pred],prob,
               classes[mp] if mp is not None else None,mp_prob,classes[target],scale<=0,masked_scale<=0,name)
        plt.imsave(out/"overlays"/file,overlay(im,cam))
        result.append(dict(dosya=r["dosya"],sinif=r["sinif"],prediction=classes[pred],correct=classes[pred]==r["sinif"],
                       confidence=prob,cam_target=classes[target],cam_has_positive=scale>0,logo_cam_mass=mass,logo_area_fraction=area,
                       logo_masked_prediction=classes[mp] if mp is not None else None,logo_masked_confidence=mp_prob,
                       masked_same_target_confidence=mp_target,overlay_file=f"overlays/{file}",panel_file=f"images/{file}"))
        print(f"{name} GradCAM {i}/{len(records)}",flush=True)
    t=pd.DataFrame(result); t.to_csv(out/"gradcam_results.csv",index=False)
    gallery([next(r for r in result if r["sinif"]==c) for c in classes if any(r["sinif"]==c for r in result)],out,"GradCAM brand examples")
    with_logo=t.logo_cam_mass.dropna()
    summary=dict(model=name,n=len(t),accuracy=float(t.correct.mean()),mean_logo_cam_mass=float(with_logo.mean()) if len(with_logo) else None,
                 logo_mass_count=len(with_logo),target_layer="features[-2]" if name=="CNN" else "layer4[-1]",
                 target="original predicted class logit, same target after masking",independent_heatmap_normalization=True)
    save_json(out/"metrics.json",summary)
    return summary

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=HERE)
    p.add_argument("--csv",type=Path,default=default_split_path(HERE))
    add_model_arguments(p)
    p.add_argument("--device",choices=["auto","cpu","cuda"],default="auto")
    p.add_argument("--batch-size",type=int,default=32)
    p.add_argument("--output",type=Path,default=HERE/"sonuclar"/"sonuclar_gradcam"/"tum_modeller")
    p.add_argument("--annotations",type=Path,default=HERE/"sonuclar"/"sonuclar_logo"/"annotations.json")
    a=p.parse_args()
    df,classes,selected,device,split_hash=prepare(a,p,"gradcam")
    records=get_records(a,df,classes)
    begin(a,"gradcam",selected,classes,device,split_hash,annotations=True)
    results=[]
    for name in selected:
        net,hybrid,ck,ck_hash=load_trained(a,name,classes,split_hash,device)
        dest=a.output/name
        results.append(cam_test(net,name,dest,a,records,classes,device))
        source_info(dest,a,name,split_hash,ck_hash,hybrid)
        del net,hybrid,ck
    pd.DataFrame(results).to_csv(a.output/"comparison.csv",index=False)
    # Fixed representative per brand: same photo and model-specific predicted target.
    tables={name:pd.read_csv(a.output/name/"gradcam_results.csv").set_index("dosya") for name in selected}
    target_dir=a.output/"comparison_examples"; target_dir.mkdir()
    for c in classes:
        rec=next((r for r in records if r["sinif"]==c),None)
        if rec is None: continue
        fig,axes=plt.subplots(1,len(selected)+1,figsize=(3.5*(len(selected)+1),4.2),squeeze=False)
        axes=axes.ravel()
        axes[0].imshow(read_image(a.root,rec["dosya"]).resize((SIZE,SIZE))); axes[0].set_title(f"Original: {c}")
        for j,name in enumerate(selected,1):
            r=tables[name].loc[rec["dosya"]]
            axes[j].imshow(plt.imread(a.output/name/r["overlay_file"]))
            axes[j].set_title(f"{name}\nTarget: {r['cam_target']} ({r['confidence']:.1%})",fontsize=9)
        for ax in axes: ax.axis("off")
        fig.text(.5,.02,"Heatmaps normalized separately; targets can differ by model.",ha="center",fontsize=8)
        fig.tight_layout(rect=(0,.05,1,1));fig.savefig(target_dir/f"{c}.png",dpi=135);plt.close(fig)
    print("Sonuclar:",a.output)


if __name__=="__main__":
    main()
