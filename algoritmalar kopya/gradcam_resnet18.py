"""Grad-CAM for the trained ResNet18, using the existing logo-test sample."""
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

HERE = Path(__file__).resolve().parent
SIZE = 224
TRANSFORM = transforms.Compose([
    transforms.Resize((SIZE, SIZE)), transforms.ToTensor(),
    transforms.Normalize([.485, .456, .406], [.229, .224, .225]),
])


def load_model(path, classes, device):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if list(ck["classes"]) != classes:
        raise ValueError("Checkpoint sinif sirasi CSV ile uyusmuyor.")
    model = resnet18(weights=None)
    if ck.get("architecture") == "resnet18_dropout_linear":
        model.fc = nn.Sequential(nn.Dropout(float(ck["config"]["dropout"])),
                                 nn.Linear(model.fc.in_features, len(classes)))
    elif "fc.weight" in ck["model"]:
        model.fc = nn.Linear(model.fc.in_features, len(classes))
    else:
        raise ValueError("Bilinmeyen checkpoint yapisi.")
    model.load_state_dict(ck["model"], strict=True)
    model.requires_grad_(False)
    return model.to(device).eval(), int(ck["epoch"])


def load_image(root, path):
    with Image.open(root/path) as im:
        return ImageOps.exif_transpose(im).convert("RGB")


def mask_logo(image, boxes):
    result = image.copy()
    draw = ImageDraw.Draw(result)
    w, h = image.size
    for a,b,c,d in boxes:
        draw.rectangle((max(0,min(w-1,int(a*w))), max(0,min(h-1,int(b*h))),
                        max(0,min(w-1,int(c*w))), max(0,min(h-1,int(d*h)))),
                       fill=(127,127,127))
    return result


def gradcam(model, image, device, target=None):
    """CAM on layer4 output (7x7), using the class logit, not softmax."""
    captured = {}
    def capture(_module, _inputs, output):
        captured["activation"] = output
    handle = model.layer4[-1].register_forward_hook(capture)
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
           masked_pred, masked_prob, target, zero, masked_zero):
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
    fig.suptitle("ResNet18 | Grad-CAM on final residual block",fontsize=13)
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


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=HERE)
    p.add_argument("--csv",type=Path,default=HERE/"split_deneme.csv")
    p.add_argument("--checkpoint",type=Path,default=HERE/"sonuclar_resnet18_C30"/"best_resnet18.pt")
    p.add_argument("--annotations",type=Path,default=HERE/"sonuclar_logo"/"annotations.json")
    p.add_argument("--output",type=Path,default=HERE/"sonuclar_gradcam")
    p.add_argument("--device",choices=["auto","cpu","cuda"],default="auto")
    a=p.parse_args()
    for path in (a.csv,a.checkpoint,a.annotations):
        if not path.is_file():
            raise SystemExit(f"Dosya bulunamadi: {path}")
    if a.output.exists():
        raise SystemExit("Sonuc klasoru zaten var. --output ile yeni klasor secin.")
    df=pd.read_csv(a.csv)
    if df[["dosya","sinif","split","grup"]].isna().any().any() or df.dosya.duplicated().any() or df.groupby("grup").split.nunique().max()!=1:
        raise SystemExit("CSV dosya/grup ayrimi gecersiz.")
    classes=sorted(df.loc[df.sinif!="unknown","sinif"].unique().tolist())
    valid=dict(zip(df.loc[df.split=="test","dosya"],df.loc[df.split=="test","sinif"]))
    records=json.loads(a.annotations.read_text(encoding="utf-8"))
    if not records or len({r["dosya"] for r in records})!=len(records):
        raise SystemExit("Isaretleme listesi bos veya tekrarli.")
    for r in records:
        if r["status"] not in ("marked","no_logo"):
            raise SystemExit("Logo isaretleme tamamlanmamis.")
        if r["sinif"] not in classes or valid.get(r["dosya"])!=r["sinif"]:
            raise SystemExit("Isaretleme mevcut test ayrimi ile uyusmuyor.")
        if r["status"]=="marked" and not r["boxes"]:
            raise SystemExit("Isaretlenmis logo kutusu yok.")
        if not (a.root/r["dosya"]).is_file():
            raise SystemExit(f"Fotograf bulunamadi: {r['dosya']}")
    device=torch.device("cuda" if a.device=="auto" and torch.cuda.is_available()
                        else "cpu" if a.device=="auto" else a.device)
    if device.type=="cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA etkin degil.")
    model,epoch=load_model(a.checkpoint,classes,device)
    a.output.mkdir(parents=True)
    (a.output/"images").mkdir()
    (a.output/"overlays").mkdir()
    print(f"GRAD-CAM | epoch {epoch} | {device} | {len(records)} test fotografi",flush=True)
    results=[]
    for i,r in enumerate(records,1):
        image=load_image(a.root,r["dosya"])
        cam,pred,prob,target_prob,target,scale=gradcam(model,image,device)
        target_name=classes[target]
        masked=masked_cam=None
        masked_pred_name=masked_prob=masked_target_prob=None
        masked_zero=False
        boxes=r["boxes"] if r["status"]=="marked" else []
        if boxes:
            masked=mask_logo(image,boxes)
            # Keep original predicted class as the explanation target for both images.
            masked_cam,mp,masked_prob,masked_target_prob,_,masked_scale=gradcam(model,masked,device,target)
            masked_pred_name=classes[mp]
            masked_zero=masked_scale<=0
        mass,area=logo_mass(cam,boxes)
        name=f"{i:03d}_{Path(r['dosya']).stem}.png"
        panel_file=f"images/{name}"
        overlay_file=f"overlays/{name}"
        render(a.output/panel_file,image,cam,masked,masked_cam,r["sinif"],
               classes[pred],prob,masked_pred_name,masked_prob,target_name,scale<=0,masked_zero)
        plt.imsave(a.output/overlay_file,overlay(image,cam))
        results.append(dict(dosya=r["dosya"],sinif=r["sinif"],prediction=classes[pred],
                            correct=classes[pred]==r["sinif"],confidence=prob,
                            cam_target=target_name,cam_has_positive=scale>0,
                            logo_masked_prediction=masked_pred_name,
                            logo_masked_confidence=masked_prob,
                            masked_same_target_confidence=masked_target_prob,
                            masked_cam_has_positive=not masked_zero if boxes else None,
                            logo_cam_mass=mass,logo_area_fraction=area,
                            panel_file=panel_file,overlay_file=overlay_file))
        print(f"{i}/{len(records)} {r['sinif']}: {classes[pred]} ({prob:.1%})"
              + (f" -> mask: {masked_pred_name}" if boxes else ""),flush=True)
    data=pd.DataFrame(results)
    data.to_csv(a.output/"gradcam_results.csv",index=False,encoding="utf-8-sig")
    # One fixed representative per class, plus first 12 incorrect cases.
    representative=[next(r for r in results if r["sinif"]==c)
                    for c in classes if any(r["sinif"]==c for r in results)]
    gallery(representative,a.output,"GradCAM brand examples")
    gallery([r for r in results if not r["correct"]][:12],a.output,"GradCAM wrong predictions")
    with_logo=data[data.logo_cam_mass.notna()]
    summary=dict(model="ResNet18",epoch=epoch,n=len(data),correct=int(data.correct.sum()),
                 incorrect=int((~data.correct).sum()),logo_masked_count=int(data.logo_masked_prediction.notna().sum()),
                 device=str(device),target_layer="layer4[-1]",native_cam_resolution="7x7",
                 target="original predicted class logit (same class for masked image)",
                 independent_heatmap_normalization=True,
                 no_positive_cam=int((~data.cam_has_positive).sum()),
                 mean_logo_cam_mass=float(with_logo.logo_cam_mass.mean()) if len(with_logo) else None,
                 mean_logo_area_fraction=float(with_logo.logo_area_fraction.mean()) if len(with_logo) else None,
                 logo_mass_sample_count=len(with_logo),provisional=True)
    (a.output/"metrics.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print(json.dumps(summary,indent=2))
    print("Sonuclar:",a.output)
    print("Isı haritasi nedensellik kaniti degildir; 7x7 harita 224x224'e buyutulur.")


if __name__=="__main__":
    main()
