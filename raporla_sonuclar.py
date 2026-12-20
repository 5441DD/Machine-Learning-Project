"""Create organized tables/plots from existing trained-model outputs; no retraining."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from result_metrics import FIELDS
from sklearn.metrics import classification_report, confusion_matrix

from split_loader import load_split_csv, default_split_path

HERE = Path(__file__).resolve().parent
CLASSIC = ("RandomForest", "XGBoost", "MLP")
MODELS = {"cnn":"CNN","baseline": "ResNet18", "optimized": "ResNet18_Optimized", "hybrid": "ResNet18_XGBoost"}


def save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def copy_if(src, dst):
    if src.is_file():
        shutil.copy2(src, dst)


def bars(data, title, path, ylabel="Skor", chance=None):
    ax = data.plot.bar(figsize=(max(7, len(data)*1.5), 4.8), rot=15)
    ax.set(title=title, ylabel=ylabel, xlabel="", ylim=(0,1.05))
    if chance is not None:
        ax.axhline(chance, color="gray", linestyle="--", label=f"Rastgele (%{chance*100:.1f})")
    ax.legend()
    save(ax.figure, path)


def read_split(path):
    df = load_split_csv(path)
    req = {"dosya", "sinif", "split", "grup"}
    if not req.issubset(df.columns) or df[list(req)].isna().any().any():
        raise ValueError("Orijinal grup bazli CSV gerekli: dosya, sinif, split, grup")
    if df.dosya.duplicated().any() or df.groupby("grup").split.nunique().max() != 1:
        raise ValueError("Tekrar eden dosya veya splitler arasi grup var.")
    if not set(df.split).issubset({"train","validation","test"}):
        raise ValueError("Gecersiz split.")
    return df


def verify_report(report, expected):
    support = report.reindex(expected.index)["support"]
    if support.isna().any() or not np.array_equal(support.to_numpy(), expected.to_numpy()):
        raise ValueError("Test sinif adetleri CSV ile uyusmuyor. Eski model sonucunu yeni CSV ile karistirmayin.")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", type=Path, default=default_split_path(HERE))
    p.add_argument("--output", type=Path, default=HERE/"sonuclar"/"sonuclar_ortak")
    dirs={"cnn":"sonuclar_cnn","baseline":"sonuclar_resnet18","optimized":"sonuclar_resnet18_optimized","hybrid":"sonuclar_resnet18_xgboost"}
    for k in MODELS:
        p.add_argument("--"+k, type=Path, default=HERE/"sonuclar"/dirs[k])
    p.add_argument("--a-model",type=Path,default=HERE/"sonuclar"/"model"/"klasik_modeller.joblib")
    p.add_argument("--a-tables",type=Path,default=HERE/"sonuclar"/"tablolar")
    p.add_argument("--allow-unverified-a",action="store_true",default=True)
    p.add_argument("--unknown", type=Path, default=HERE/"sonuclar"/"sonuclar_unknown_karsilastirma"/"tum_modeller_7")
    p.add_argument("--logo", type=Path, default=HERE/"sonuclar"/"sonuclar_logo"/"tum_modeller_7")
    p.add_argument("--gradcam", type=Path, default=HERE/"sonuclar"/"sonuclar_gradcam"/"tum_modeller")
    p.add_argument("--hard-results", type=Path, default=HERE/"sonuclar"/"sonuclar_zor_kosullar"/"tum_modeller_7")
    p.add_argument("--training-only", action="store_true", help="Sadece egitim sonuclarini raporla.")
    a = p.parse_args()
    if a.output.exists():
        p.error("--output zaten var. Yeni klasor sec.")
    df = read_split(a.csv)
    known = df[df.sinif!="unknown"]
    classes = sorted(known.sinif.unique())
    expected = known[known.split=="test"].sinif.value_counts().sort_index()
    split_hash=hashlib.sha256(a.csv.read_bytes()).hexdigest()
    stages={"unknown":a.unknown,"logo":a.logo,"gradcam":a.gradcam,"hard":a.hard_results} if not a.training_only else {}
    import joblib
    if not a.a_model.is_file(): p.error(f"A model dosyasi yok: {a.a_model}")
    bundle=joblib.load(a.a_model)
    a_verified=bundle.get("split_sha256")==split_hash
    if bundle.get("split_sha256") is not None and not a_verified:
        p.error("A egitim CSV hash'i farkli.")
    if not a_verified and not a.allow_unverified_a:
        p.error("A kaydinda CSV hash'i yok. Ayni split kullanildiysa --allow-unverified-a ekleyin.")
    a_hash=hashlib.sha256(a.a_model.read_bytes()).hexdigest()
    del bundle
    a_test=pd.read_csv(a.a_tables/"sonuclar_test.csv")
    a_before=pd.read_csv(a.a_tables/"sonuclar_oncesi.csv")
    for table,cols in ((a_test,FIELDS),(a_before,FIELDS[:-1])):
        if tuple(table.columns)!=cols or len(table)!=3 or set(table.model)!=set(CLASSIC) or table.isna().any().any():
            p.error("A sonuc CSV formati uyusmuyor.")
    # Fail before creating report if inputs are incomplete or have different CSV.
    for key,name in MODELS.items():
        folder=getattr(a,key)
        for f in ("metrics.json","sonuclar_test.csv","classification_report.csv"):
            if not (folder/f).is_file(): p.error(f"Eksik sonuc: {folder/f}")
        if read_json(folder/"metrics.json").get("split_sha256")!=split_hash: p.error(f"{name}: CSV uyusmuyor.")
    for stage,folder in stages.items():
        info=folder/"run_info.json"
        if not info.is_file(): p.error(f"Once {stage} testini tamamlayin: {info}")
        meta=read_json(info)
        expected_names=(set(MODELS.values())-{"ResNet18_XGBoost"}) if stage=="gradcam" else set(MODELS.values())|set(CLASSIC)
        if meta.get("split_sha256")!=split_hash or set(meta.get("models",[]))!=expected_names:
            p.error(f"{stage}: CSV veya modeller uyusmuyor.")
        cf="unknown_comparison.csv" if stage=="unknown" else "comparison.csv"
        if not (folder/cf).is_file(): p.error(f"Test tamamlanmamis: {folder/cf}")
        for key,name in MODELS.items():
            if name not in expected_names: continue
            source=read_json(folder/name/"source.json")
            checkpoint=(a.optimized if key=="hybrid" else getattr(a,key))/("best_cnn.pt" if key=="cnn" else "best_resnet18.pt")
            def hash_file(path):
                with path.open("rb") as f: return hashlib.file_digest(f,"sha256").hexdigest()
            if source.get("split_sha256")!=split_hash or source.get("checkpoint_sha256")!=hash_file(checkpoint):
                p.error(f"{stage}/{name}: model veya CSV uyusmuyor.")
            if key=="hybrid" and source.get("xgboost_sha256")!=hash_file(a.hybrid/"best_xgboost.json"):
                p.error(f"{stage}/{name}: XGBoost modeli uyusmuyor.")
        if stage!="gradcam":
            for name in CLASSIC:
                source=read_json(folder/name/"source.json")
                if source.get("split_sha256")!=split_hash or source.get("checkpoint_sha256")!=a_hash or source.get("training_split_verified")!=a_verified:
                    p.error(f"{stage}/{name}: A modeli veya CSV uyusmuyor.")
    if stages:
        for name in CLASSIC:
            normal=pd.read_csv(a.hard_results/name/"metrics.csv").query("kosul == 'normal'")
            original=a_test[a_test.model==name].iloc[0]
            if len(normal)!=1 or any(not np.isclose(float(normal.iloc[0][c]),float(original[c]),atol=.000501,rtol=0) for c in ("accuracy","macro_f1")):
                p.error(f"{name}: A test CSV ve yeniden tahmin sonuclari uyusmuyor.")
    if stages and read_json(a.logo/"run_info.json").get("annotations_sha256")!=read_json(a.gradcam/"run_info.json").get("annotations_sha256"):
        p.error("Logo ve Grad-CAM isaretlemeleri farkli.")
    t = a.output/"tablolar"; g = a.output/"grafikler"
    t.mkdir(parents=True); g.mkdir()
    count = pd.crosstab(known.sinif, known.split).reindex(columns=["train","validation","test"],fill_value=0)
    count["toplam"] = count.sum(axis=1)
    count.to_csv(t/"sinif_dengesi.csv")
    ax=count.toplam.sort_values().plot.barh(figsize=(8,max(4,len(classes)*.35)))
    ax.axvspan(100,150,color="green",alpha=.15,label="Hedef aralik (100-150)")
    ax.set(title="Marka basina fotograf sayisi (bilinen)",xlabel="Fotograf sayisi",ylabel="")
    ax.legend(); save(ax.figure,g/"sinif_dengesi.png")
    if "marka" in df.columns and (df.sinif=="unknown").any():
        pd.crosstab(df.loc[df.sinif=="unknown","marka"],df.loc[df.sinif=="unknown","split"]).to_csv(t/"unknown_sinif_dengesi.csv")
    (t/"a_model_provenance.json").write_text(json.dumps(dict(training_split_verified=a_verified, evaluation_split_sha256=split_hash, model_sha256=a_hash),indent=2),encoding="utf-8")
    if not a_verified:
        print("UYARI: A modellerinin egitim split hash'i mevcut degil; kesin olarak dogrulanamadi.")
    scores = {}
    test_rows = []
    before_rows = []
    split_hash = hashlib.sha256(a.csv.read_bytes()).hexdigest()
    for key, name in MODELS.items():
        folder = getattr(a,key)
        if folder is None:
            continue
        m = read_json(folder/"metrics.json")
        if m.get("split_sha256") != split_hash:
            raise ValueError(f"{name}: sonuc dosyasi bu CSV ile uretilmemis veya eski formatta; yeniden egitim gerekli.")
        summary = pd.read_csv(folder/"sonuclar_test.csv")
        if tuple(summary.columns) != FIELDS or len(summary)!=1:
            raise ValueError(f"{name}: sonuclar_test.csv ortak formata uymuyor.")
        if summary.isna().any().any():
            raise ValueError(f"{name}: eksik metrik.")
        expected_metrics = {"accuracy":"test_accuracy","top3":"test_top3","macro_f1":"test_macro_f1",
                           "egitim_sn":"training_seconds","tahmin_ms":"test_prediction_ms","train_accuracy":"train_accuracy"}
        for col, metric in expected_metrics.items():
            if not np.isclose(float(summary.iloc[0][col]),float(m[metric]),atol=.000501,rtol=0):
                raise ValueError(f"{name}: {col} CSV ve JSON uyusmuyor.")
        test_rows.append(summary)
        summary.to_csv(t/f"sonuclar_test_{name}.csv",index=False)
        before_path = folder/"sonuclar_oncesi.csv"
        if before_path.exists():
            before = pd.read_csv(before_path)
            if tuple(before.columns)!=FIELDS[:-1] or len(before)!=1 or before.isna().any().any():
                raise ValueError(f"{name}: sonuclar_oncesi.csv formati hatali.")
            before_rows.append(before)
            before.to_csv(t/f"sonuclar_oncesi_{name}.csv",index=False)
        report = pd.read_csv(folder/"classification_report.csv",index_col=0)
        verify_report(report, expected)
        report.to_csv(t/f"marka_bazinda_test_{name}.csv")
        copy_if(folder/"confusion_matrix.csv", t/f"confusion_matrix_{name}.csv")
        copy_if(folder/"confusion_matrix.png", g/f"confusion_matrix_{name}.png")
        copy_if(folder/"history.csv", t/f"history_{name}.csv")
        copy_if(folder/"learning_curves.png", g/f"learning_curves_{name}.png")
        copy_if(folder/"comparison.csv", t/f"optimizasyon_{name}.csv")
        if key == "optimized":
            selected = m["selected_config"]["name"]
            copy_if(folder/selected/"history.csv",t/f"history_{name}.csv")
            copy_if(folder/selected/"learning_curves.png",g/f"learning_curves_{name}.png")
        scores[name] = {"Accuracy":m["test_accuracy"],"Macro-F1":m["test_macro_f1"]}
        if "test_top3" in m:
            scores[name]["Top-3"] = m["test_top3"]
        per = report.loc[classes,["precision","recall","f1-score"]]
        ax=per.plot.barh(figsize=(9,max(5,len(classes)*.44)),xlim=(0,1))
        ax.set(title=f"{name} - Marka bazinda test",xlabel="Skor",ylabel="")
        save(ax.figure,g/f"marka_bazinda_test_{name}.png")
    for name in CLASSIC:
        result=a_test[a_test.model==name]
        before=a_before[a_before.model==name]
        test_rows.append(result); before_rows.append(before)
        result.to_csv(t/f"sonuclar_test_{name}.csv",index=False)
        before.to_csv(t/f"sonuclar_oncesi_{name}.csv",index=False)
        r=result.iloc[0]
        scores[name]={"Accuracy":r.accuracy,"Macro-F1":r.macro_f1,"Top-3":r.top3}
        if stages:
            pred=pd.read_csv(a.hard_results/name/"predictions.csv").query("kosul == 'normal'")
            report=pd.DataFrame(classification_report(pred.sinif,pred.prediction,labels=classes,output_dict=True,zero_division=0)).T
            verify_report(report,expected)
            report.to_csv(t/f"marka_bazinda_test_{name}.csv")
            per=report.loc[classes,["precision","recall","f1-score"]]
            ax=per.plot.barh(figsize=(9,max(5,len(classes)*.44)),xlim=(0,1))
            ax.set(title=f"{name} - Marka bazinda test",xlabel="Skor",ylabel="")
            save(ax.figure,g/f"marka_bazinda_test_{name}.png")
            cm=confusion_matrix(pred.sinif,pred.prediction,labels=classes)
            pd.DataFrame(cm,index=classes,columns=classes).to_csv(t/f"confusion_matrix_{name}.csv")
            fig,ax=plt.subplots(figsize=(10,8))
            im=ax.imshow(cm,cmap="Blues")
            ax.set_xticks(range(len(classes)),classes,rotation=45,ha="right")
            ax.set_yticks(range(len(classes)),classes)
            ax.set(title=name,xlabel="Predicted",ylabel="Actual")
            fig.colorbar(im,ax=ax);save(fig,g/f"confusion_matrix_{name}.png")
    if before_rows:
        pd.concat(before_rows,ignore_index=True).to_csv(t/"sonuclar_oncesi.csv",index=False,columns=FIELDS[:-1])
    if test_rows:
        pd.concat(test_rows,ignore_index=True).to_csv(t/"sonuclar_test.csv",index=False,columns=FIELDS)
    if scores:
        comparison=pd.DataFrame.from_dict(scores,orient="index")
        # Compare metrics which actually exist for every supplied model.
        bars(comparison.dropna(axis=1),"Modellerin test seti performansi",g/"test_sonuclari.png",chance=1/len(classes))
    if a.baseline and a.optimized:
        h = pd.read_csv(a.baseline/"history.csv")
        winner = read_json(a.optimized/"metrics.json")["selected_config"]
        original = h.loc[h.val_f1_macro.idxmax()]
        before_after = pd.DataFrame({"Macro-F1 (validation)":[original.val_f1_macro,winner["val_f1_macro"]]},
                                    index=["ResNet18","Optimize ResNet18"])
        before_after.to_csv(t/"optimizasyon_oncesi_sonrasi.csv",index_label="model")
        bars(before_after,"Optimizasyon oncesi / sonrasi",g/"optimizasyon_oncesi_sonrasi.png")
    if test_rows:
        combined=pd.concat(test_rows,ignore_index=True)
        for col,label in [("egitim_sn","Egitim suresi (s)"),("tahmin_ms","Tahmin suresi (ms)")]:
            ax=combined.set_index("model")[col].plot.bar(rot=20,figsize=(9,4),title=label)
            ax.set_ylabel(label);save(ax.figure,g/f"{col}.png")
    for stage,folder in stages.items():
        td=t/stage; gd=g/stage
        for f in folder.rglob("*"):
            if not f.is_file(): continue
            rel=f.relative_to(folder)
            dest=(td if f.suffix.lower() in (".csv",".json") else gd if f.suffix.lower()==".png" else None)
            if dest is not None:
                target=dest/rel;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(f,target)
    print("Raporlar:",a.output)
    print("Not: sinif destek sayisi kontrol edildi; eski egitimleri yeni CSV ile karistirmayin.")

if __name__ == "__main__":
    main()
