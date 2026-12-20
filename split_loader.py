"""Read the shared A/B CSV without changing its columns or assignments."""
from pathlib import Path, PurePosixPath
import pandas as pd

SPLIT_MAP = {"train":"train", "val":"validation", "test":"test",
             "unknown_val":"validation", "unknown_test":"test"}
UNKNOWN_BRANDS = {"chevrolet", "jeep", "mini", "mitsubishi", "subaru", "suzuki"}


def default_split_path(root):
    for path in (root/"data"/"split.csv", root/"split.csv", root/"split_deneme.csv"):
        if path.is_file():
            return path
    return root/"data"/"split.csv"


def actual_unknown_brand(path):
    # The source CSV retains unknown as class, while B filenames retain real make.
    name = PurePosixPath(str(path).replace("\\","/")).name.lower()
    prefix = name.split("_",1)[0]
    return prefix if prefix in UNKNOWN_BRANDS else "unknown"


def load_split_csv(path):
    df = pd.read_csv(path)
    b_columns = {"dosya","sinif","grup","split"}
    a_columns = {"yol","marka","bolum","grup"}
    if b_columns.issubset(df.columns):
        df = df.copy()
        if "marka" not in df.columns:
            df["marka"] = df["sinif"]
        if a_columns.issubset(df.columns):
            mapped = df["bolum"].map(SPLIT_MAP)
            if not df["dosya"].eq(df["yol"]).all() or not df["split"].eq(mapped).all():
                raise ValueError("CSV iki formatta farkli dosya veya split degerleri iceriyor.")
    elif a_columns.issubset(df.columns):
        df = df.copy()
        if df[list(a_columns)].isna().any().any():
            raise ValueError("Ortak CSV'de bos alan var.")
        df["dosya"] = df["yol"]
        df["sinif"] = df["marka"]
        df["split"] = df["bolum"].map(SPLIT_MAP)
        if df["split"].isna().any():
            raise ValueError("Bilinmeyen bolum degeri.")
        if not df["marka"].eq("unknown").eq(df["bolum"].isin(["unknown_val","unknown_test"])).all():
            raise ValueError("Unknown etiketi ve bolum degeri uyusmuyor.")
    else:
        raise ValueError("CSV dosya,sinif,grup,split veya yol,marka,bolum,grup sutunlarini icermeli.")
    fields = ["dosya","marka","sinif","grup","split"]
    if df[fields].isna().any().any() or df.empty:
        raise ValueError("CSV bos veya eksik bilgi var.")
    if df.dosya.duplicated().any() or df.groupby("grup").split.nunique().max()!=1:
        raise ValueError("Ayni fotograf veya grup birden fazla bolumde.")
    if not set(df.split).issubset({"train","validation","test"}):
        raise ValueError("Gecersiz split.")
    if ((df.sinif=="unknown")&(df.split=="train")).any():
        raise ValueError("Unknown train icinde.")
    # Only for reports: actual unknown brand is reconstructed from B filename.
    # Classification label remains unknown.
    unknown = df.sinif.eq("unknown") & df.marka.eq("unknown")
    df.loc[unknown,"marka"] = df.loc[unknown,"dosya"].map(actual_unknown_brand)
    return df
