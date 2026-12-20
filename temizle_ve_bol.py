import os
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split



kayitlar = []
for klasor in sorted(os.listdir("data/fotograflar/a")):
    marka = "unknown" if klasor.startswith("unknown") else klasor
    for dosya in sorted(os.listdir(f"data/fotograflar/a/{klasor}")):
        if dosya.lower().endswith((".jpg", ".jpeg", ".png")):
            kayitlar.append({"yol": f"data/fotograflar/a/{klasor}/{dosya}", "marka": marka})
#fotoğraflar bulundu tabloya ekle
df = pd.DataFrame(kayitlar)
print(len(df), "adet fotoğraf bulundu")



#Part2 Kopyaları ayır ve benzerleri grupla

saglam = []
for yol in df["yol"]:
    try:
        with Image.open(yol) as im:
            im.verify()               #dosya gerçekten resim mi
        saglam.append(True)
    except Exception:
        print("bozuk dosya:", yol)
        saglam.append(False)
df = df[saglam].reset_index(drop=True)
print(len(df), "sağlam fotoğraf")

#Part3 Train  val  test bölünmesi
bilinen = df[df["marka"] != "unknown"]
bilinmeyen = df[df["marka"] == "unknown"]

train, gecici = train_test_split(bilinen, test_size=0.30, stratify=bilinen["marka"], random_state=42)
val, test = train_test_split(gecici, test_size=0.50, stratify=gecici["marka"], random_state=42)
unk_val, unk_test = train_test_split(bilinmeyen, test_size=0.50, random_state=42)

df["bolum"] = ""
df.loc[train.index, "bolum"] = "train"
df.loc[val.index, "bolum"] = "val"
df.loc[test.index, "bolum"] = "test"
df.loc[unk_val.index, "bolum"] = "unknown_val"
df.loc[unk_test.index, "bolum"] = "unknown_test"



####
#Part4 arkadaşın 10 markasını ekle (onun grup bazlı bölmesi korunuyor)
b = pd.read_csv("data/kayitlar/split_deneme_temiz.csv")

b_tablo = pd.DataFrame()
b_tablo["yol"] = b["dosya"].str.replace("data/raw/", "data/fotograflar/b/", regex=False)
b_tablo["marka"] = b["sinif"]                                   #unknownlarda sinif = "unknown"
b_tablo["bolum"] = b["split"].replace("validation", "val")      #onun adı validation, bizimki val
b_tablo["grup"] = b["grup"]#onun grup numaraları

#unknown fotoğrafların bölüm adlarını bizimkine çevir
bilinmeyen_mi = b_tablo["marka"] == "unknown"
b_tablo.loc[bilinmeyen_mi & (b_tablo["bolum"] == "val"), "bolum"] = "unknown_val"
b_tablo.loc[bilinmeyen_mi & (b_tablo["bolum"] == "test"), "bolum"] = "unknown_test"

#CSV'deki dosyalar klasörde gerçekten var mı?
var_mi = []
for yol in b_tablo["yol"]:
    var_mi.append(os.path.exists(yol))
print("Arkadaşın CSV'sinde olup klasörde bulunamayan:", var_mi.count(False))
b_tablo = b_tablo[var_mi]

#bizim unknown'ları çıkar (onunkilerle aynı fotoğraflar olabilir)
df = df[df["marka"] != "unknown"]
ilk_grup = b["grup"].max() + 1
df["grup"] = range(ilk_grup, ilk_grup + len(df))


df = pd.concat([df, b_tablo], ignore_index=True)
####
df.to_csv("data/split.csv", index=False)
print(pd.crosstab(df["marka"], df["bolum"], margins=True, margins_name="TOPLAM"))