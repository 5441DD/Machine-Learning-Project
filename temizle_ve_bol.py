import os
import pandas as pd
import shutil
from PIL import Image
import imagehash
import numpy as np
from sklearn.model_selection import train_test_split



kayitlar = []
for klasor in sorted(os.listdir("data/ayiklanan")):
    marka = "unknown" if klasor.startswith("unknown") else klasor
    for dosya in sorted(os.listdir(f"data/ayiklanan/{klasor}")):
        if dosya.lower().endswith((".jpg", ".jpeg", ".png")):
            kayitlar.append({"yol": f"data/ayiklanan/{klasor}/{dosya}", "marka": marka})
#fotoğraflar bulundu tabloya ekle
df = pd.DataFrame(kayitlar)
print(len(df), "adet fotoğraf bulundu")



#Part2 Kopyaları ayır ve benzerleri grupla

#Global değişkenler
KOPYA_BOUND = 3     #parmak izleri bu kadar az farklıysa kopya
GRUP_BOUND = 10     #bu kadar az farklıysa aynı arabanın seri çekimi
os.makedirs("data/elenen", exist_ok=True)


onceki = []          # daha önce bakılan fotoğraflar: (marka, parmak izi, grup no)
grup_listesi = []    # her fotoğrafın grup numarası
ayrilacak = []       # kopya ya da bozuk dosyaların satır numaraları
yeni_grup_no = 0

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

df.to_csv("data/split.csv", index=False)
print(pd.crosstab(df["marka"], df["bolum"], margins=True, margins_name="TOPLAM"))