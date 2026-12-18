import numpy as np
import pandas as pd
from PIL import Image,ImageEnhance, ImageFilter
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import time
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, top_k_accuracy_score
from xgboost import XGBClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.neural_network import MLPClassifier
import os
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, ConfusionMatrixDisplay


#veri yükle
df = pd.read_csv("data/split.csv")
df = df[df["bolum"].isin(["train", "val", "test"])].reset_index(drop=True)   # unknown'lar şimdilik yok
print(df["bolum"].value_counts())

#################################################
#fotoğrafları vektör verisine çevir preprocessing
BOYUT = 64

def goruntu_vektoru(yol):
    with Image.open(yol) as im:
        im = im.convert("RGB")                        #siyah beyaz saydam resimleri de 3 renge çevir
        im = im.resize((BOYUT, BOYUT))                #kırpmadan 64x64 e küçült
    return np.asarray(im, dtype=np.float32).ravel() / 255.0

X = np.stack([goruntu_vektoru(yol) for yol in df["yol"]])
y = df["marka"].values
print(X.shape)
######################################################

#pca 12288 sayıyı özetleyip 100 boyuta düşürür
bolum = df["bolum"].values
X_train, y_train = X[bolum == "train"], y[bolum == "train"]
X_val,   y_val   = X[bolum == "val"],   y[bolum == "val"]

scaler = StandardScaler().fit(X_train)
pca = PCA(n_components=100, random_state=42).fit(scaler.transform(X_train))

Z_train = pca.transform(scaler.transform(X_train))
Z_val   = pca.transform(scaler.transform(X_val))
print(Z_train.shape, Z_val.shape)
print(f"100 bileşen bilginin %{pca.explained_variance_ratio_.sum() * 100:.1f}ini tutuyor")

sonuclar = [] #her modelin sonucu eklenecek

#MODEL RANDOM FOREST
rf = RandomForestClassifier(n_estimators=300, class_weight="balanced", n_jobs=-1, random_state=42)
#300 ağaçla karar ver
baslangic = time.perf_counter()
rf.fit(Z_train, y_train)
egitim_sn = time.perf_counter() - baslangic

baslangic = time.perf_counter()
probability = rf.predict_proba(Z_val)
tahmin_ms = (time.perf_counter() - baslangic) / len(Z_val) * 1000   #görsel başına milisaniye

tahmin = rf.classes_[probability.argmax(axis=1)]
sonuclar.append({
    "model": "RandomForest",
    "accuracy": accuracy_score(y_val, tahmin),
    "top3": top_k_accuracy_score(y_val, probability, k=3, labels=rf.classes_),
    "macro_f1": f1_score(y_val, tahmin, average="macro"),
    "egitim_sn": egitim_sn,
    "tahmin_ms": tahmin_ms,
})
print(sonuclar[-1])
##############################

#MODEL XGBOOST

#XGBoost marka adları yerine sayıları istiyor
le = LabelEncoder()
y_train_sayi = le.fit_transform(y_train)
y_val_sayi = le.transform(y_val)

#XGBoostta class_weight yok
#Az fotoğraflı markalara her fotoğraf üzerinden ağırlık veriyoruz
agirlik = compute_sample_weight("balanced", y_train_sayi)

xgb = XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1, n_jobs=-1, random_state=42)

baslangic = time.perf_counter()
xgb.fit(Z_train, y_train_sayi, sample_weight=agirlik)
egitim_sn = time.perf_counter() - baslangic

baslangic = time.perf_counter()
probability = xgb.predict_proba(Z_val)
tahmin_ms = (time.perf_counter() - baslangic) / len(Z_val) * 1000

tahmin = probability.argmax(axis=1)
sonuclar.append({
    "model": "XGBoost",
    "accuracy": accuracy_score(y_val_sayi, tahmin),
    "top3": top_k_accuracy_score(y_val_sayi, probability, k=3, labels=range(len(le.classes_))),
    "macro_f1": f1_score(y_val_sayi, tahmin, average="macro"),
    "egitim_sn": egitim_sn,
    "tahmin_ms": tahmin_ms,
})
print(sonuclar[-1])
###################################################################################

#MODEL MLP

#256 nöron tek gizli katman 
#sonuç iyileşmeyi bırakınca eğitim kendiliğinden duruyor
mlp = MLPClassifier(hidden_layer_sizes=(256,), early_stopping=True, max_iter=300, random_state=42)

baslangic = time.perf_counter()
mlp.fit(Z_train, y_train)
egitim_sn = time.perf_counter() - baslangic

baslangic = time.perf_counter()
probability = mlp.predict_proba(Z_val)
tahmin_ms = (time.perf_counter() - baslangic) / len(Z_val) * 1000

tahmin = mlp.classes_[probability.argmax(axis=1)]
sonuclar.append({
    "model": "MLP",
    "accuracy": accuracy_score(y_val, tahmin),
    "top3": top_k_accuracy_score(y_val, probability, k=3, labels=mlp.classes_),
    "macro_f1": f1_score(y_val, tahmin, average="macro"),
    "egitim_sn": egitim_sn,
    "tahmin_ms": tahmin_ms,
})
print(sonuclar[-1])
##################################################################################

#sonuç
sonuc_tablosu = pd.DataFrame(sonuclar).round(3)
sonuc_tablosu.to_csv("sonuclar_oncesi.csv", index=False)
print(sonuc_tablosu)
##############


#RANDOM FOREST HIPERPARAMETRE OPTIMIZASYON
print("\nRandom Forest optimizasyonu")
en_iyi_f1 = 0
en_iyi_ayar = None

for agac_sayisi in [100, 300, 500]:
    for derinlik in [None, 20, 40]:
        for ozellik in ["sqrt", "log2"]:
            model = RandomForestClassifier(n_estimators=agac_sayisi, max_depth=derinlik,
                                           max_features=ozellik, class_weight="balanced",
                                           n_jobs=-1, random_state=42)
            model.fit(Z_train, y_train)
            f1 = f1_score(y_val, model.predict(Z_val), average="macro")
            print(agac_sayisi, derinlik, ozellik, round(f1, 3))

            if f1 > en_iyi_f1:
                en_iyi_f1 = f1
                en_iyi_ayar = (agac_sayisi, derinlik, ozellik)

print("En iyi ayar:", en_iyi_ayar, "macro-F1:", round(en_iyi_f1, 3))
#sonucları kaydet
rf_en_iyi_f1 = en_iyi_f1
rf_en_iyi_ayar = en_iyi_ayar

#XGBOOST HIPERPARAMETRE OPTIMIZASYON
print("\nXGBoost optimizasyonu")
en_iyi_f1 = 0
en_iyi_ayar = None

for agac_sayisi in [100, 300]:
    for derinlik in [3, 6]:
        for ogrenme_hizi in [0.05, 0.1, 0.3]:
            model = XGBClassifier(n_estimators=agac_sayisi, max_depth=derinlik,
                                  learning_rate=ogrenme_hizi, n_jobs=-1, random_state=42)
            model.fit(Z_train, y_train_sayi, sample_weight=agirlik)
            f1 = f1_score(y_val_sayi, model.predict(Z_val), average="macro")
            print(agac_sayisi, derinlik, ogrenme_hizi, round(f1, 3))

            if f1 > en_iyi_f1:
                en_iyi_f1 = f1
                en_iyi_ayar = (agac_sayisi, derinlik, ogrenme_hizi)

print("En iyi ayar:", en_iyi_ayar, "macro-F1:", round(en_iyi_f1, 3))
#sonucları kaydet
xgb_en_iyi_f1 = en_iyi_f1
xgb_en_iyi_ayar = en_iyi_ayar

#MLP HIPERPARAMETRE OPTIMIZASYON
print("\nMLP optimizasyonu")
en_iyi_f1 = 0
en_iyi_ayar = None

for katmanlar in [(128,), (256,), (512, 256)]: #hidden layer sayısı ve nöron sayısı
    for alpha in [0.0001, 0.001, 0.01]:
        for ogrenme_hizi in [0.001, 0.0001]:
            model = MLPClassifier(hidden_layer_sizes=katmanlar, alpha=alpha,
                                  learning_rate_init=ogrenme_hizi, early_stopping=True,
                                  max_iter=300, random_state=42)
            model.fit(Z_train, y_train)
            f1 = f1_score(y_val, model.predict(Z_val), average="macro")
            print(katmanlar, alpha, ogrenme_hizi, round(f1, 3))

            if f1 > en_iyi_f1:
                en_iyi_f1 = f1
                en_iyi_ayar = (katmanlar, alpha, ogrenme_hizi)

print("En iyi ayar:", en_iyi_ayar, "macro-F1:", round(en_iyi_f1, 3))
mlp_en_iyi_f1 = en_iyi_f1
mlp_en_iyi_ayar = en_iyi_ayar
#####################################################################

#optimizasyon öncesi sonrası grafiği
modeller = ["RandomForest", "XGBoost", "MLP"]
oncesi = [sonuclar[0]["macro_f1"], sonuclar[1]["macro_f1"], sonuclar[2]["macro_f1"]]
sonrasi = [rf_en_iyi_f1, xgb_en_iyi_f1, mlp_en_iyi_f1]

x = np.arange(len(modeller))
plt.bar(x - 0.2, oncesi, width=0.4, label="Optimizasyon öncesi")
plt.bar(x + 0.2, sonrasi, width=0.4, label="Optimizasyon sonrası")
plt.xticks(x, modeller)
plt.ylabel("Macro-F1 (validation)")
plt.title("Hiperparametre optimizasyonunun etkisi")
plt.legend()
plt.savefig("optimizasyon_oncesi_sonrasi.png", dpi=150, bbox_inches="tight")
print("Grafik kaydedildi: optimizasyon_oncesi_sonrasi.png")
#############################################################

#son test ölçümü
print("\nTEST SETİ: son ölçüm")
X_test, y_test = X[bolum == "test"], y[bolum == "test"]
Z_test = pca.transform(scaler.transform(X_test))
y_test_sayi = le.transform(y_test)

test_sonuclari = []

#Random Forest(en iyi ayar)
rf_son = RandomForestClassifier(n_estimators=300, max_depth=20, max_features="sqrt",
                                class_weight="balanced", n_jobs=-1, random_state=42)
baslangic = time.perf_counter(); rf_son.fit(Z_train, y_train); egitim_sn = time.perf_counter() - baslangic
baslangic = time.perf_counter(); olas = rf_son.predict_proba(Z_test)
tahmin_ms = (time.perf_counter() - baslangic) / len(Z_test) * 1000
tahmin = rf_son.classes_[olas.argmax(axis=1)]
test_sonuclari.append({"model": "RandomForest",
    "accuracy": accuracy_score(y_test, tahmin),
    "top3": top_k_accuracy_score(y_test, olas, k=3, labels=rf_son.classes_),
    "macro_f1": f1_score(y_test, tahmin, average="macro"),
    "egitim_sn": egitim_sn, "tahmin_ms": tahmin_ms})

#XGBoost(en iyi ayar)
xgb_son = XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1, n_jobs=-1, random_state=42)
baslangic = time.perf_counter(); xgb_son.fit(Z_train, y_train_sayi, sample_weight=agirlik); egitim_sn = time.perf_counter() - baslangic
baslangic = time.perf_counter(); olas = xgb_son.predict_proba(Z_test)
tahmin_ms = (time.perf_counter() - baslangic) / len(Z_test) * 1000
tahmin = olas.argmax(axis=1)
test_sonuclari.append({"model": "XGBoost",
    "accuracy": accuracy_score(y_test_sayi, tahmin),
    "top3": top_k_accuracy_score(y_test_sayi, olas, k=3, labels=range(len(le.classes_))),
    "macro_f1": f1_score(y_test_sayi, tahmin, average="macro"),
    "egitim_sn": egitim_sn, "tahmin_ms": tahmin_ms})
xgb_test_tahmin = le.inverse_transform(tahmin)       # marka bazında analiz için sakla

#MLP(en iyi ayar)
mlp_son = MLPClassifier(hidden_layer_sizes=(512, 256), alpha=0.0001, learning_rate_init=0.001,
                        early_stopping=True, max_iter=300, random_state=42)
baslangic = time.perf_counter(); mlp_son.fit(Z_train, y_train); egitim_sn = time.perf_counter() - baslangic
baslangic = time.perf_counter(); olas = mlp_son.predict_proba(Z_test)
tahmin_ms = (time.perf_counter() - baslangic) / len(Z_test) * 1000
tahmin = mlp_son.classes_[olas.argmax(axis=1)]
test_sonuclari.append({"model": "MLP",
    "accuracy": accuracy_score(y_test, tahmin),
    "top3": top_k_accuracy_score(y_test, olas, k=3, labels=mlp_son.classes_),
    "macro_f1": f1_score(y_test, tahmin, average="macro"),
    "egitim_sn": egitim_sn, "tahmin_ms": tahmin_ms})

test_tablosu = pd.DataFrame(test_sonuclari).round(3)
test_tablosu.to_csv("sonuclar_test.csv", index=False)
print(test_tablosu)

print("\nXGBoost: marka bazında sonuçlar (test)")
print(classification_report(y_test, xgb_test_tahmin, zero_division=0))

ConfusionMatrixDisplay.from_predictions(y_test, xgb_test_tahmin, xticks_rotation=90, colorbar=False)
plt.title("XGBoost - Confusion Matrix (test)")
plt.savefig("confusion_matrix_xgboost.png", dpi=150, bbox_inches="tight")
print("Kaydedildi: confusion_matrix_xgboost.png")


#Grafik 1 test sonuçları
plt.figure()
x = np.arange(len(test_tablosu))
plt.bar(x - 0.2, test_tablosu["accuracy"], width=0.4, label="Accuracy")
plt.bar(x + 0.2, test_tablosu["macro_f1"], width=0.4, label="Macro-F1")
plt.axhline(0.10, color="gray", linestyle="--", label="Rastgele tahmin (%10)")
plt.xticks(x, test_tablosu["model"])
plt.ylabel("Skor (test)")
plt.title("Modellerin test seti performansı")
plt.legend()
plt.savefig("test_sonuclari.png", dpi=150, bbox_inches="tight")

#Grafik 2 sınıf dengesi
plt.figure()
sayilar = df["marka"].value_counts().sort_values()
plt.barh(sayilar.index, sayilar.values)
plt.xlabel("Fotoğraf sayısı")
plt.title("Marka başına fotoğraf sayısı")
plt.savefig("sinif_dengesi.png", dpi=150, bbox_inches="tight")
print("Kaydedildi test_sonuclari.png, sinif_dengesi.png")


#####################################################################
#Zor Koşullar Testi
print("\nZOR KOŞULLAR TESTİ")

test_yollari = df["yol"][bolum == "test"].values
test_markalari = df["marka"][bolum == "test"].values

def karart(im):
    #parlaklığı %30 a indir
    return ImageEnhance.Brightness(im).enhance(0.3)

def bulaniklastir(im):
    #bulanıklığı arttır
    return im.filter(ImageFilter.GaussianBlur(radius=im.width / 100))

def uzaklastir(im):
    #uzaktan çekilmiş hale getir
    kucuk = im.resize((im.width // 8, im.height // 8))
    return kucuk.resize((im.width, im.height))

def bozulmus_vektor(yol, kosul):
    im = Image.open(yol).convert("RGB")
    if kosul == "karanlik":
        im = karart(im)
    elif kosul == "bulanik":
        im = bulaniklastir(im)
    elif kosul == "uzak":
        im = uzaklastir(im)
    im = im.resize((BOYUT, BOYUT))
    return np.asarray(im, dtype=np.float32).ravel() / 255.0

zor_sonuclar = []
for kosul in ["normal", "karanlik", "bulanik", "uzak"]:
    # 1) bütün test fotoğraflarını bu koşulda boz ve sayılara çevir
    vektorler = []
    for yol in test_yollari:
        vektorler.append(bozulmus_vektor(yol, kosul))
    X_kosul = np.array(vektorler)
    Z_kosul = pca.transform(scaler.transform(X_kosul))

    # 2) üç modeli ölç
    rf_acc = accuracy_score(test_markalari, rf_son.predict(Z_kosul))
    xgb_acc = accuracy_score(test_markalari, le.inverse_transform(xgb_son.predict(Z_kosul)))
    mlp_acc = accuracy_score(test_markalari, mlp_son.predict(Z_kosul))

    print(kosul, "-> RF:", round(rf_acc, 3), " XGBoost:", round(xgb_acc, 3), " MLP:", round(mlp_acc, 3))
    zor_sonuclar.append({"kosul": kosul, "RandomForest": rf_acc, "XGBoost": xgb_acc, "MLP": mlp_acc})

pd.DataFrame(zor_sonuclar).round(3).to_csv("zor_kosullar.csv", index=False)
print("Kaydedildi zor_kosullar.csv")