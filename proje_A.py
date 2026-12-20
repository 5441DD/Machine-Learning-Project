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


#çıktı klasörleri
os.makedirs("sonuclar/tablolar", exist_ok=True)
os.makedirs("sonuclar/grafikler", exist_ok=True)
os.makedirs("sonuclar/model", exist_ok=True)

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
sonuc_tablosu.to_csv("sonuclar/tablolar/sonuclar_oncesi.csv", index=False)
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
plt.savefig("sonuclar/grafikler/optimizasyon_oncesi_sonrasi.png", dpi=150, bbox_inches="tight")
print("Grafik kaydedildi: optimizasyon_oncesi_sonrasi.png")
#############################################################

#son test ölçümü
print("\nTEST SETİ: son ölçüm")
X_test, y_test = X[bolum == "test"], y[bolum == "test"]
Z_test = pca.transform(scaler.transform(X_test))
y_test_sayi = le.transform(y_test)

test_sonuclari = []

#Random Forest(en iyi ayar)
agac_sayisi, derinlik, ozellik = rf_en_iyi_ayar          #grid search'ün bulduğu ayar
rf_son = RandomForestClassifier(n_estimators=agac_sayisi, max_depth=derinlik, max_features=ozellik, class_weight="balanced", n_jobs=-1, random_state=42)

baslangic = time.perf_counter(); rf_son.fit(Z_train, y_train); egitim_sn = time.perf_counter() - baslangic
baslangic = time.perf_counter(); olas = rf_son.predict_proba(Z_test)
tahmin_ms = (time.perf_counter() - baslangic) / len(Z_test) * 1000
tahmin = rf_son.classes_[olas.argmax(axis=1)]
test_sonuclari.append({"model": "RandomForest",
    "accuracy": accuracy_score(y_test, tahmin),
    "top3": top_k_accuracy_score(y_test, olas, k=3, labels=rf_son.classes_),
    "macro_f1": f1_score(y_test, tahmin, average="macro"),
    "egitim_sn": egitim_sn, "tahmin_ms": tahmin_ms,
    "train_accuracy": accuracy_score(y_train, rf_son.predict(Z_train))})

#XGBoost(en iyi ayar)
agac_sayisi, derinlik, ogrenme_hizi = xgb_en_iyi_ayar
xgb_son = XGBClassifier(n_estimators=agac_sayisi, max_depth=derinlik, learning_rate=ogrenme_hizi,n_jobs=-1, random_state=42)
baslangic = time.perf_counter(); xgb_son.fit(Z_train, y_train_sayi, sample_weight=agirlik); egitim_sn = time.perf_counter() - baslangic
baslangic = time.perf_counter(); olas = xgb_son.predict_proba(Z_test)
tahmin_ms = (time.perf_counter() - baslangic) / len(Z_test) * 1000
tahmin = olas.argmax(axis=1)
test_sonuclari.append({"model": "XGBoost",
    "accuracy": accuracy_score(y_test_sayi, tahmin),
    "top3": top_k_accuracy_score(y_test_sayi, olas, k=3, labels=range(len(le.classes_))),
    "macro_f1": f1_score(y_test_sayi, tahmin, average="macro"),
    "egitim_sn": egitim_sn, "tahmin_ms": tahmin_ms,
    "train_accuracy": accuracy_score(y_train_sayi, xgb_son.predict(Z_train))})
xgb_test_tahmin = le.inverse_transform(tahmin)       # marka bazında analiz için sakla

#MLP(en iyi ayar)
katmanlar, alpha, ogrenme_hizi = mlp_en_iyi_ayar
mlp_son = MLPClassifier(hidden_layer_sizes=katmanlar, alpha=alpha, learning_rate_init=ogrenme_hizi, early_stopping=True, max_iter=300, random_state=42)
baslangic = time.perf_counter(); mlp_son.fit(Z_train, y_train); egitim_sn = time.perf_counter() - baslangic
baslangic = time.perf_counter(); olas = mlp_son.predict_proba(Z_test)
tahmin_ms = (time.perf_counter() - baslangic) / len(Z_test) * 1000
tahmin = mlp_son.classes_[olas.argmax(axis=1)]
test_sonuclari.append({"model": "MLP",
    "accuracy": accuracy_score(y_test, tahmin),
    "top3": top_k_accuracy_score(y_test, olas, k=3, labels=mlp_son.classes_),
    "macro_f1": f1_score(y_test, tahmin, average="macro"),
    "egitim_sn": egitim_sn, "tahmin_ms": tahmin_ms,
    "train_accuracy": accuracy_score(y_train, mlp_son.predict(Z_train))})

test_tablosu = pd.DataFrame(test_sonuclari).round(3)
test_tablosu.to_csv("sonuclar/tablolar/sonuclar_test.csv", index=False)
print(test_tablosu)

print("\nXGBoost: marka bazında sonuçlar (test)")
print(classification_report(y_test, xgb_test_tahmin, zero_division=0))
rapor = classification_report(y_test, xgb_test_tahmin, zero_division=0, output_dict=True)
pd.DataFrame(rapor).transpose().round(3).to_csv("sonuclar/tablolar/marka_bazinda_test_xgboost.csv")


fig, ax = plt.subplots(figsize=(11, 11))
ConfusionMatrixDisplay.from_predictions(y_test, xgb_test_tahmin, xticks_rotation=90, colorbar=False, ax=ax)
plt.title("XGBoost - Confusion Matrix (test)")
plt.savefig("sonuclar/grafikler/confusion_matrix_xgboost.png", dpi=150, bbox_inches="tight")
print("Kaydedildi: confusion_matrix_xgboost.png")


#Grafik 1 test sonuçları
plt.figure()
x = np.arange(len(test_tablosu))
plt.bar(x - 0.2, test_tablosu["accuracy"], width=0.4, label="Accuracy")
plt.bar(x + 0.2, test_tablosu["macro_f1"], width=0.4, label="Macro-F1")
sans = 1 / df["marka"].nunique()        #10 markada 0.10 20 markada 0.05
plt.axhline(sans, color="gray", linestyle="--", label=f"Rastgele tahmin (%{sans * 100:.0f})")
plt.xticks(x, test_tablosu["model"])
plt.ylabel("Skor (test)")
plt.title("Modellerin test seti performansı")
plt.legend()
plt.savefig("sonuclar/grafikler/test_sonuclari.png", dpi=150, bbox_inches="tight")

#Grafik 2 sınıf dengesi
plt.figure(figsize=(7, 8))
sayilar = df["marka"].value_counts().sort_values()
plt.barh(sayilar.index, sayilar.values)
plt.axvspan(100, 150, color="green", alpha=0.15, label="Hedef aralık (100-150)")
plt.xlabel("Fotoğraf sayısı")
plt.title("Marka başına fotoğraf sayısı")
plt.legend()
plt.savefig("sonuclar/grafikler/sinif_dengesi.png", dpi=150, bbox_inches="tight")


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
marka_bazinda = []                      #XGBoost için marka x koşul sonuçları
markalar = sorted(set(test_markalari))

for kosul in ["normal", "karanlik", "bulanik", "uzak"]:
    #bütün test fotoğraflarını bu koşulda boz ve sayılara çevir
    vektorler = []
    for yol in test_yollari:
        vektorler.append(bozulmus_vektor(yol, kosul))
    X_kosul = np.array(vektorler)
    Z_kosul = pca.transform(scaler.transform(X_kosul))

    #üç modeli ölç
    rf_acc = accuracy_score(test_markalari, rf_son.predict(Z_kosul))
    xgb_tahmin = le.inverse_transform(xgb_son.predict(Z_kosul))
    xgb_acc = accuracy_score(test_markalari, xgb_tahmin)
    mlp_acc = accuracy_score(test_markalari, mlp_son.predict(Z_kosul))

    print(kosul, "-> RF:", round(rf_acc, 3), " XGBoost:", round(xgb_acc, 3), " MLP:", round(mlp_acc, 3))
    zor_sonuclar.append({"kosul": kosul, "RandomForest": rf_acc, "XGBoost": xgb_acc, "MLP": mlp_acc})

    #XGBoost: her marka için ayrı doğruluk
    for marka in markalar:
        secili = test_markalari == marka                  #sadece bu markanın fotoğrafları
        dogruluk = accuracy_score(test_markalari[secili], xgb_tahmin[secili])
        marka_bazinda.append({"marka": marka, "kosul": kosul, "dogruluk": dogruluk})

pd.DataFrame(zor_sonuclar).round(3).to_csv("sonuclar/tablolar/zor_kosullar.csv", index=False)

#marka x koşul tablosu
marka_tablosu = pd.DataFrame(marka_bazinda).pivot(index="marka", columns="kosul", values="dogruluk")
marka_tablosu = marka_tablosu[["normal", "karanlik", "bulanik", "uzak"]]     #sütun sırası
marka_tablosu.round(3).to_csv("sonuclar/tablolar/zor_kosullar_marka_xgboost.csv")
print(marka_tablosu.round(2))

#ısı haritası
plt.figure(figsize=(6, 9))
plt.imshow(marka_tablosu.values, cmap="Blues", vmin=0, vmax=1)
plt.colorbar(label="Doğruluk")
plt.xticks(range(len(marka_tablosu.columns)), marka_tablosu.columns)
plt.yticks(range(len(marka_tablosu.index)), marka_tablosu.index)
for i in range(len(marka_tablosu.index)):
    for j in range(len(marka_tablosu.columns)):
        plt.text(j, i, f"{marka_tablosu.values[i, j]:.2f}", ha="center", va="center")
plt.title("XGBoost: marka ve koşula göre doğruluk (test)")
plt.savefig("sonuclar/grafikler/zor_kosullar_marka_xgboost.png", dpi=150, bbox_inches="tight")
print("Kaydedildi: zor_kosullar.csv, zor_kosullar_marka_xgboost.csv/.png")



#####################################################################
#####################################################################
#BİLİNMEYEN MARKA EŞİĞİ (XGBoost)
print("\nBİLİNMEYEN MARKA EŞİĞİ")
from sklearn.metrics import roc_curve, roc_auc_score, precision_recall_curve, average_precision_score

#unknown fotoğraflar 20. satırda df ten çıkarılmıştı split.csv den tekrar okuyoruz
tum = pd.read_csv("data/split.csv")
unk_val_yollari = tum["yol"][tum["bolum"] == "unknown_val"].values
unk_test_yollari = tum["yol"][tum["bolum"] == "unknown_test"].values

X_unk_val = np.stack([goruntu_vektoru(yol) for yol in unk_val_yollari])
X_unk_test = np.stack([goruntu_vektoru(yol) for yol in unk_test_yollari])
Z_unk_val = pca.transform(scaler.transform(X_unk_val))
Z_unk_test = pca.transform(scaler.transform(X_unk_test))

#güven = modelin en yüksek olasılığı
guven_val_bilinen = xgb_son.predict_proba(Z_val).max(axis=1)
guven_val_bilinmeyen = xgb_son.predict_proba(Z_unk_val).max(axis=1)
guven_test_bilinen = xgb_son.predict_proba(Z_test).max(axis=1)
guven_test_bilinmeyen = xgb_son.predict_proba(Z_unk_test).max(axis=1)

#bulmak istediğimiz şey bilinmeyen - etiketi 1 bilinen - 0
#skor güven ne kadar düşükse fotoğraf o kadar "bilinmeyen"
etiket_val = np.concatenate([np.zeros(len(guven_val_bilinen)), np.ones(len(guven_val_bilinmeyen))])
skor_val = 1 - np.concatenate([guven_val_bilinen, guven_val_bilinmeyen])

etiket_test = np.concatenate([np.zeros(len(guven_test_bilinen)), np.ones(len(guven_test_bilinmeyen))])
skor_test = 1 - np.concatenate([guven_test_bilinen, guven_test_bilinmeyen])

#eşiği VAL setinde seç TPR - FPR en büyük olan nokta
guven_esigi = np.percentile(guven_val_bilinen, 10)
print("Seçilen güven eşiği (val):", round(guven_esigi, 3))
print("Val: bilinen reddetme:", round(np.mean(guven_val_bilinen < guven_esigi), 3), " bilinmeyen yakalama:", round(np.mean(guven_val_bilinmeyen < guven_esigi), 3))

#TEST setinde raporla
yakalanan_bilinmeyen = np.mean(guven_test_bilinmeyen < guven_esigi)   #bilinmeyenlerin yüzde kaçı yakalandı
reddedilen_bilinen = np.mean(guven_test_bilinen < guven_esigi)        #bilinenlerin yüzde kaçı yanlışlıkla reddedildi
test_roc_auc = roc_auc_score(etiket_test, skor_test)
test_pr_auc = average_precision_score(etiket_test, skor_test)

print("Test ROC-AUC:", round(test_roc_auc, 3), " (rastgele: 0.5)")
print("Test PR-AUC:", round(test_pr_auc, 3), " (rastgele:", round(etiket_test.mean(), 3), ")")
print("Bilinmeyenlerin yakalanan oranı:", round(yakalanan_bilinmeyen, 3))
print("Bilinenlerin yanlışlıkla reddedilen oranı:", round(reddedilen_bilinen, 3))

pd.DataFrame([{
    "model": "XGBoost",
    "guven_esigi": guven_esigi,
    "test_roc_auc": test_roc_auc,
    "test_pr_auc": test_pr_auc,
    "bilinmeyen_yakalama": yakalanan_bilinmeyen,
    "bilinen_reddetme": reddedilen_bilinen,
}]).round(3).to_csv("sonuclar/tablolar/bilinmeyen_esik_xgboost.csv", index=False)

#ROC ve PR eğrileri test yan yana
fpr_t, tpr_t, _ = roc_curve(etiket_test, skor_test)
precision_t, recall_t, _ = precision_recall_curve(etiket_test, skor_test)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 5))
ax1.plot(fpr_t, tpr_t, label=f"XGBoost (AUC = {test_roc_auc:.2f})")
ax1.plot([0, 1], [0, 1], color="gray", linestyle="--", label="Rastgele")
ax1.set_xlabel("False Positive Rate")
ax1.set_ylabel("True Positive Rate (bilinmeyeni yakalama)")
ax1.set_title("ROC - bilinmeyen marka tespiti (test)")
ax1.legend()

ax2.plot(recall_t, precision_t, label=f"XGBoost (AP = {test_pr_auc:.2f})")
ax2.axhline(etiket_test.mean(), color="gray", linestyle="--", label="Rastgele")
ax2.set_xlabel("Recall")
ax2.set_ylabel("Precision")
ax2.set_title("Precision-Recall - bilinmeyen marka tespiti (test)")
ax2.legend()

plt.savefig("sonuclar/grafikler/bilinmeyen_roc_pr_xgboost.png", dpi=150, bbox_inches="tight")
print("Kaydedildi: bilinmeyen_esik_xgboost.csv, bilinmeyen_roc_pr_xgboost.png")


#####################################################################
#Eğitilmiş modelleri kaydet (arkadaş kendi testlerinde yükleyebilsin)
import joblib

kayit = {
    "BOYUT": BOYUT,          #64
    "scaler": scaler,        #train setiyle fit edilmiş StandardScaler
    "pca": pca,              #train setiyle fit edilmiş PCA (100 bileşen)
    "le": le,                #XGBoost için marka <-> sayı dönüştürücü
    "rf": rf_son,            #final Random Forest
    "xgb": xgb_son,          #final XGBoost
    "mlp": mlp_son,          #final MLP
}
joblib.dump(kayit, "sonuclar/model/klasik_modeller.joblib")
print("Kaydedildi sonuclar/model/klasik_modeller.joblib")