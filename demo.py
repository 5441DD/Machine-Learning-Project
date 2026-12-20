import numpy as np
import gradio as gr

#proje_A.py baştan sona çalışır, sonra bu değişkenler buraya gelir
from proje_A import BOYUT, scaler, pca, rf_son

print("Eğitim bitti, demo açılıyor...")


def marka_tahmin_et(resim):
    #proje_A.py'daki ön işlemenin aynısı
    resim = resim.convert("RGB")
    resim = resim.resize((BOYUT, BOYUT))
    vektor = np.asarray(resim, dtype=np.float32).ravel() / 255.0

    #eğitimdeki scaler ve pca ile dönüştür
    z = pca.transform(scaler.transform([vektor]))

    #her marka için olasılık
    olasiliklar = rf_son.predict_proba(z)[0]

    sonuc = {}
    for i in range(len(rf_son.classes_)):
        sonuc[rf_son.classes_[i]] = float(olasiliklar[i])
    return sonuc


arayuz = gr.Interface(
    fn=marka_tahmin_et,
    inputs=gr.Image(type="pil", label="Araba fotoğrafı"),
    outputs=gr.Label(num_top_classes=3, label="Tahmin (ilk 3 marka)"),
    title="Araba Marka Tanıma",
    description="Logosu görünen bir araba fotoğrafı yükleyin, model en olası 3 markayı göstersin.",
)

arayuz.launch()