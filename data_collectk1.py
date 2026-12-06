import csv, os, time, requests

MODELLER = {
    "renault": ["Renault Clio", "Renault Megane", "Renault Symbol", "Renault Captur"],
    "fiat": ["Fiat Egea", "Fiat Doblo", "Fiat Linea", "Fiat Punto"],
    "toyota": ["Toyota Corolla", "Toyota C-HR", "Toyota Yaris", "Toyota Auris"],
    "volkswagen": ["Volkswagen Passat", "Volkswagen Golf", "Volkswagen Polo", "Volkswagen Tiguan"],
    "ford": ["Ford Focus", "Ford Fiesta", "Ford Kuga", "Ford Transit Courier"],
    "hyundai": ["Hyundai i20", "Hyundai i30", "Hyundai Tucson", "Hyundai Accent"],
    "peugeot": ["Peugeot 208", "Peugeot 308", "Peugeot 3008", "Peugeot 2008"],
    "opel": ["Opel Corsa", "Opel Astra", "Opel Insignia", "Opel Mokka"],
    "dacia": ["Dacia Duster", "Dacia Sandero", "Dacia Logan"],
    "honda": ["Honda Civic", "Honda CR-V", "Honda Jazz", "Honda City"],
    "unknown": ["Suzuki Swift", "Jeep Renegade", "Mitsubishi L200", "Mini Cooper", "Subaru Forester"],
}
API = "https://commons.wikimedia.org/w/api.php"
HEADERS = {"User-Agent": "car-brand-course-project/1.0"}
SAYI = 50          # her arama için en fazla kaç görsel (deneme için 5 yapabilirsin)


def ara(sorgu):
    p = {"action": "query", "format": "json", "generator": "search",
         "gsrsearch": f"{sorgu} front filetype:bitmap", "gsrnamespace": 6, "gsrlimit": SAYI,
         "prop": "imageinfo", "iiprop": "url", "iiurlwidth": 800}
    r = None
    for deneme in range(4):                                  # en fazla 4 deneme
        try:
            r = requests.get(API, params=p, headers=HEADERS, timeout=30)
            sayfalar = r.json().get("query", {}).get("pages", {})
            break
        except (requests.RequestException, ValueError):
            bekle = 10 * (deneme + 1)                        # 10, 20, 30, 40 sn
            kod = r.status_code if r is not None else "?"
            print(f"  sunucu cevap vermedi (kod {kod}), {bekle} sn bekleniyor...")
            time.sleep(bekle)
    else:
        print(f"  {sorgu} atlandı")
        return []

    sonuc = []
    for s in sayfalar.values():
        bilgi = s.get("imageinfo", [{}])[0]
        if "thumburl" in bilgi:
            sonuc.append((bilgi["thumburl"], bilgi.get("descriptionurl", "")))
    return sonuc


os.makedirs("data", exist_ok=True)
TAMAM_DOSYA = "data/tamamlanan.txt"
if os.path.exists(TAMAM_DOSYA):
    tamamlanan = set(open(TAMAM_DOSYA, encoding="utf-8").read().splitlines())
else:
    tamamlanan = set()

with open("data/etiketler.csv", "a", newline="", encoding="utf-8") as f:
    yaz = csv.writer(f)
    for marka, modeller in MODELLER.items():
        klasor = f"data/raw/{marka}"
        os.makedirs(klasor, exist_ok=True)
        sira = len(os.listdir(klasor))
        for model in modeller:
            if model in tamamlanan:                          # daha önce bittiyse atla
                continue
            sonuclar = ara(model)
            for url, kaynak in sonuclar:
                try:
                    veri = requests.get(url, headers=HEADERS, timeout=30).content
                except requests.RequestException as e:
                    print("  atlandı:", e)
                    continue
                sira += 1
                dosya = f"{marka}_wikimedia_{sira:04d}.jpg"
                with open(f"{klasor}/{dosya}", "wb") as g:
                    g.write(veri)
                yaz.writerow([dosya, marka, "wikimedia", kaynak, ""])
                time.sleep(0.5)                              # siteyi yormamak için
            if sonuclar:                                     # sadece başarılı aramaları "bitti" say
                with open(TAMAM_DOSYA, "a", encoding="utf-8") as t:
                    t.write(model + "\n")
            print(f"{marka} - {model}: tamam")
            time.sleep(2)                                    # aramalar arasında kısa mola

print("Hepsi bitti.")