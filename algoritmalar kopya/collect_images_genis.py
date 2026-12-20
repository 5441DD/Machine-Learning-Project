
import csv
import os
import shutil
import time
import hashlib
import requests
from pathlib import Path
from PIL import Image
from io import BytesIO

# ==================== AYARLAR ====================


TARGET_COUNT = 150  # İlk 10 modelin eski hedefi
UNKNOWN_COUNT = 75

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "raw"
CSV_PATH = BASE_DIR / "etiketler.csv"

API_URL = "https://commons.wikimedia.org/w/api.php"

# ==================== ARAÇ MODELLERİ ====================

BRANDS = {
    "bmw": [
        "BMW 1 Series F20",
        "BMW 2 Series F22",
        "BMW 3 Series G20",
        "BMW 4 Series G22",
        "BMW 5 Series G30",
        "BMW 7 Series G11",
        "BMW X1 F48",
        "BMW X3 G01",
        "BMW X5 G05",
        "BMW X6 G06"
    ],

    "mercedes_benz": [
        "Mercedes-Benz A-Class W177",
        "Mercedes-Benz B-Class W247",
        "Mercedes-Benz C-Class W205",
        "Mercedes-Benz C-Class W206",
        "Mercedes-Benz E-Class W213",
        "Mercedes-Benz S-Class W222",
        "Mercedes-Benz CLA C118",
        "Mercedes-Benz GLA H247",
        "Mercedes-Benz GLC X253",
        "Mercedes-Benz GLE V167"
    ],

    "audi": [
        "Audi A1 GB",
        "Audi A3 8V",
        "Audi A4 B9",
        "Audi A5 F5",
        "Audi A6 C8",
        "Audi A7 C8",
        "Audi Q2",
        "Audi Q3 F3",
        "Audi Q5 FY",
        "Audi Q7 4M"
    ],

    "skoda": [
        "Skoda Fabia III",
        "Skoda Fabia IV",
        "Skoda Octavia III",
        "Skoda Octavia IV",
        "Skoda Superb III",
        "Skoda Scala",
        "Skoda Kamiq",
        "Skoda Karoq",
        "Skoda Kodiaq",
        "Skoda Enyaq"
    ],

    "citroen": [
        "Citroen C1 2014",
        "Citroen C3 2016",
        "Citroen C3 Aircross",
        "Citroen C4 2020",
        "Citroen C4 Cactus",
        "Citroen C4 Picasso 2013",
        "Citroen C5 Aircross",
        "Citroen C5 X",
        "Citroen C-Elysee",
        "Citroen Berlingo 2018"
    ],

    "kia": [
        "Kia Picanto JA",
        "Kia Rio YB",
        "Kia Ceed CD",
        "Kia XCeed",
        "Kia Stonic",
        "Kia Sportage QL",
        "Kia Sportage NQ5",
        "Kia Sorento MQ4",
        "Kia Niro",
        "Kia EV6"
    ],

    "nissan": [
        "Nissan Micra K14",
        "Nissan Juke F15",
        "Nissan Juke F16",
        "Nissan Qashqai J11",
        "Nissan Qashqai J12",
        "Nissan X-Trail T32",
        "Nissan X-Trail T33",
        "Nissan Leaf ZE1",
        "Nissan Note E12",
        "Nissan Ariya"
    ],

    "seat": [
        "SEAT Ibiza 6J",
        "SEAT Ibiza KJ",
        "SEAT Leon 5F",
        "SEAT Leon KL",
        "SEAT Arona",
        "SEAT Ateca",
        "SEAT Tarraco",
        "SEAT Toledo 2012",
        "SEAT Alhambra 2010",
        "SEAT Mii"
    ],

    "volvo": [
        "Volvo V40 2012",
        "Volvo S60 2018",
        "Volvo S90",
        "Volvo V60 2018",
        "Volvo V90",
        "Volvo XC40",
        "Volvo XC60 2017",
        "Volvo XC90 2015",
        "Volvo C40",
        "Volvo EX30"
    ],

    "tesla": [
        "Tesla Model S 2012",
        "Tesla Model S 2016",
        "Tesla Model S 2021",
        "Tesla Model 3 2017",
        "Tesla Model 3 Highland",
        "Tesla Model X 2015",
        "Tesla Model X 2021",
        "Tesla Model Y 2020",
        "Tesla Model Y Juniper",
        "Tesla Cybertruck"
    ]
}


# Ek eski nesiller: mevcut m01-m10 numaraları korunur.
OLDER_MODELS = {'bmw': ['BMW 3 Series E46', 'BMW 3 Series E90', 'BMW 3 Series F30', 'BMW 5 Series E39', 'BMW 5 Series E60', 'BMW 5 Series F10', 'BMW X5 E53', 'BMW X5 E70', 'BMW X5 F15', 'BMW 1 Series E87'], 'mercedes_benz': ['Mercedes-Benz C-Class W203', 'Mercedes-Benz C-Class W204', 'Mercedes-Benz E-Class W210', 'Mercedes-Benz E-Class W211', 'Mercedes-Benz E-Class W212', 'Mercedes-Benz S-Class W220', 'Mercedes-Benz S-Class W221', 'Mercedes-Benz A-Class W168', 'Mercedes-Benz A-Class W169', 'Mercedes-Benz A-Class W176'], 'audi': ['Audi A3 8L', 'Audi A3 8P', 'Audi A4 B5', 'Audi A4 B6', 'Audi A4 B7', 'Audi A4 B8', 'Audi A6 C5', 'Audi A6 C6', 'Audi A6 C7', 'Audi Q7 4L'], 'skoda': ['Skoda Fabia I', 'Skoda Fabia II', 'Skoda Octavia I', 'Skoda Octavia II', 'Skoda Superb I', 'Skoda Superb II', 'Skoda Roomster', 'Skoda Yeti', 'Skoda Rapid 2012', 'Skoda Citigo'], 'citroen': ['Citroen C3 2002', 'Citroen C3 2009', 'Citroen C4 2004', 'Citroen C4 2010', 'Citroen C5 2001', 'Citroen C5 2008', 'Citroen Xsara', 'Citroen Xsara Picasso', 'Citroen Berlingo 1996', 'Citroen Berlingo 2008'], 'kia': ['Kia Picanto SA', 'Kia Picanto TA', 'Kia Rio DC', 'Kia Rio JB', 'Kia Rio UB', 'Kia Ceed ED', 'Kia Ceed JD', 'Kia Sportage KM', 'Kia Sportage SL', 'Kia Sorento BL'], 'nissan': ['Nissan Micra K11', 'Nissan Micra K12', 'Nissan Micra K13', 'Nissan Primera P12', 'Nissan Almera N16', 'Nissan X-Trail T30', 'Nissan X-Trail T31', 'Nissan Note E11', 'Nissan Leaf ZE0', 'Nissan Pathfinder R51'], 'seat': ['SEAT Ibiza 6K', 'SEAT Ibiza 6L', 'SEAT Leon 1M', 'SEAT Leon 1P', 'SEAT Toledo 1M', 'SEAT Toledo 5P', 'SEAT Alhambra 7M', 'SEAT Altea', 'SEAT Cordoba 6L', 'SEAT Arosa'], 'volvo': ['Volvo S40 1995', 'Volvo S40 2004', 'Volvo S60 2000', 'Volvo S60 2010', 'Volvo S80 1998', 'Volvo S80 2006', 'Volvo V70 2000', 'Volvo V70 2007', 'Volvo XC90 2002', 'Volvo XC60 2008'], 'tesla': ['Tesla Roadster 2008']}

for brand, older in OLDER_MODELS.items():
    BRANDS[brand].extend(older)

UNKNOWN_BRANDS = {
    "suzuki": [
        "Suzuki Swift 2017",
        "Suzuki Vitara 2015",
        "Suzuki S-Cross 2022"
    ],
    "jeep": [
        "Jeep Renegade",
        "Jeep Compass 2017",
        "Jeep Cherokee KL"
    ],
    "mitsubishi": [
        "Mitsubishi ASX",
        "Mitsubishi Outlander 2022",
        "Mitsubishi Eclipse Cross"
    ],
    "mini": [
        "Mini Cooper F56",
        "Mini Countryman F60",
        "Mini Clubman F54"
    ],
    "subaru": [
        "Subaru Forester SK",
        "Subaru Impreza 2017",
        "Subaru XV 2017"
    ],
    "chevrolet": [
        "Chevrolet Cruze 2016",
        "Chevrolet Malibu 2016",
        "Chevrolet Trax 2017"
    ]
}

# ==================== FİLTRELER ====================

FORBIDDEN_WORDS = [
    "logo", "icon", "diagram", "drawing",
    "render", "toy", "diecast", "screenshot",
    "blueprint", "interior", "engine",
    "dashboard", "steering wheel",
    "instrument cluster", "brochure",
    "advertisement", "concept", "prototype",
    "modified", "customized", "tuning",
    "bodykit", "body kit", "widebody",
    "liberty walk", "mansory", "brabus",
    "race car", "racing", "rally",
    "drift", "motorsport", "drag race",
    "wreck", "crashed", "accident",
    "damaged", "abandoned", "rusty",
    "vintage", "classic car", "scale model",
    "hot wheels", "lego", "police car",
    "ambulance", "camouflage"
]

PREFERRED_WORDS = [
    "front", "rear", "quarter",
    "parked", "street", "road",
    "parking", "exterior"
]

SESSION = requests.Session()

SESSION.headers.update({
    "User-Agent": (
        "CarBrandAcademicProject/2.0 "
        "(Educational image collection)"
    )
})

HASHES = set()
USED_URLS = set()
GROUP_COUNTER = 0


# ==================== BAŞLANGIÇ ====================

def initialize():
    global GROUP_COUNTER

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    if not CSV_PATH.exists():
        with open(
            CSV_PATH, "w",
            newline="", encoding="utf-8-sig"
        ) as file:

            writer = csv.writer(file)

            writer.writerow([
                "dosya",
                "marka",
                "kaynak",
                "url",
                "grup"
            ])

    # CSV kilitliyse hiçbir fotoğraf indirmeden dur.
    with CSV_PATH.open("a", encoding="utf-8"):
        pass

    with CSV_PATH.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        fields = reader.fieldnames
        rows = list(reader)

    valid_rows = []
    labeled = set()
    for row in rows:
        path = BASE_DIR / row["dosya"]
        if not path.is_file():
            continue
        valid_rows.append(row)
        labeled.add(path.resolve())
        USED_URLS.add(row["url"])
        try:
            GROUP_COUNTER = max(GROUP_COUNTER, int(row["grup"]))
        except (ValueError, TypeError):
            pass

    # Silinmiş fotoğrafların eski etiketlerini temizle; önce yedek al.
    if len(valid_rows) != len(rows):
        shutil.copy2(CSV_PATH, CSV_PATH.with_suffix(".csv.bak"))
        temp = CSV_PATH.with_suffix(".csv.tmp")
        with temp.open("w", encoding="utf-8-sig", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            writer.writerows(valid_rows)
        os.replace(temp, CSV_PATH)

    # Etiketsiz fotoğrafları silmeden veri setinin dışına taşı.
    for path in DATA_DIR.rglob("*.jpg"):
        if path.resolve() not in labeled:
            destination = BASE_DIR / "etiketsiz_yedek" / path.relative_to(DATA_DIR)
            destination.parent.mkdir(parents=True, exist_ok=True)
            while destination.exists():
                destination = destination.with_name(destination.stem + "_yedek.jpg")
            shutil.move(str(path), str(destination))
            print(f"Etiketsiz fotoğraf yedeklendi: {path.name}")
        else:
            HASHES.add(hashlib.sha256(path.read_bytes()).hexdigest())


# ==================== HTTP İSTEKLERİ ====================

def request_url(url, params=None, image_request=False):

    for attempt in range(1 if image_request else 3):

        try:
            response = SESSION.get(
                url,
                params=params,
                timeout=10 if image_request else 30
            )

            if response.status_code == 429:
                wait = response.headers.get(
                    "Retry-After", "60"
                )

                try:
                    wait = max(1, int(wait))
                except ValueError:
                    wait = 60

                print(
                    f"İstek sınırı: {wait} saniye bekleniyor."
                )

                time.sleep(wait)
                continue

            response.raise_for_status()

            return response

        except requests.RequestException as error:

            print(f"Bağlantı hatası: {error}")
            if image_request:
                print("Fotoğraf atlandı, sıradaki deneniyor.")
                return None
            time.sleep(5 * (attempt + 1))

    return None


# ==================== FOTOĞRAF ARAMA ====================

def search_images(query, max_pages=3):

    continuation = {}

    for _ in range(max_pages):

        params = {
            "action": "query",
            "generator": "search",
            "gsrsearch": query,
            "gsrnamespace": 6,
            "gsrlimit": 50,
            "prop": "imageinfo",
            "iiprop": "url|mime|size",
            "iiurlwidth": 800,
            "format": "json"
        }

        params.update(continuation)

        response = request_url(
            API_URL, params=params
        )

        if response is None:
            break

        data = response.json()

        pages = data.get(
            "query", {}
        ).get("pages", {})

        candidates = []

        for page in pages.values():

            title = page.get("title", "").lower()

            # İstenmeyen fotoğrafları filtrele.
            if any(
                word in title
                for word in FORBIDDEN_WORDS
            ):
                continue

            info = page.get("imageinfo", [])

            if not info:
                continue

            info = info[0]

            if info.get("mime") not in [
                "image/jpeg",
                "image/png",
                "image/webp"
            ]:
                continue

            if (
                info.get("width", 0) < 400
                or info.get("height", 0) < 300
            ):
                continue

            # Ön ve arka açıları önceliklendir.
            score = sum(
                word in title
                for word in PREFERRED_WORDS
            )

            candidates.append({
                "title": title,
                "score": score,
                "download_url": info.get(
                    "thumburl", info["url"]
                ),
                "source_url": info.get(
                    "descriptionurl", info["url"]
                )
            })

        candidates.sort(
            key=lambda item: item["score"],
            reverse=True
        )

        for item in candidates:
            yield item

        continuation = data.get("continue")

        if not continuation:
            break

        time.sleep(1)


# ==================== FOTOĞRAF İNDİRME ====================

def download_image(item, destination):

    source_url = item["source_url"]

    if source_url in USED_URLS:
        return False

    try:

        response = request_url(
            item["download_url"], image_request=True
        )

        if response is None:
            return False

        with Image.open(
            BytesIO(response.content)
        ) as image:

            image = image.convert("RGB")

            if (
                image.width < 224
                or image.height < 224
            ):
                return False

            # Çok dar veya aşırı geniş görselleri ele.
            ratio = image.width / image.height

            if ratio < 0.5 or ratio > 3.0:
                return False

            image.thumbnail((800, 800))

            buffer = BytesIO()

            image.save(
                buffer,
                format="JPEG",
                quality=90
            )

            image_bytes = buffer.getvalue()

        image_hash = hashlib.sha256(
            image_bytes
        ).hexdigest()

        if image_hash in HASHES:
            return False

        destination.write_bytes(image_bytes)

        HASHES.add(image_hash)
        USED_URLS.add(source_url)

        return True

    except Exception as error:

        print(f"Fotoğraf hatası: {error}")

        return False


# ==================== CSV ETİKETLEME ====================

def save_label(path, brand, source_url):

    global GROUP_COUNTER

    GROUP_COUNTER += 1

    with open(
        CSV_PATH, "a",
        newline="", encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            path.relative_to(BASE_DIR).as_posix(),
            brand,
            "wikimedia",
            source_url,
            GROUP_COUNTER
        ])


# ==================== MODEL BAZLI TOPLAMA ====================

def collect_model(
    brand, model, target,
    brand_dir, model_index
):

    prefix = (
        f"{brand}_wikimedia_m{model_index:02d}"
    )

    existing = list(
        brand_dir.glob(f"{prefix}_*.jpg")
    )

    count = len(existing)

    sequence = max(
        [
            int(path.stem.split("_")[-1])
            for path in existing
        ],
        default=0
    )

    print(f"\nModel: {model}")
    print(f"Mevcut: {count}/{target}")

    if count >= target:
        return count

    # Farklı açılardan dengeli fotoğraf toplamaya çalış.
    queries = [
        f'"{model}" front',
        f'"{model}" rear',
        f'"{model}"'
    ]

    remaining = target - count

    front_limit = (remaining + 1) // 2
    rear_limit = remaining // 2

    limits = [
        front_limit,
        rear_limit,
        target
    ]

    for query, query_limit in zip(
        queries, limits
    ):

        if count >= target:
            break

        downloaded = 0

        print(f"Aranıyor: {query}")

        for item in search_images(query):

            if (
                count >= target
                or downloaded >= query_limit
            ):
                break

            if item["source_url"] in USED_URLS:
                continue

            filename = (
                f"{prefix}_{sequence + 1:04d}.jpg"
            )

            destination = brand_dir / filename

            if download_image(item, destination):

                try:
                    save_label(destination, brand, item["source_url"])
                except OSError:
                    # Etiket yazılamadıysa yeni fotoğrafı geri al.
                    HASHES.discard(hashlib.sha256(destination.read_bytes()).hexdigest())
                    USED_URLS.discard(item["source_url"])
                    destination.unlink()
                    raise

                count += 1
                sequence += 1
                downloaded += 1

                print(
                    f"[{count}/{target}] {filename}"
                )

            time.sleep(1)

    return count


# ==================== MARKA BAZLI TOPLAMA ====================

def collect_brand(
    brand, models, target, folder=None
):

    folder = folder or brand

    brand_dir = DATA_DIR / folder
    brand_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 60)
    print(f"MARKA: {brand.upper()}")
    print(f"HEDEF: {target}")
    print("=" * 60)

    base, remainder = divmod(
        target, len(models)
    )

    total = 0
    model_counts = []

    # Her araç modeline eşit kota ayır.
    for index, model in enumerate(models):

        model_target = base + (
            index < remainder
        )

        count = collect_model(
            brand,
            model,
            model_target,
            brand_dir,
            index + 1
        )

        model_counts.append(count)
        total += count

    # Eksik kalan fotoğrafları diğer modellerden tamamla.
    if total < target:

        print(
            f"\nEksik fotoğraf: {target - total}"
        )

        print("Tamamlama aşaması başlıyor.")

        for index, model in enumerate(models):

            if total >= target:
                break

            old_count = model_counts[index]

            extra = min(5, target - total)

            new_count = collect_model(
                brand,
                model,
                old_count + extra,
                brand_dir,
                index + 1
            )

            total += new_count - old_count
            model_counts[index] = new_count

    print(
        f"\n{brand.upper()} SONUÇ: {total}/{target}"
    )

    return total


# ==================== SONUÇ ÖZETİ ====================

def show_summary():

    print("\n" + "=" * 60)
    print("VERİ SETİ ÖZETİ")
    print("=" * 60)

    total = 0

    for folder in sorted(DATA_DIR.iterdir()):

        if folder.is_dir():

            count = len(
                list(folder.glob("*.jpg"))
            )

            total += count

            print(
                f"{folder.name:<20}: {count}"
            )

    print("-" * 60)
    print(f"TOPLAM FOTOĞRAF: {total}")
    print(f"ETİKET DOSYASI: {CSV_PATH}")
    print("\nEKSİK MODEL KOTALARI")
    unknown_base, unknown_remainder = divmod(UNKNOWN_COUNT, len(UNKNOWN_BRANDS))
    for brands, unknown in ((BRANDS, False), (UNKNOWN_BRANDS, True)):
        for index, (brand, models) in enumerate(brands.items()):
            target = unknown_base + (index < unknown_remainder) if unknown else 15 * len(models)
            base, remainder = divmod(target, len(models))
            folder = DATA_DIR / ("unknown" if unknown else brand)
            for i, model in enumerate(models):
                quota = base + (i < remainder)
                count = len(list(folder.glob(f"{brand}_wikimedia_m{i+1:02d}_*.jpg")))
                if count < quota:
                    print(f"{model}: {count}/{quota} (eksik: {quota-count})")


# ==================== ANA PROGRAM ====================

def main():

    initialize()

    print("TOPLU İNDİRME MODU AKTİF")

    for brand, models in BRANDS.items():

        collect_brand(
            brand,
            models,
            15 * len(models)
        )

    base, remainder = divmod(
        UNKNOWN_COUNT,
        len(UNKNOWN_BRANDS)
    )

    for index, (brand, models) in enumerate(
        UNKNOWN_BRANDS.items()
    ):

        target = base + (
            index < remainder
        )

        collect_brand(
            brand,
            models,
            target,
            folder="unknown"
        )

    show_summary()


if __name__ == "__main__":
    try:
        main()
    except PermissionError as error:
        print(f"Dosya erişim hatası: {error}")
        print("CSV dosyasını ve Excel'i kapatıp tekrar çalıştırın.")
        raise SystemExit(1)
    except KeyboardInterrupt:
        print("\nİndirme durduruldu. Tekrar çalıştırarak devam edebilirsiniz.")
