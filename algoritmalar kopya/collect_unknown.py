"""Mevcut collect_images_genis.py ile aynı klasörde çalıştırın."""
import csv
import hashlib
import shutil
from datetime import datetime
import collect_images_genis as c

TARGET = 50
EXTRA = {
    'suzuki': ['Suzuki Swift', 'Suzuki Grand Vitara', 'Suzuki SX4', 'Suzuki Jimny'],
    'jeep': ['Jeep Wrangler', 'Jeep Grand Cherokee', 'Jeep Compass', 'Jeep Cherokee'],
    'mitsubishi': ['Mitsubishi Lancer', 'Mitsubishi Outlander', 'Mitsubishi Pajero', 'Mitsubishi Colt'],
    'mini': ['Mini Hatch R56', 'Mini Countryman R60', 'Mini Clubman R55', 'Mini Cooper R50'],
    'subaru': ['Subaru Impreza', 'Subaru XV', 'Subaru Outback', 'Subaru Legacy'],
    'chevrolet': ['Chevrolet Cruze', 'Chevrolet Malibu', 'Chevrolet Trax', 'Chevrolet Aveo', 'Chevrolet Spark', 'Chevrolet Captiva'],
}

def main():
    if not c.CSV_PATH.is_file():
        raise FileNotFoundError('Mevcut etiketler.csv bulunamadı.')
    with c.CSV_PATH.open('a', encoding='utf-8'):
        pass
    with c.CSV_PATH.open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    # Eski kayıtları değiştirmeden URL ve grup numaralarını yükle.
    labeled = set()
    for row in rows:
        p = c.BASE_DIR / row['dosya']
        if not p.is_file():
            raise RuntimeError(f'CSV kaydının fotoğrafı bulunamadı: {p}')
        labeled.add(p.resolve())
        c.USED_URLS.add(row['url'])
        c.GROUP_COUNTER = max(c.GROUP_COUNTER, int(row['grup']))
    folder = c.DATA_DIR / 'unknown'
    folder.mkdir(parents=True, exist_ok=True)
    for p in c.DATA_DIR.rglob('*.jpg'):
        c.HASHES.add(hashlib.sha256(p.read_bytes()).hexdigest())
        if p.parent == folder and p.resolve() not in labeled:
            raise RuntimeError(f'Etiketsiz Unknown fotoğrafı: {p.name}')
    backup = c.CSV_PATH.with_name('etiketler_unknown_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f') + '.bak')
    shutil.copy2(c.CSV_PATH, backup)
    results = {}
    for brand, old in c.UNKNOWN_BRANDS.items():
        models = list(old) + EXTRA[brand]
        def count(i):
            return len(list(folder.glob(f'{brand}_wikimedia_m{i:02d}_*.jpg')))
        def total():
            return len(list(folder.glob(f'{brand}_wikimedia_*.jpg')))
        print(f'\n{brand.upper()}: {total()}/{TARGET}')
        # Önce dengeli kotalar, sonra eksik kalan miktarı diğer modellerden tamamla.
        for i, model in enumerate(models, 1):
            remaining = TARGET - total()
            if remaining <= 0: break
            quota = (TARGET + len(models) - 1) // len(models)
            current = count(i)
            if current < quota:
                c.collect_model(brand, model, min(quota, current + remaining), folder, i)
        for i, model in enumerate(models, 1):
            remaining = TARGET - total()
            if remaining <= 0: break
            c.collect_model(brand, model, count(i) + remaining, folder, i)
        results[brand] = total()
    print('\nUNKNOWN SONUÇLARI')
    for brand, n in results.items():
        print(f'{brand}: {n}/{TARGET}')
    print(f'Toplam: {sum(results.values())}/{TARGET * len(results)}')

if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print('\nDurduruldu. Tekrar çalıştırarak devam edebilirsiniz.')
    except (OSError, RuntimeError, ValueError) as e:
        print(f'İşlem durdu: {e}')
        raise SystemExit(1)
