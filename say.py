import os

toplam = 0
for marka in sorted(os.listdir("data/raw")):
    sayi = len(os.listdir(f"data/raw/{marka}"))
    toplam += sayi
    print(f"{marka:12s} {sayi:4d}")
print(f"{'TOPLAM':12s} {toplam:4d}")