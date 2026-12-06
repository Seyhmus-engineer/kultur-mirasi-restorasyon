from pathlib import Path
from itertools import combinations
import csv

import imagehash
from PIL import Image, ImageOps


proje_klasoru = Path(__file__).resolve().parents[2]
veri_klasoru = proje_klasoru / "data" / "raw" / "paintings"
rapor_yolu = (
    proje_klasoru / "outputs" / "metrics" / "benzer_gorsel_adaylari.csv"
)

uzantilar = {
    ".jpg", ".jpeg", ".png", ".webp",
    ".bmp", ".tif", ".tiff"
}

dosyalar = sorted(
    yol for yol in veri_klasoru.rglob("*")
    if yol.is_file() and yol.suffix.lower() in uzantilar
)

if not dosyalar:
    raise SystemExit("Görsel bulunamadı. paintings klasörünü kontrol et.")

# 64 bitlik görsel özetler arasındaki ilk inceleme eşiği
mesafe_esigi = 6

imzalar = []
hatalar = []

print("Görsellerin benzerlik özetleri hesaplanıyor...")

for sira, yol in enumerate(dosyalar, start=1):
    dosya_adi = yol.relative_to(veri_klasoru).as_posix()

    try:
        with Image.open(yol) as resim:
            duzeltilmis = ImageOps.exif_transpose(resim)
            gorsel_hash = imagehash.phash(duzeltilmis, hash_size=8)

        # Hesaplamayı hızlandırmak için özeti tam sayıya çevir
        imzalar.append((dosya_adi, int(str(gorsel_hash), 16)))

    except (OSError, ValueError, Image.DecompressionBombError) as hata:
        hatalar.append((dosya_adi, str(hata)))
        print(f"Kontrol edilemedi: {dosya_adi} - {hata}")

    if sira % 250 == 0 or sira == len(dosyalar):
        print(f"Özeti hesaplanan: {sira} / {len(dosyalar)}")

if len(imzalar) < 2:
    raise SystemExit("Karşılaştırma için yeterli görsel okunamadı.")

toplam_cift = len(imzalar) * (len(imzalar) - 1) // 2
aday_sayisi = 0
ilk_adaylar = []

rapor_yolu.parent.mkdir(parents=True, exist_ok=True)

print("\nGörseller birbiriyle karşılaştırılıyor...")

with rapor_yolu.open("w", encoding="utf-8-sig", newline="") as rapor:
    yazici = csv.writer(rapor)
    yazici.writerow(["dosya_1", "dosya_2", "phash_mesafesi"])

    for sira, ((ad_1, hash_1), (ad_2, hash_2)) in enumerate(
        combinations(imzalar, 2), start=1
    ):
        mesafe = (hash_1 ^ hash_2).bit_count()

        if mesafe <= mesafe_esigi:
            yazici.writerow([ad_1, ad_2, mesafe])
            aday_sayisi += 1

            if len(ilk_adaylar) < 10:
                ilk_adaylar.append((ad_1, ad_2, mesafe))

        if sira % 1_000_000 == 0:
            print(f"Karşılaştırılan çift: {sira} / {toplam_cift}")

print("\n--- BENZERLİK KONTROLÜ ---")
print("Özeti hesaplanan görsel:", len(imzalar))
print("Kontrol edilemeyen görsel:", len(hatalar))
print("Karşılaştırılan çift:", toplam_cift)
print("Benzer görsel adayı:", aday_sayisi)
print("Kullanılan mesafe eşiği:", mesafe_esigi)

for ad_1, ad_2, mesafe in ilk_adaylar:
    print(f"  {ad_1} | {ad_2} | Mesafe: {mesafe}")

print("\nRaporun konumu:", rapor_yolu)
print("BENZERLIK_KONTROL_TAMAM")