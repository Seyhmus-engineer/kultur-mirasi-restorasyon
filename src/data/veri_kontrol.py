from pathlib import Path
from collections import defaultdict
import csv
import hashlib

from PIL import Image, ImageOps


proje_klasoru = Path(__file__).resolve().parents[2]
veri_klasoru = proje_klasoru / "data" / "raw" / "paintings"
rapor_yolu = (
    proje_klasoru / "outputs" / "metrics" / "veri_kontrol_raporu.csv"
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

kayitlar = []
hash_gruplari = defaultdict(list)

for sira, yol in enumerate(dosyalar, start=1):
    dosya_adi = yol.relative_to(veri_klasoru).as_posix()

    try:
        # Görselin piksellerini açıp boyutunu kontrol et
        with Image.open(yol) as resim:
            resim.load()
            duzeltilmis = ImageOps.exif_transpose(resim)
            genislik, yukseklik = duzeltilmis.size

        # Dosyanın içeriğinden benzersiz bir kontrol değeri üret
        ozet = hashlib.sha256()

        with yol.open("rb") as dosya:
            for parca in iter(lambda: dosya.read(1024 * 1024), b""):
                ozet.update(parca)

        dosya_hash = ozet.hexdigest()
        hash_gruplari[dosya_hash].append(dosya_adi)

        kayitlar.append([
            dosya_adi, "OK", genislik, yukseklik, dosya_hash, ""
        ])

    except (OSError, ValueError, Image.DecompressionBombError) as hata:
        kayitlar.append([
            dosya_adi, "KONTROL_EDILEMEDI", "", "", "", str(hata)
        ])

    if sira % 250 == 0 or sira == len(dosyalar):
        print(f"Kontrol edilen: {sira} / {len(dosyalar)}")

# Sonuçları CSV dosyasına kaydet
rapor_yolu.parent.mkdir(parents=True, exist_ok=True)

with rapor_yolu.open("w", encoding="utf-8-sig", newline="") as rapor:
    yazici = csv.writer(rapor)
    yazici.writerow([
        "dosya", "durum", "genislik", "yukseklik", "sha256", "hata"
    ])
    yazici.writerows(kayitlar)

acilanlar = [kayit for kayit in kayitlar if kayit[1] == "OK"]
incelenemeyenler = [
    kayit for kayit in kayitlar if kayit[1] != "OK"
]

kucuk_gorseller = [
    kayit for kayit in acilanlar
    if min(kayit[2], kayit[3]) < 256
]

tekrar_gruplari = [
    grup for grup in hash_gruplari.values()
    if len(grup) > 1
]

print("\n--- KONTROL SONUÇLARI ---")
print("Toplam görsel:", len(dosyalar))
print("Açılabilen görsel:", len(acilanlar))
print("Kontrol edilemeyen görsel:", len(incelenemeyenler))
print("Kısa kenarı 256 pikselden küçük:", len(kucuk_gorseller))
print("Birebir aynı dosya grubu:", len(tekrar_gruplari))

for numara, grup in enumerate(tekrar_gruplari[:5], start=1):
    print(f"\nTekrar grubu {numara}:")
    for dosya_adi in grup:
        print("  ", dosya_adi)

print("\nRaporun konumu:", rapor_yolu)
print("VERI_KONTROL_TAMAM")