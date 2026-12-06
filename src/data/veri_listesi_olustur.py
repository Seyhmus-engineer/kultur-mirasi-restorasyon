from pathlib import Path
import csv


proje_klasoru = Path(__file__).resolve().parents[2]
veri_klasoru = proje_klasoru / "data" / "raw" / "paintings"

kontrol_raporu = (
    proje_klasoru / "outputs" / "metrics" / "veri_kontrol_raporu.csv"
)

cikis_klasoru = proje_klasoru / "data" / "processed"
uygun_liste_yolu = cikis_klasoru / "uygun_gorseller.csv"
bekleyen_liste_yolu = cikis_klasoru / "bekletilen_gorseller.csv"

parca_boyutu = 256

uzantilar = {
    ".jpg", ".jpeg", ".png", ".webp",
    ".bmp", ".tif", ".tiff"
}

if not kontrol_raporu.is_file():
    raise SystemExit(
        "Kontrol raporu bulunamadı. Önce veri_kontrol.py dosyasını çalıştır."
    )

# Son çalıştırdığımız kontrol raporunu oku
with kontrol_raporu.open(
    "r", encoding="utf-8-sig", newline=""
) as rapor:
    kayitlar = list(csv.DictReader(rapor))

if not kayitlar:
    raise SystemExit("Kontrol raporu boş.")

# Rapordaki dosyalar ile klasördeki güncel dosyalar eşleşiyor mu?
rapordaki_dosyalar = {kayit["dosya"] for kayit in kayitlar}

klasordeki_dosyalar = {
    yol.relative_to(veri_klasoru).as_posix()
    for yol in veri_klasoru.rglob("*")
    if yol.is_file() and yol.suffix.lower() in uzantilar
}

if len(rapordaki_dosyalar) != len(kayitlar):
    raise SystemExit("Kontrol raporunda aynı dosya adı birden fazla var.")

if rapordaki_dosyalar != klasordeki_dosyalar:
    print("Rapordan sonra görsel klasöründe değişiklik olmuş.")
    print("Önce veri_kontrol.py dosyasını tekrar çalıştır.")
    raise SystemExit

uygun_gorseller = []
bekletilen_gorseller = []

for kayit in kayitlar:
    yeni_kayit = {
        "dosya": kayit["dosya"],
        "genislik": kayit["genislik"],
        "yukseklik": kayit["yukseklik"],
        "sha256": kayit["sha256"],
        "neden": ""
    }

    if kayit["durum"] != "OK":
        yeni_kayit["neden"] = "gorsel_kontrol_edilemedi"
        bekletilen_gorseller.append(yeni_kayit)
        continue

    try:
        genislik = int(kayit["genislik"])
        yukseklik = int(kayit["yukseklik"])
    except ValueError:
        raise SystemExit(f"Boyut bilgisi okunamadı: {kayit['dosya']}")

    if min(genislik, yukseklik) < parca_boyutu:
        yeni_kayit["neden"] = "kisa_kenar_256_pikselden_kucuk"
        bekletilen_gorseller.append(yeni_kayit)
    else:
        uygun_gorseller.append(yeni_kayit)

cikis_klasoru.mkdir(parents=True, exist_ok=True)

alanlar = ["dosya", "genislik", "yukseklik", "sha256", "neden"]

for dosya_yolu, liste in [
    (uygun_liste_yolu, uygun_gorseller),
    (bekleyen_liste_yolu, bekletilen_gorseller)
]:
    with dosya_yolu.open(
        "w", encoding="utf-8-sig", newline=""
    ) as dosya:
        yazici = csv.DictWriter(dosya, fieldnames=alanlar)
        yazici.writeheader()
        yazici.writerows(liste)

print("--- VERİ LİSTESİ SONUÇLARI ---")
print("Toplam görsel:", len(kayitlar))
print("Uygun aday:", len(uygun_gorseller))
print("Bekletilen görsel:", len(bekletilen_gorseller))
print("Uygun liste:", uygun_liste_yolu)
print("Bekletilen liste:", bekleyen_liste_yolu)
print("VERI_LISTESI_HAZIR")