from pathlib import Path
from collections import defaultdict
import csv
import hashlib
import json
import random


proje_klasoru = Path(__file__).resolve().parents[2]

veri_klasoru = proje_klasoru / "data" / "raw" / "paintings"
islenmis_klasoru = proje_klasoru / "data" / "processed"
ayrim_klasoru = proje_klasoru / "data" / "splits"

uygun_liste_yolu = islenmis_klasoru / "uygun_gorseller.csv"
bekleyen_liste_yolu = islenmis_klasoru / "bekletilen_gorseller.csv"

train_yolu = ayrim_klasoru / "train.csv"
validation_yolu = ayrim_klasoru / "validation.csv"
test_yolu = ayrim_klasoru / "test.csv"
ozet_yolu = ayrim_klasoru / "ayrim_ozeti.json"

seed = 42

uzantilar = {
    ".jpg", ".jpeg", ".png", ".webp",
    ".bmp", ".tif", ".tiff"
}


def csv_oku(dosya_yolu):
    if not dosya_yolu.is_file():
        raise SystemExit(f"Liste bulunamadı: {dosya_yolu}")

    with dosya_yolu.open(
        "r", encoding="utf-8-sig", newline=""
    ) as dosya:
        return list(csv.DictReader(dosya))


# Daha önce hazırladığımız iki listeyi oku
uygun_gorseller = csv_oku(uygun_liste_yolu)
bekletilen_gorseller = csv_oku(bekleyen_liste_yolu)

if not uygun_gorseller:
    raise SystemExit("Uygun görsel listesi boş.")

uygun_adlari = [kayit["dosya"] for kayit in uygun_gorseller]
bekleyen_adlari = [kayit["dosya"] for kayit in bekletilen_gorseller]

# Liste içinde aynı yol iki defa var mı?
if len(uygun_adlari) != len(set(uygun_adlari)):
    raise SystemExit("Uygun görsel listesinde tekrar eden dosya yolu var.")

if len(bekleyen_adlari) != len(set(bekleyen_adlari)):
    raise SystemExit("Bekletilen görsel listesinde tekrar eden dosya yolu var.")

if set(uygun_adlari) & set(bekleyen_adlari):
    raise SystemExit("Bir görsel hem uygun hem bekletilen listesinde.")

# Listelerle gerçek klasör hâlâ eşleşiyor mu?
klasordeki_dosyalar = {
    yol.relative_to(veri_klasoru).as_posix()
    for yol in veri_klasoru.rglob("*")
    if yol.is_file() and yol.suffix.lower() in uzantilar
}

listelerdeki_dosyalar = set(uygun_adlari) | set(bekleyen_adlari)

if klasordeki_dosyalar != listelerdeki_dosyalar:
    raise SystemExit(
        "Görsel klasörü ile listeler uyuşmuyor. "
        "Önce veri_kontrol.py ve veri_listesi_olustur.py dosyalarını "
        "tekrar çalıştır."
    )

# Birebir aynı dosyalar varsa aynı grupta tut
sha_gruplari = defaultdict(list)

for kayit in sorted(uygun_gorseller, key=lambda satir: satir["dosya"]):
    dosya_hash = kayit["sha256"].strip().lower()

    if len(dosya_hash) != 64:
        raise SystemExit(f"SHA-256 bilgisi geçersiz: {kayit['dosya']}")

    sha_gruplari[dosya_hash].append(kayit)

# Başlangıç sırası sabit olsun, ardından seed ile karıştır
gruplar = [sha_gruplari[anahtar] for anahtar in sorted(sha_gruplari)]
random.Random(seed).shuffle(gruplar)

toplam = len(uygun_gorseller)
train_hedefi = int(toplam * 0.80)
validation_hedefi = int(toplam * 0.10)

train = []
validation = []
test = []

for grup in gruplar:
    if len(train) < train_hedefi:
        train.extend(grup)
    elif len(validation) < validation_hedefi:
        validation.extend(grup)
    else:
        test.extend(grup)

if not train or not validation or not test:
    raise SystemExit("Bölümlerden biri boş oluştu; ayrımı kontrol et.")

# Aynı SHA değerinin iki farklı bölüme geçmediğini doğrula
bolumler = {
    "train": train,
    "validation": validation,
    "test": test
}

hash_kumeleri = {
    ad: {kayit["sha256"].strip().lower() for kayit in kayitlar}
    for ad, kayitlar in bolumler.items()
}

if (
    hash_kumeleri["train"] & hash_kumeleri["validation"]
    or hash_kumeleri["train"] & hash_kumeleri["test"]
    or hash_kumeleri["validation"] & hash_kumeleri["test"]
):
    raise SystemExit("Bölümler arasında birebir dosya tekrarı bulundu.")

# Var olan ayrımı yanlışlıkla değiştirmemek için üzerine yazma
ayrim_klasoru.mkdir(parents=True, exist_ok=True)

cikis_dosyalari = [train_yolu, validation_yolu, test_yolu, ozet_yolu]
mevcut_dosyalar = [yol for yol in cikis_dosyalari if yol.exists()]

if mevcut_dosyalar:
    print("Ayrım dosyalarından bazıları zaten var:")
    for yol in mevcut_dosyalar:
        print(" ", yol)
    raise SystemExit("Mevcut ayrımı değiştirmeden önce bana haber ver.")

alanlar = ["dosya", "genislik", "yukseklik", "sha256"]

for dosya_yolu, kayitlar in [
    (train_yolu, train),
    (validation_yolu, validation),
    (test_yolu, test)
]:
    with dosya_yolu.open(
        "x", encoding="utf-8-sig", newline=""
    ) as dosya:
        yazici = csv.DictWriter(dosya, fieldnames=alanlar)
        yazici.writeheader()

        for kayit in kayitlar:
            yazici.writerow({alan: kayit[alan] for alan in alanlar})

# Kullanılan kaynak listeyi ve ayarları kaydet
kaynak_liste_hash = hashlib.sha256(
    uygun_liste_yolu.read_bytes()
).hexdigest()

ozet = {
    "seed": seed,
    "uygun_gorsel_sayisi": toplam,
    "bekletilen_gorsel_sayisi": len(bekletilen_gorseller),
    "sha_grubu_sayisi": len(sha_gruplari),
    "gruplama": "Kontrol raporundaki birebir dosya SHA-256 değerleri",
    "uygun_liste_sha256": kaynak_liste_hash,
    "bolum_sayilari": {
        "train": len(train),
        "validation": len(validation),
        "test": len(test)
    }
}

with ozet_yolu.open("x", encoding="utf-8") as dosya:
    json.dump(ozet, dosya, ensure_ascii=False, indent=4)

print("--- VERİ AYIRMA SONUÇLARI ---")
print("Uygun görsel:", toplam)
print("Eğitim:", len(train))
print("Doğrulama:", len(validation))
print("Test:", len(test))
print("Bekletilen:", len(bekletilen_gorseller))
print("SHA grubu:", len(sha_gruplari))
print("Bölümler arasında birebir tekrar: YOK")
print("Ayrım klasörü:", ayrim_klasoru)
print("VERI_AYRIMI_TAMAM")