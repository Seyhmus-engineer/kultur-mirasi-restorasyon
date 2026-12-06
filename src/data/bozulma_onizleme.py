from pathlib import Path
import csv
import hashlib
import json

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageOps

from bozulmalar import (
    gaussian_bulaniklik,
    hareket_bulanikligi,
    gaussian_gurultu
)


proje_klasoru = Path(__file__).resolve().parents[2]

veri_klasoru = proje_klasoru / "data" / "raw" / "paintings"
train_liste_yolu = proje_klasoru / "data" / "splits" / "train.csv"
cikis_klasoru = (
    proje_klasoru / "outputs" / "images" / "bozulma_ornekleri"
)

seed = 42
parca_boyutu = 256

if not train_liste_yolu.is_file():
    raise SystemExit("train.csv bulunamadı. Veri ayrımını kontrol et.")

with train_liste_yolu.open(
    "r", encoding="utf-8-sig", newline=""
) as dosya:
    train_kayitlari = list(csv.DictReader(dosya))

if not train_kayitlari:
    raise SystemExit("Eğitim listesi boş.")

# Yalnızca eğitim listesinden bir görüntü seç
secim_uretici = np.random.default_rng(seed)
secilen_index = int(secim_uretici.integers(0, len(train_kayitlari)))
secilen_kayit = train_kayitlari[secilen_index]

gorsel_adi = secilen_kayit["dosya"]
gorsel_yolu = veri_klasoru / gorsel_adi

if not gorsel_yolu.is_file():
    raise SystemExit(f"Görsel bulunamadı: {gorsel_yolu}")

# Seçilen dosya, ayrım listesindeki dosyayla aynı mı?
ozet = hashlib.sha256()

with gorsel_yolu.open("rb") as dosya:
    for parca in iter(lambda: dosya.read(1024 * 1024), b""):
        ozet.update(parca)

if ozet.hexdigest() != secilen_kayit["sha256"].strip().lower():
    raise SystemExit(
        "Seçilen görselin içeriği ayrım listesinden sonra değişmiş."
    )

# Pillow ile oku; EXIF yön bilgisini uygula ve RGB'ye çevir
with Image.open(gorsel_yolu) as resim:
    referans_resim = ImageOps.exif_transpose(resim).convert("RGB")

genislik, yukseklik = referans_resim.size

if genislik < parca_boyutu or yukseklik < parca_boyutu:
    raise SystemExit("Seçilen görüntü 256 × 256 parça için küçük.")

x = int(secim_uretici.integers(0, genislik - parca_boyutu + 1))
y = int(secim_uretici.integers(0, yukseklik - parca_boyutu + 1))

referans_dizi = np.asarray(referans_resim)

# Önce kaynak görüntüye bulanıklık uygula
gaussian_tam = gaussian_bulaniklik(
    referans_dizi, cekirdek=9, sigma=3.0
)

hareket_tam = hareket_bulanikligi(
    referans_dizi, uzunluk=15, aci=25.0
)

# Hepsinden aynı koordinattaki 256 × 256 parçayı al
temiz = referans_dizi[
    y:y + parca_boyutu, x:x + parca_boyutu
].copy()

gaussian = gaussian_tam[
    y:y + parca_boyutu, x:x + parca_boyutu
].copy()

hareket = hareket_tam[
    y:y + parca_boyutu, x:x + parca_boyutu
].copy()

# İki örnekte aynı gürültü tohumunu kullan
gurultu = gaussian_gurultu(
    temiz,
    sigma=12.0,
    rastgele_uretici=np.random.default_rng(seed + 1)
)

birlesik = gaussian_gurultu(
    gaussian,
    sigma=12.0,
    rastgele_uretici=np.random.default_rng(seed + 1)
)

ornekler = [
    ("Referans", temiz, "temiz.png"),
    ("Gaussian", gaussian, "gaussian.png"),
    ("Hareket", hareket, "hareket.png"),
    ("Gürültü", gurultu, "gurultu.png"),
    ("Gaussian + Gürültü", birlesik, "gaussian_gurultu.png")
]

cikis_klasoru.mkdir(parents=True, exist_ok=True)

# Her örneği ayrı PNG olarak kaydet
for _, gorsel, dosya_adi in ornekler:
    Image.fromarray(gorsel).save(cikis_klasoru / dosya_adi)

bilgiler = {
    "bolum": "train",
    "kaynak_dosya": gorsel_adi,
    "kaynak_sha256": ozet.hexdigest(),
    "seed": seed,
    "parca_boyutu": parca_boyutu,
    "x": x,
    "y": y,
    "gaussian_cekirdek": 9,
    "gaussian_sigma": 3.0,
    "hareket_uzunlugu": 15,
    "hareket_acisi": 25.0,
    "gurultu_sigma": 12.0,
    "gurultu_seed": seed + 1
}

with (cikis_klasoru / "ornek_bilgileri.json").open(
    "w", encoding="utf-8"
) as dosya:
    json.dump(bilgiler, dosya, ensure_ascii=False, indent=4)

# Örnekleri yan yana göster ve karşılaştırmayı kaydet
fig, eksenler = plt.subplots(1, 5, figsize=(18, 4))

for eksen, (baslik, gorsel, _) in zip(eksenler, ornekler):
    eksen.imshow(gorsel)
    eksen.set_title(baslik)
    eksen.axis("off")

fig.suptitle(f"Eğitim örneği: {gorsel_adi}")
plt.tight_layout(rect=(0, 0, 1, 0.90))

karsilastirma_yolu = cikis_klasoru / "karsilastirma.png"
fig.savefig(karsilastirma_yolu, dpi=160)

print("--- BOZULMA ÖNİZLEMESİ ---")
print("Seçilen eğitim görseli:", gorsel_adi)
print("Parça konumu:", f"x={x}, y={y}")
print("Parça boyutu:", temiz.shape)
print("Çıktı klasörü:", cikis_klasoru)
print("BOZULMA_ONIZLEME_TAMAM")

plt.show()