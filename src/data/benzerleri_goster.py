from pathlib import Path
import csv

import matplotlib.pyplot as plt
from PIL import Image, ImageOps


proje_klasoru = Path(__file__).resolve().parents[2]
veri_klasoru = proje_klasoru / "data" / "raw" / "paintings"

rapor_yolu = (
    proje_klasoru / "outputs" / "metrics" / "benzer_gorsel_adaylari.csv"
)

cikis_klasoru = (
    proje_klasoru / "outputs" / "images" / "benzerlik_inceleme"
)

if not rapor_yolu.is_file():
    raise SystemExit(f"Benzerlik raporu bulunamadı: {rapor_yolu}")

with rapor_yolu.open("r", encoding="utf-8-sig", newline="") as rapor:
    adaylar = list(csv.DictReader(rapor))

if not adaylar:
    raise SystemExit("Benzerlik raporunda gösterilecek aday bulunamadı.")

cikis_klasoru.mkdir(parents=True, exist_ok=True)

sayfada_cift_sayisi = 4
sayfa_sayisi = (
    len(adaylar) + sayfada_cift_sayisi - 1
) // sayfada_cift_sayisi

for sayfa in range(sayfa_sayisi):
    baslangic = sayfa * sayfada_cift_sayisi
    sayfa_adaylari = adaylar[
        baslangic:baslangic + sayfada_cift_sayisi
    ]

    fig, eksenler = plt.subplots(4, 2, figsize=(14, 16))

    for eksen in eksenler.flat:
        eksen.axis("off")

    for satir, aday in enumerate(sayfa_adaylari):
        cift_numarasi = baslangic + satir + 1
        mesafe = aday["phash_mesafesi"]

        for sutun, alan in enumerate(("dosya_1", "dosya_2")):
            dosya_adi = aday[alan]
            gorsel_yolu = veri_klasoru / dosya_adi
            eksen = eksenler[satir, sutun]

            try:
                with Image.open(gorsel_yolu) as resim:
                    gorsel = ImageOps.exif_transpose(resim).convert("RGB")

                    # Yalnızca inceleme sayfasındaki kopyayı küçült
                    gorsel.thumbnail((1000, 1000))
                    eksen.imshow(gorsel)

            except (OSError, ValueError, Image.DecompressionBombError) as hata:
                print(f"Görsel açılamadı: {dosya_adi} - {hata}")
                eksen.text(
                    0.5, 0.5, "Görsel açılamadı",
                    ha="center", va="center"
                )

            eksen.set_title(
                f"Çift {cift_numarasi}: {dosya_adi}\n"
                f"pHash mesafesi: {mesafe}",
                fontsize=10
            )

    fig.suptitle(
        f"Benzer görsel adayları - Sayfa {sayfa + 1}/{sayfa_sayisi}",
        fontsize=16
    )

    plt.tight_layout(rect=(0, 0, 1, 0.97))

    cikis_yolu = cikis_klasoru / f"benzerlik_sayfa_{sayfa + 1:02d}.png"
    fig.savefig(cikis_yolu, dpi=150)
    plt.close(fig)

    print("Oluşturuldu:", cikis_yolu)

print("\nGORSEL_KONTROL_SAYFALARI_HAZIR")