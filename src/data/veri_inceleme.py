from pathlib import Path
import random

import matplotlib.pyplot as plt
from PIL import Image, ImageOps


# Projenin ana klasörünü ve tablo klasörünü bul
proje_klasoru = Path(__file__).resolve().parents[2]
veri_klasoru = proje_klasoru / "data" / "raw" / "paintings"

uzantilar = {
    ".jpg", ".jpeg", ".png", ".webp",
    ".bmp", ".tif", ".tiff"
}

# Alt klasörler varsa onların içini de tara
gorseller = sorted(
    yol for yol in veri_klasoru.rglob("*")
    if yol.is_file() and yol.suffix.lower() in uzantilar
)

print("Bulunan toplam görsel:", len(gorseller))

if not gorseller:
    print("Görsel bulunamadı. paintings klasörünü kontrol et.")
    raise SystemExit

# Tekrar çalıştırıldığında aynı 12 örneği göster
ornekler = random.Random(42).sample(
    gorseller, min(12, len(gorseller))
)

fig, eksenler = plt.subplots(3, 4, figsize=(14, 10))

for eksen in eksenler.flat:
    eksen.axis("off")

for sira, (eksen, yol) in enumerate(
    zip(eksenler.flat, ornekler), start=1
):
    print(f"{sira}: {yol.relative_to(veri_klasoru)}")

    try:
        with Image.open(yol) as resim:
            gorsel = ImageOps.exif_transpose(resim).convert("RGB")

            # Sadece ekranda gösterilecek kopyayı küçült
            gorsel.thumbnail((600, 600))
            eksen.imshow(gorsel)

    except (OSError, ValueError) as hata:
        print("Açılamadı:", hata)
        eksen.text(
            0.5, 0.5, "Açılamadı",
            ha="center", va="center"
        )

    eksen.set_title(f"{sira}: {yol.name[:22]}", fontsize=8)

fig.suptitle("Veri setinden 12 örnek", fontsize=16)
plt.tight_layout()
plt.show()