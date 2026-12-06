import csv

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps

from src.models.nafnet import NAFNet
from tam_tablo_hareket9 import AGIRLIK, KOK, birlestir, ilk_test_gorseli, panel, puan


def hareket_cekirdekleri():
    yatay = np.zeros((9, 9), dtype=np.float32)
    yatay[4, :] = 1 / 9
    return (("yatay", yatay), ("dikey", yatay.T.copy()))


@torch.inference_mode()
def main():
    yol = ilk_test_gorseli()
    with Image.open(yol) as im:
        ref = np.array(ImageOps.exif_transpose(im).convert("RGB"))

    cihaz = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = NAFNet()
    model.load_state_dict(
        torch.load(AGIRLIK, map_location="cpu", weights_only=True),
        strict=True,
    )
    model.to(cihaz).eval()

    def tahmin(parca):
        t = torch.from_numpy(np.ascontiguousarray(parca.transpose(2, 0, 1)))
        t = t.unsqueeze(0).to(cihaz, dtype=torch.float32) / 255
        return model(t)[0].permute(1, 2, 0).cpu().numpy()

    print(f"Tablo: {yol.name} | {ref.shape[1]} × {ref.shape[0]} | Cihaz: {cihaz}")
    klasor = KOK / "outputs/images/tam_tablo_iki_yon" / yol.stem
    satirlar = []

    for yon, cekirdek in hareket_cekirdekleri():
        print(f"\n9 piksel · {yon}")
        girdi = cv2.filter2D(ref, -1, cekirdek, borderType=cv2.BORDER_REFLECT_101)
        sonuc = birlestir(girdi, tahmin)

        p0, s0 = puan(ref, girdi)
        p1, s1 = puan(ref, sonuc)
        satirlar.append((yol.name, yon, p0, p1, p1-p0, s0, s1, s1-s0))

        print(f"PSNR: {p0:.2f} → {p1:.2f} dB ({p1-p0:+.2f} dB)")
        print(f"SSIM: {s0:.4f} → {s1:.4f} ({s1-s0:+.4f})")

        hedef = klasor / yon
        hedef.mkdir(parents=True, exist_ok=True)
        Image.fromarray(girdi).save(hedef / "bulanik.png")
        Image.fromarray(sonuc).save(hedef / "nafnet.png")
        panel(hedef / "karsilastirma.png", girdi, sonuc, ref)

    tablo = KOK / "outputs/metrics/tam_tablo_iki_yon" / f"{yol.stem}.csv"
    tablo.parent.mkdir(parents=True, exist_ok=True)
    with tablo.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(("dosya", "yon", "psnr_girdi", "psnr_nafnet", "dpsnr",
                    "ssim_girdi", "ssim_nafnet", "dssim"))
        w.writerows(satirlar)

    print("\nGörseller:", klasor)
    print("Sonuç tablosu:", tablo)
    print("TAM_TABLO_IKI_YON_TAMAM")


if __name__ == "__main__":
    main()