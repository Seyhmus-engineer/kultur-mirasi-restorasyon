from pathlib import Path
import csv
import hashlib

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageOps
from skimage.metrics import structural_similarity
from src.models.nafnet import NAFNet


KOK = Path(__file__).resolve().parent
AGIRLIK = KOK / "outputs/checkpoints/ana_nafnet_hareket9_v1/best.pt"
BOY, ORTUSME = 256, 64


def ilk_test_gorseli():
    with (KOK / "data/splits/test.csv").open(encoding="utf-8-sig", newline="") as f:
        baslik = f.readline()
        f.seek(0)
        satir = next(csv.DictReader(f, delimiter=max(",;\t", key=baslik.count)), None)

    if not satir:
        raise ValueError("Test listesi boş.")

    s = {k.strip().lower(): (v or "").strip() for k, v in satir.items() if k}
    ad = next((s[k] for k in ("dosya", "dosya_adi", "dosya_yolu", "goreli_yol", "filename")
               if s.get(k)), None)
    if not ad:
        raise ValueError(f"Dosya adı sütunu bulunamadı: {list(s)}")

    p, ham = Path(ad.replace(chr(92), "/")), KOK / "data/raw"
    aday = [ham / "paintings" / p.name, ham / p, KOK / p]
    yol = next((a for a in aday if a.is_file()), None)

    if yol is None:
        es = list(ham.rglob(p.name))
        if len(es) != 1:
            raise FileNotFoundError(f"Test görseli bulunamadı veya adı tekil değil: {p.name}")
        yol = es[0]

    sha = next((s[k] for k in ("sha256", "sha_256", "sha") if s.get(k)), "")
    if sha and hashlib.sha256(yol.read_bytes()).hexdigest() != sha.lower():
        raise ValueError(f"Görsel test listesindeki dosyayla eşleşmiyor: {yol}")
    return yol


def baslangiclar(n):
    if n < BOY:
        raise ValueError(f"Test görselinin iki kenarı da en az {BOY} piksel olmalı.")
    return [*range(0, n - BOY, BOY - ORTUSME), n - BOY]


def birlestir(girdi, tahmin):
    h, w = girdi.shape[:2]
    ys, xs = baslangiclar(h), baslangiclar(w)
    toplam = np.zeros((h, w, 3), dtype=np.float32)
    agirlik = np.zeros((h, w, 1), dtype=np.float32)

    # Örtüşen bölgelerde parçanın merkezine daha fazla ağırlık ver.
    v = np.ones(BOY, dtype=np.float32)
    rampa = np.arange(1, ORTUSME + 1, dtype=np.float32) / (ORTUSME + 1)
    v[:ORTUSME], v[-ORTUSME:] = rampa, rampa[::-1]
    pencere = (v[:, None] * v[None, :])[:, :, None]

    print(f"İşlenecek parça: {len(ys) * len(xs)}")
    for y in ys:
        for x in xs:
            bolge = np.s_[y:y + BOY, x:x + BOY]
            parca = tahmin(girdi[bolge])
            if parca.shape != (BOY, BOY, 3) or not np.isfinite(parca).all():
                raise ValueError(f"Geçersiz model çıktısı: x={x}, y={y}")
            toplam[bolge] += parca * pencere
            agirlik[bolge] += pencere

    toplam /= agirlik
    np.clip(toplam, 0, 1, out=toplam)
    toplam *= 255
    return np.rint(toplam, out=toplam).astype(np.uint8)


def puan(ref, gor):
    mse = cv2.norm(ref, gor, cv2.NORM_L2SQR) / ref.size
    psnr = float("inf") if mse == 0 else 10 * np.log10(255**2 / mse)

    # Tam görsel SSIM'ini hesaplarken RAM kullanımını sınırlamak için
    # şeritleri 7x7 pencerenin gerektirdiği komşu satırlarla oku.
    h = ref.shape[0]
    toplam = 0.0
    for y in range(3, h - 3, 256):
        son = min(y + 256, h - 3)
        a, b = ref[y - 3:son + 3], gor[y - 3:son + 3]
        toplam += (son - y) * structural_similarity(
            a.astype(np.float32), b.astype(np.float32),
            data_range=255, channel_axis=-1, win_size=7
        )
    return psnr, toplam / (h - 6)


def panel(konum, girdi, sonuc, ref):
    h, w = ref.shape[:2]
    x, y = (w - BOY) // 2, (h - BOY) // 2
    fig, ax = plt.subplots(2, 3, figsize=(12, 7), constrained_layout=True)

    for j, (ad, gor) in enumerate(zip(("Bulanık", "NAFNet", "Referans"), (girdi, sonuc, ref))):
        kucuk = Image.fromarray(gor)
        kucuk.thumbnail((480, 360))
        ax[0, j].imshow(kucuk)
        ax[0, j].set_title(ad)
        ax[1, j].imshow(gor[y:y + BOY, x:x + BOY], interpolation="nearest")
        ax[1, j].set_title(f"{ad} · merkez detayı")

    for a in ax.flat:
        a.axis("off")
    fig.savefig(konum, dpi=140)
    plt.close(fig)


@torch.inference_mode()
def main():
    cihaz = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = NAFNet()
    model.load_state_dict(
        torch.load(AGIRLIK, map_location="cpu", weights_only=True),
        strict=True
    )
    model.to(cihaz).eval()
    print("Ağırlıklar yüklendi | Cihaz:",
          torch.cuda.get_device_name(0) if cihaz.type == "cuda" else "CPU")

    yol = ilk_test_gorseli()
    with Image.open(yol) as im:
        ref = np.array(ImageOps.exif_transpose(im).convert("RGB"))
    print(f"Test tablosu: {yol.name} | {ref.shape[1]} × {ref.shape[0]} piksel")

    # Bulanıklığı önce tablonun tamamına uygula; sonra parçalara ayır.
    cekirdek = np.zeros((9, 9), np.float32)
    cekirdek[4, :] = 1 / 9
    girdi = cv2.filter2D(ref, -1, cekirdek, borderType=cv2.BORDER_REFLECT_101)

    def tahmin(parca):
        t = torch.from_numpy(np.ascontiguousarray(parca.transpose(2, 0, 1)))
        t = t.unsqueeze(0).to(cihaz, dtype=torch.float32) / 255
        return model(t)[0].permute(1, 2, 0).cpu().numpy()

    sonuc = birlestir(girdi, tahmin)
    cikti = KOK / "outputs/images/tam_tablo_hareket9" / yol.stem
    cikti.mkdir(parents=True, exist_ok=True)
    Image.fromarray(girdi).save(cikti / "bulanik_yatay9.png")
    Image.fromarray(sonuc).save(cikti / "nafnet_tam_boy.png")
    panel(cikti / "karsilastirma.png", girdi, sonuc, ref)

    for ad, gor in (("Bulanık", girdi), ("NAFNet", sonuc)):
        p, s = puan(ref, gor)
        print(f"{ad:7} | PSNR: {p:.2f} dB | SSIM: {s:.4f}")

    print("Çıktı klasörü:", cikti)
    print("TAM_TABLO_RESTORASYONU_TAMAM")


if __name__ == "__main__":
    main()