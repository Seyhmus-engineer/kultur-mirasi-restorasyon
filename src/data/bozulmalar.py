import cv2
import numpy as np


def goruntu_kontrol(goruntu):
    """Görüntünün RGB ve 0–255 aralığında olduğunu kontrol eder."""
    if (
        not isinstance(goruntu, np.ndarray)
        or goruntu.ndim != 3
        or goruntu.shape[2] != 3
        or goruntu.dtype != np.uint8
    ):
        raise ValueError("Görüntü RGB ve uint8 formatında olmalı.")


def gaussian_bulaniklik(goruntu, cekirdek=9, sigma=3.0):
    """Görüntüye Gaussian bulanıklık uygular."""
    goruntu_kontrol(goruntu)

    if cekirdek < 3 or cekirdek % 2 == 0 or sigma <= 0:
        raise ValueError("Çekirdek tek sayı ve sigma pozitif olmalı.")

    return cv2.GaussianBlur(
        goruntu,
        (cekirdek, cekirdek),
        sigmaX=sigma,
        sigmaY=sigma,
        borderType=cv2.BORDER_REFLECT_101
    )


def hareket_bulanikligi(goruntu, uzunluk=15, aci=25.0):
    """Görüntüye belirli yönde hareket bulanıklığı uygular."""
    goruntu_kontrol(goruntu)

    if uzunluk < 3 or uzunluk % 2 == 0:
        raise ValueError("Hareket uzunluğu 3 veya daha büyük tek sayı olmalı.")

    cekirdek = np.zeros((uzunluk, uzunluk), dtype=np.float32)
    cekirdek[uzunluk // 2, :] = 1.0

    merkez = (uzunluk - 1) / 2
    donusum = cv2.getRotationMatrix2D(
        (merkez, merkez), aci, 1.0
    )

    cekirdek = cv2.warpAffine(
        cekirdek,
        donusum,
        (uzunluk, uzunluk),
        flags=cv2.INTER_LINEAR
    )

    toplam = cekirdek.sum()

    if toplam == 0:
        raise ValueError("Hareket bulanıklığı çekirdeği oluşturulamadı.")

    cekirdek = cekirdek / toplam

    return cv2.filter2D(
        goruntu,
        ddepth=-1,
        kernel=cekirdek,
        borderType=cv2.BORDER_REFLECT_101
    )


def gaussian_gurultu(goruntu, sigma, rastgele_uretici):
    """Görüntüye Gaussian gürültü ekler."""
    goruntu_kontrol(goruntu)

    if sigma < 0:
        raise ValueError("Gürültü sigma değeri negatif olamaz.")

    gurultu = rastgele_uretici.normal(
        loc=0.0,
        scale=sigma,
        size=goruntu.shape
    )

    sonuc = goruntu.astype(np.float32) + gurultu

    return np.clip(
        np.rint(sonuc), 0, 255
    ).astype(np.uint8)