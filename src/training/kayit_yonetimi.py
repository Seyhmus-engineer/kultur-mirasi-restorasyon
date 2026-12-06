import hashlib
import math
import os
import random
import tempfile
import uuid
from pathlib import Path

import numpy as np
import torch
import yaml


PROJE_KOKU = Path(__file__).resolve().parents[2]


def ayarlari_yukle(yol):
    with Path(yol).open("r", encoding="utf-8") as dosya:
        ayarlar = yaml.safe_load(dosya)

    gerekenler = {
        "model", "bozulma_turu", "optimizer", "seed",
        "epoch_sayisi", "batch_size", "ogrenme_orani",
        "egitim_ornek_sayisi", "dogrulama_ornek_sayisi",
        "mse_agirligi", "ssim_agirligi",
    }

    if not isinstance(ayarlar, dict) or set(ayarlar) != gerekenler:
        raise ValueError("Ayar dosyasındaki alanları kontrol et.")

    if ayarlar["model"] not in ("unet", "nafnet"):
        raise ValueError("Model unet veya nafnet olmalı.")

    bozulmalar = (
        "gaussian", "hareket", "gurultu",
        "gaussian_gurultu", "hareket_gurultu", "karma",
    )
    if ayarlar["bozulma_turu"] not in bozulmalar:
        raise ValueError("Geçersiz bozulma türü.")

    if ayarlar["optimizer"] != "adam":
        raise ValueError("Bu sürümde optimizer adam olmalı.")

    seed = ayarlar["seed"]
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError(
            "Seed 0 ile 2**32 - 1 arasında bir tam sayı olmalı."
        )

    sayi_alanlari = (
        "epoch_sayisi", "batch_size",
        "egitim_ornek_sayisi", "dogrulama_ornek_sayisi",
    )
    for alan in sayi_alanlari:
        if type(ayarlar[alan]) is not int or ayarlar[alan] <= 0:
            raise ValueError(f"{alan} pozitif bir tam sayı olmalı.")

    for alan in ("ogrenme_orani", "mse_agirligi", "ssim_agirligi"):
        deger = ayarlar[alan]
        if type(deger) not in (int, float) or not math.isfinite(deger):
            raise ValueError(f"{alan} geçerli bir sayı olmalı.")

    if ayarlar["ogrenme_orani"] <= 0:
        raise ValueError("Öğrenme oranı pozitif olmalı.")

    if ayarlar["mse_agirligi"] < 0 or ayarlar["ssim_agirligi"] < 0:
        raise ValueError("Kayıp ağırlıkları negatif olamaz.")

    if ayarlar["mse_agirligi"] + ayarlar["ssim_agirligi"] == 0:
        raise ValueError("Kayıp ağırlıkları aynı anda sıfır olamaz.")

    return ayarlar


def dosya_sha256(yol):
    ozet = hashlib.sha256()

    with Path(yol).open("rb") as dosya:
        for parca in iter(lambda: dosya.read(1024 * 1024), b""):
            ozet.update(parca)

    return ozet.hexdigest()


def ayrim_imzalarini_hesapla():
    klasor = PROJE_KOKU / "data" / "splits"
    return {
        "train": dosya_sha256(klasor / "train.csv"),
        "validation": dosya_sha256(klasor / "validation.csv"),
    }


def numpy_durumunu_al():
    isim, anahtarlar, konum, gauss_var, gauss_degeri = np.random.get_state()
    return {
        "isim": isim,
        "anahtarlar": anahtarlar.tolist(),
        "konum": int(konum),
        "gauss_var": int(gauss_var),
        "gauss_degeri": float(gauss_degeri),
    }


def numpy_durumunu_yukle(durum):
    np.random.set_state((
        durum["isim"],
        np.asarray(durum["anahtarlar"], dtype=np.uint32),
        durum["konum"],
        durum["gauss_var"],
        durum["gauss_degeri"],
    ))


def kayit_kaydet(
    yol, model, optimizer, tamamlanan_epoch, en_iyi_kayip,
    ayarlar, veri_imzalari, gecmis,
):
    yol = Path(yol)
    yol.parent.mkdir(parents=True, exist_ok=True)

    cihaz = next(model.parameters()).device
    cuda_rng = None

    if cihaz.type == "cuda":
        cuda_rng = torch.cuda.get_rng_state(cihaz)

    kayit = {
        "format_surum": 1,
        "tamamlanan_epoch": int(tamamlanan_epoch),
        "en_iyi_kayip": float(en_iyi_kayip),
        "ayarlar": dict(ayarlar),
        "veri_imzalari": dict(veri_imzalari),
        "gecmis": list(gecmis),
        "model_durumu": model.state_dict(),
        "optimizer_durumu": optimizer.state_dict(),
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": cuda_rng,
        "python_rng": random.getstate(),
        "numpy_rng": numpy_durumunu_al(),
        "torch_surum": str(torch.__version__),
        "numpy_surum": str(np.__version__),
    }

    gecici_yol = yol.with_name(f".{yol.name}.{uuid.uuid4().hex}.tmp")

    try:
        torch.save(kayit, gecici_yol)
        os.replace(gecici_yol, yol)
    finally:
        gecici_yol.unlink(missing_ok=True)


def kayit_yukle(yol, model, optimizer, ayarlar, veri_imzalari):
    kayit = torch.load(
        Path(yol),
        map_location="cpu",
        weights_only=True,
    )

    if kayit.get("format_surum") != 1:
        raise ValueError("Desteklenmeyen kayıt biçimi.")

    eski_ayarlar = dict(kayit["ayarlar"])
    yeni_ayarlar = dict(ayarlar)

    # Toplam epoch sayısı devam ederken artırılabilir.
    eski_ayarlar.pop("epoch_sayisi")
    yeni_ayarlar.pop("epoch_sayisi")

    if eski_ayarlar != yeni_ayarlar:
        raise ValueError(
            "Kayıttaki deney ayarları mevcut ayarlarla uyuşmuyor."
        )

    if kayit["veri_imzalari"] != veri_imzalari:
        raise ValueError("Kayıttaki veri ayrımı imzaları uyuşmuyor.")

    if ayarlar["epoch_sayisi"] < kayit["tamamlanan_epoch"]:
        raise ValueError(
            "Epoch sayısı tamamlanan tur sayısından küçük."
        )

    model.load_state_dict(kayit["model_durumu"])
    optimizer.load_state_dict(kayit["optimizer_durumu"])

    torch.set_rng_state(kayit["torch_rng"])
    random.setstate(kayit["python_rng"])
    numpy_durumunu_yukle(kayit["numpy_rng"])

    cihaz = next(model.parameters()).device
    if cihaz.type == "cuda" and kayit["cuda_rng"] is not None:
        torch.cuda.set_rng_state(kayit["cuda_rng"], cihaz)

    return {
        "tamamlanan_epoch": kayit["tamamlanan_epoch"],
        "en_iyi_kayip": kayit["en_iyi_kayip"],
        "gecmis": kayit["gecmis"],
    }


def main():
    ayarlar = ayarlari_yukle(
        PROJE_KOKU / "configs" / "ilk_deney.yaml"
    )
    imzalar = ayrim_imzalarini_hesapla()

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    # Gerçek görüntü modelleri kullanılmaz.
    model = torch.nn.Linear(2, 1)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=ayarlar["ogrenme_orani"]
    )

    # Kaydedilip geri yüklenecek yapay Adam durumu.
    # optimizer.step() çağrılmadığı için eğitim yapılmaz.
    parametre = model.weight
    optimizer.state[parametre]["step"] = torch.tensor(3.0)
    optimizer.state[parametre]["exp_avg"] = torch.full_like(parametre, 0.2)
    optimizer.state[parametre]["exp_avg_sq"] = torch.full_like(parametre, 0.4)

    gecmis = [
        {"epoch": 1, "kayip": 0.3},
        {"epoch": 2, "kayip": 0.25},
    ]

    with tempfile.TemporaryDirectory(prefix="kayit_kontrol_") as klasor:
        yol = Path(klasor) / "deneme.pt"

        kayit_kaydet(
            yol, model, optimizer, 2, 0.25,
            ayarlar, imzalar, gecmis,
        )

        beklenen_torch = torch.rand(3)
        beklenen_python = random.random()
        beklenen_numpy = np.random.random()

        yeni_model = torch.nn.Linear(2, 1)
        yeni_optimizer = torch.optim.Adam(
            yeni_model.parameters(), lr=ayarlar["ogrenme_orani"]
        )

        durum = kayit_yukle(
            yol, yeni_model, yeni_optimizer, ayarlar, imzalar
        )

        for eski, yeni in zip(model.parameters(), yeni_model.parameters()):
            if not torch.equal(eski, yeni):
                raise ValueError("Model ağırlıkları aynı yüklenmedi.")

        yeni_durum = yeni_optimizer.state[yeni_model.weight]

        if yeni_durum["step"].item() != 3.0:
            raise ValueError("Optimizer adımı doğru yüklenmedi.")

        if not torch.equal(
            yeni_durum["exp_avg"], optimizer.state[parametre]["exp_avg"]
        ):
            raise ValueError("Optimizer durumu doğru yüklenmedi.")

        if not torch.equal(torch.rand(3), beklenen_torch):
            raise ValueError("PyTorch rastgele durumu doğru yüklenmedi.")

        if random.random() != beklenen_python:
            raise ValueError("Python rastgele durumu doğru yüklenmedi.")

        if np.random.random() != beklenen_numpy:
            raise ValueError("NumPy rastgele durumu doğru yüklenmedi.")

        degisik_ayar = dict(ayarlar)
        degisik_ayar["seed"] += 1

        try:
            kayit_yukle(
                yol, yeni_model, yeni_optimizer, degisik_ayar, imzalar
            )
        except ValueError:
            pass
        else:
            raise ValueError("Farklı ayarlarla yükleme engellenmedi.")

    print("--- AYAR VE KAYIT KONTROLÜ ---")
    print("Model:", ayarlar["model"])
    print("Bozulma:", ayarlar["bozulma_turu"])
    print("Pilot eğitim örneği:", ayarlar["egitim_ornek_sayisi"])
    print("Pilot doğrulama örneği:", ayarlar["dogrulama_ornek_sayisi"])
    print(
        "Epoch / grup:",
        ayarlar["epoch_sayisi"], "/", ayarlar["batch_size"],
    )
    print("Yüklenen tamamlanmış epoch:", durum["tamamlanan_epoch"])
    print("Model ve optimizer kaydı: BAŞARILI")
    print("Rastgele durumların geri yüklenmesi: BAŞARILI")
    print("Farklı ayar kontrolü: BAŞARILI")
    print("Gerçek model eğitilmedi; geçici kayıt silindi.")
    print("AYAR_KAYIT_KONTROL_TAMAM")


if __name__ == "__main__":
    main()