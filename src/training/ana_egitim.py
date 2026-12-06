import argparse
import csv
import hashlib
import math
import os
import random
import sys
import time
import uuid
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset


PROJE_KOKU = Path(__file__).resolve().parents[2]

if str(PROJE_KOKU) not in sys.path:
    sys.path.insert(0, str(PROJE_KOKU))

from src.data.veri_kumesi import KulturMirasiDataset
from src.models.unet import UNet
from src.models.nafnet import NAFNet
from src.training.egitim_islemleri import egitim_turu, dogrulama_turu
from src.training.kayip_fonksiyonu import MSESSIMKaybi
from src.training.kayit_yonetimi import (
    ayarlari_yukle,
    ayrim_imzalarini_hesapla,
    dosya_sha256,
    kayit_kaydet,
    kayit_yukle,
)


def ornek_sec(veri, sayi, seed):
    if sayi > len(veri):
        raise ValueError(
            f"İstenen örnek sayısı {sayi}, "
            f"mevcut örnek sayısı {len(veri)}."
        )

    indisler = random.Random(seed).sample(range(len(veri)), sayi)
    return Subset(veri, indisler)


def secim_imzasi(indisler):
    metin = ",".join(str(indis) for indis in indisler)
    return hashlib.sha256(metin.encode("utf-8")).hexdigest()


def deney_imzalari(ayarlar, egitim_alt, dogrulama_alt):
    imzalar = ayrim_imzalarini_hesapla()
    imzalar["train_secimi"] = secim_imzasi(egitim_alt.indices)
    imzalar["validation_secimi"] = secim_imzasi(dogrulama_alt.indices)

    model_dosyasi = (
        "src/models/unet.py"
        if ayarlar["model"] == "unet"
        else "src/models/nafnet.py"
    )

    kod_dosyalari = (
        "src/data/veri_kumesi.py",
        "src/data/bozulmalar.py",
        model_dosyasi,
        "src/training/kayip_fonksiyonu.py",
        "src/training/egitim_islemleri.py",
        "src/evaluation/goruntu_metrikleri.py",
        "src/training/kayit_yonetimi.py",
        "src/training/ana_egitim.py",
    )

    for dosya in kod_dosyalari:
        imzalar["kod:" + dosya] = dosya_sha256(PROJE_KOKU / dosya)

    return imzalar


def metrikleri_yaz(yol, gecmis):
    alanlar = (
        "epoch",
        "egitim_kaybi",
        "dogrulama_kaybi",
        "model_psnr",
        "model_ssim",
        "girdi_psnr",
        "girdi_ssim",
        "aralik_disi_yuzde",
        "sure_saniye",
    )

    gecici_yol = yol.with_name(
        f".{yol.name}.{uuid.uuid4().hex}.tmp"
    )

    try:
        with gecici_yol.open("w", encoding="utf-8", newline="") as dosya:
            yazici = csv.DictWriter(dosya, fieldnames=alanlar)
            yazici.writeheader()
            yazici.writerows(gecmis)

        os.replace(gecici_yol, yol)
    finally:
        gecici_yol.unlink(missing_ok=True)


def hazirlik_kontrolu(
    model,
    kayip_fonksiyonu,
    egitim_alt,
    dogrulama_alt,
    cihaz,
):
    # Tek örnekle bağlantıyı kontrol eder; ağırlık güncellemez.
    egitim_alt.dataset.set_epoch(0)
    egitim_ornegi = egitim_alt[0]
    dogrulama_ornegi = dogrulama_alt[0]

    for ornek in (egitim_ornegi, dogrulama_ornegi):
        if tuple(ornek["girdi"].shape) != (3, 256, 256):
            raise ValueError("Girdi örneği 3 x 256 x 256 olmalı.")

        if tuple(ornek["hedef"].shape) != (3, 256, 256):
            raise ValueError("Hedef örneği 3 x 256 x 256 olmalı.")

    model.eval()

    with torch.no_grad():
        girdi = egitim_ornegi["girdi"].unsqueeze(0).to(cihaz)
        hedef = egitim_ornegi["hedef"].unsqueeze(0).to(cihaz)

        cikti = model(girdi)
        kayip = kayip_fonksiyonu(cikti, hedef)

    if cikti.shape != hedef.shape or not torch.isfinite(kayip).item():
        raise ValueError("Model veya kayıp kontrolü başarısız.")

    print("Örnek eğitim dosyası:", egitim_ornegi["dosya"])
    print("Örnek doğrulama dosyası:", dogrulama_ornegi["dosya"])
    print("Girdi / hedef / çıktı:", girdi.shape, hedef.shape, cikti.shape)
    print("Eğitim yapılmadı; kayıt dosyası oluşturulmadı.")
    print("ANA_EGITIM_HAZIRLIK_TAMAM")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--ayar",
        type=Path,
        default=PROJE_KOKU / "configs" / "ilk_deney.yaml",
    )
    parser.add_argument("--egit", action="store_true")
    parser.add_argument("--epoch", type=int, default=None)
    parser.add_argument("--devam", type=Path, default=None)

    parser.add_argument(
        "--kayit-koku",
        type=Path,
        default=PROJE_KOKU / "outputs" / "checkpoints",
    )

    secenek = parser.parse_args()
    ayarlar = ayarlari_yukle(secenek.ayar)

    if secenek.epoch is not None:
        if secenek.epoch < 1:
            raise ValueError("Epoch sayısı en az 1 olmalı.")

        ayarlar["epoch_sayisi"] = secenek.epoch

    seed = ayarlar["seed"]

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    cihaz = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    if secenek.egit and cihaz.type != "cuda":
        raise RuntimeError("Eğitim için CUDA GPU bulunamadı.")

    egitim_verisi = KulturMirasiDataset(
        bolum="train",
        parca_boyutu=256,
        seed=seed,
        bozulma_turu=ayarlar["bozulma_turu"],
    )

    dogrulama_verisi = KulturMirasiDataset(
        bolum="validation",
        parca_boyutu=256,
        seed=seed,
        bozulma_turu=ayarlar["bozulma_turu"],
    )

    egitim_alt = ornek_sec(
        egitim_verisi,
        ayarlar["egitim_ornek_sayisi"],
        seed,
    )

    dogrulama_alt = ornek_sec(
        dogrulama_verisi,
        ayarlar["dogrulama_ornek_sayisi"],
        seed + 1,
    )

    imzalar = deney_imzalari(
        ayarlar,
        egitim_alt,
        dogrulama_alt,
    )

    model_sinifi = UNet if ayarlar["model"] == "unet" else NAFNet
    model = model_sinifi().to(cihaz)

    kayip_fonksiyonu = MSESSIMKaybi(
        mse_agirligi=ayarlar["mse_agirligi"],
        ssim_agirligi=ayarlar["ssim_agirligi"],
    ).to(cihaz)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=ayarlar["ogrenme_orani"],
    )

    baslangic_epoch = 0
    en_iyi_kayip = float("inf")
    gecmis = []
    kayit_klasoru = None

    if secenek.devam is not None:
        devam_yolu = secenek.devam.expanduser().resolve()

        if devam_yolu.name != "son.pt":
            raise ValueError("Devam etmek için son.pt dosyasını seç.")

        try:
            durum = kayit_yukle(
                devam_yolu,
                model,
                optimizer,
                ayarlar,
                imzalar,
            )
        except ValueError as hata:
            if "veri ayrımı imzaları" in str(hata):
                raise ValueError(
                    "Ayrım CSV dosyaları, seçilen örnekler veya proje "
                    "kodu kayıttan sonra değişmiş."
                ) from hata
            raise

        baslangic_epoch = durum["tamamlanan_epoch"]
        en_iyi_kayip = durum["en_iyi_kayip"]
        gecmis = durum["gecmis"]
        kayit_klasoru = devam_yolu.parent

        if len(gecmis) != baslangic_epoch or any(
            satir.get("epoch") != sira + 1
            for sira, satir in enumerate(gecmis)
        ):
            raise ValueError(
                "Kayıt geçmişi ve epoch bilgisi uyuşmuyor."
            )

    print("--- ANA EĞİTİM AYARLARI ---")
    print("Cihaz:", cihaz)
    print("Model:", ayarlar["model"])
    print("Bozulma:", ayarlar["bozulma_turu"])
    print("Eğitim örneği:", len(egitim_alt), "/", len(egitim_verisi))
    print(
        "Doğrulama örneği:",
        len(dogrulama_alt),
        "/",
        len(dogrulama_verisi),
    )
    print(
        "Epoch / grup:",
        ayarlar["epoch_sayisi"],
        "/",
        ayarlar["batch_size"],
    )
    print("Başlangıçta tamamlanan epoch:", baslangic_epoch)

    # Parametresiz çalıştırmada yalnızca hazırlık kontrolü yapılır.
    if not secenek.egit:
        hazirlik_kontrolu(
            model,
            kayip_fonksiyonu,
            egitim_alt,
            dogrulama_alt,
            cihaz,
        )
        return

    if baslangic_epoch >= ayarlar["epoch_sayisi"]:
        print("İstenen epoch sayısı zaten tamamlanmış.")
        return

    if kayit_klasoru is None:
        zaman = datetime.now().strftime("%Y%m%d_%H%M%S")
        kimlik = uuid.uuid4().hex[:8]

        ad = (
            f"{ayarlar['model']}_{ayarlar['bozulma_turu']}_"
            f"{zaman}_{kimlik}"
        )

        kayit_klasoru = secenek.kayit_koku.expanduser().resolve() / ad
        kayit_klasoru.mkdir(parents=True, exist_ok=False)

    print("Kayıt klasörü:", kayit_klasoru, flush=True)

    if gecmis:
        metrikleri_yaz(kayit_klasoru / "metrikler.csv", gecmis)

    dogrulama_yukleyici = DataLoader(
        dogrulama_alt,
        batch_size=ayarlar["batch_size"],
        shuffle=False,
        num_workers=0,
    )

    for epoch in range(baslangic_epoch, ayarlar["epoch_sayisi"]):
        baslangic = time.perf_counter()

        # Aynı seed ve epoch, aynı karıştırma sırasını üretir.
        sira_uretici = torch.Generator().manual_seed(seed + epoch)

        egitim_yukleyici = DataLoader(
            egitim_alt,
            batch_size=ayarlar["batch_size"],
            shuffle=True,
            num_workers=0,
            generator=sira_uretici,
        )

        egitim_kaybi = egitim_turu(
            model,
            egitim_yukleyici,
            kayip_fonksiyonu,
            optimizer,
            cihaz,
            epoch,
        )

        dogrulama = dogrulama_turu(
            model,
            dogrulama_yukleyici,
            kayip_fonksiyonu,
            cihaz,
        )

        if (
            not math.isfinite(egitim_kaybi)
            or not math.isfinite(dogrulama["kayip"])
        ):
            raise ValueError("Epoch sonunda geçersiz kayıp oluştu.")

        satir = {
            "epoch": epoch + 1,
            "egitim_kaybi": egitim_kaybi,
            "dogrulama_kaybi": dogrulama["kayip"],
            "model_psnr": dogrulama["model_psnr"],
            "model_ssim": dogrulama["model_ssim"],
            "girdi_psnr": dogrulama["girdi_psnr"],
            "girdi_ssim": dogrulama["girdi_ssim"],
            "aralik_disi_yuzde": dogrulama["aralik_disi_yuzde"],
            "sure_saniye": round(time.perf_counter() - baslangic, 2),
        }

        gecmis.append(satir)

        yeni_en_iyi = dogrulama["kayip"] < en_iyi_kayip

        if yeni_en_iyi:
            en_iyi_kayip = dogrulama["kayip"]

            kayit_kaydet(
                kayit_klasoru / "en_iyi.pt",
                model,
                optimizer,
                epoch + 1,
                en_iyi_kayip,
                ayarlar,
                imzalar,
                gecmis,
            )

        kayit_kaydet(
            kayit_klasoru / "son.pt",
            model,
            optimizer,
            epoch + 1,
            en_iyi_kayip,
            ayarlar,
            imzalar,
            gecmis,
        )

        metrikleri_yaz(
            kayit_klasoru / "metrikler.csv",
            gecmis,
        )

        print(
            f"Epoch {epoch + 1}/{ayarlar['epoch_sayisi']} | "
            f"eğitim kaybı={egitim_kaybi:.5f} | "
            f"doğrulama kaybı={dogrulama['kayip']:.5f} | "
            f"model PSNR={dogrulama['model_psnr']:.3f} | "
            f"girdi PSNR={dogrulama['girdi_psnr']:.3f} | "
            f"model SSIM={dogrulama['model_ssim']:.4f} | "
            f"girdi SSIM={dogrulama['girdi_ssim']:.4f} | "
            f"aralık dışı=%{dogrulama['aralik_disi_yuzde']:.2f} | "
            f"süre={satir['sure_saniye']} sn",
            flush=True,
        )

    print("EĞİTİM TAMAMLANDI")
    print("Son kayıt:", kayit_klasoru / "son.pt")
    print("En iyi kayıt:", kayit_klasoru / "en_iyi.pt")
    print("Metrikler:", kayit_klasoru / "metrikler.csv")


if __name__ == "__main__":
    main()