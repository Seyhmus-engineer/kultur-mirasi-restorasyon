from pathlib import Path
import csv
import hashlib
import random

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset

if __package__:
    from .bozulmalar import (
        gaussian_bulaniklik,
        hareket_bulanikligi,
        gaussian_gurultu
    )
else:
    from bozulmalar import (
        gaussian_bulaniklik,
        hareket_bulanikligi,
        gaussian_gurultu
    )


class KulturMirasiDataset(Dataset):
    TEKIL_BOZULMALAR = (
        "gaussian",
        "hareket",
        "gurultu",
        "gaussian_gurultu",
        "hareket_gurultu"
    )

    def __init__(
        self,
        bolum,
        parca_boyutu=256,
        seed=42,
        bozulma_turu="gaussian"
    ):
        if bolum not in ("train", "validation", "test"):
            raise ValueError(
                "Bölüm train, validation veya test olmalı."
            )

        if bozulma_turu not in self.TEKIL_BOZULMALAR + ("karma",):
            raise ValueError(f"Geçersiz bozulma türü: {bozulma_turu}")

        if parca_boyutu <= 0:
            raise ValueError("Parça boyutu pozitif olmalı.")

        self.proje_klasoru = Path(__file__).resolve().parents[2]

        self.veri_klasoru = (
            self.proje_klasoru / "data" / "raw" / "paintings"
        )

        self.liste_yolu = (
            self.proje_klasoru / "data" / "splits" / f"{bolum}.csv"
        )

        self.bolum = bolum
        self.parca_boyutu = parca_boyutu
        self.seed = seed
        self.bozulma_turu = bozulma_turu
        self.epoch = 0

        if not self.liste_yolu.is_file():
            raise FileNotFoundError(
                f"Veri listesi bulunamadı: {self.liste_yolu}"
            )

        with self.liste_yolu.open(
            "r", encoding="utf-8-sig", newline=""
        ) as dosya:
            self.kayitlar = list(csv.DictReader(dosya))

        if not self.kayitlar:
            raise ValueError(f"{bolum} listesi boş.")

    def __len__(self):
        return len(self.kayitlar)

    def set_epoch(self, epoch):
        """Eğitim örneklerinin epoch'a göre değişmesini sağlar."""
        self.epoch = int(epoch)

    def _tohum(self, kayit, amac=""):
        # Doğrulama ve test epoch değişse bile sabit kalır.
        etkili_epoch = self.epoch if self.bolum == "train" else 0

        bilgi = (
            f"{self.seed}|{self.bolum}|{etkili_epoch}|"
            f"{kayit['dosya']}|{kayit['sha256']}"
        )

        # Parça seçimi ve bozulma seçimi için ayrı tohumlar
        if amac:
            bilgi += f"|{amac}"

        ozet = hashlib.sha256(bilgi.encode("utf-8")).digest()
        return int.from_bytes(ozet[:8], byteorder="big")

    @staticmethod
    def _tensor_yap(goruntu):
        # H × W × C → C × H × W ve 0–255 → 0–1
        dizi = np.transpose(goruntu, (2, 0, 1)).copy()
        return torch.from_numpy(dizi).float().div_(255.0)

    def __getitem__(self, index):
        kayit = self.kayitlar[index]
        gorsel_yolu = self.veri_klasoru / kayit["dosya"]

        if not gorsel_yolu.is_file():
            raise FileNotFoundError(
                f"Görsel bulunamadı: {gorsel_yolu}"
            )

        with Image.open(gorsel_yolu) as resim:
            referans = ImageOps.exif_transpose(resim).convert("RGB")

        genislik, yukseklik = referans.size
        boyut = self.parca_boyutu

        if genislik < boyut or yukseklik < boyut:
            raise ValueError(
                f"Görsel {boyut} × {boyut} için küçük: "
                f"{kayit['dosya']}"
            )

        # Bozulma türünden bağımsız olarak aynı parçayı seç
        parca_uretici = random.Random(self._tohum(kayit))

        x = parca_uretici.randint(0, genislik - boyut)
        y = parca_uretici.randint(0, yukseklik - boyut)

        kaynak = np.asarray(referans)
        hedef = kaynak[y:y + boyut, x:x + boyut]

        ayar_uretici = random.Random(
            self._tohum(kayit, "bozulma_ayarlari")
        )

        karma_mi = self.bozulma_turu == "karma"

        if karma_mi:
            secilen_tur = ayar_uretici.choice(self.TEKIL_BOZULMALAR)
        else:
            secilen_tur = self.bozulma_turu

        gaussian_sigma = 0.0
        hareket_uzunlugu = 0
        hareket_acisi = 0.0
        gurultu_sigma = 0.0

        if secilen_tur in ("gaussian", "gaussian_gurultu"):
            gaussian_sigma = (
                ayar_uretici.choice((1.0, 2.0, 3.0))
                if karma_mi else 3.0
            )

            bozuk_tam = gaussian_bulaniklik(
                kaynak,
                cekirdek=9,
                sigma=gaussian_sigma
            )

        elif secilen_tur in ("hareket", "hareket_gurultu"):
            hareket_uzunlugu = (
                ayar_uretici.choice((7, 11, 15))
                if karma_mi else 15
            )

            hareket_acisi = (
                ayar_uretici.choice((0.0, 45.0, 90.0, 135.0))
                if karma_mi else 25.0
            )

            bozuk_tam = hareket_bulanikligi(
                kaynak,
                uzunluk=hareket_uzunlugu,
                aci=hareket_acisi
            )

        else:
            # Yalnızca gürültü uygulanacaksa kaynakla başla
            bozuk_tam = kaynak

        girdi = bozuk_tam[y:y + boyut, x:x + boyut].copy()

        if secilen_tur in (
            "gurultu",
            "gaussian_gurultu",
            "hareket_gurultu"
        ):
            gurultu_sigma = (
                ayar_uretici.choice((5.0, 10.0, 15.0))
                if karma_mi else 12.0
            )

            gurultu_uretici = np.random.default_rng(
                self._tohum(kayit, "gurultu")
            )

            girdi = gaussian_gurultu(
                girdi,
                sigma=gurultu_sigma,
                rastgele_uretici=gurultu_uretici
            )

        return {
            "girdi": self._tensor_yap(girdi),
            "hedef": self._tensor_yap(hedef),
            "dosya": kayit["dosya"],
            "x": x,
            "y": y,
            "bozulma": secilen_tur,
            "gaussian_sigma": gaussian_sigma,
            "hareket_uzunlugu": hareket_uzunlugu,
            "hareket_acisi": hareket_acisi,
            "gurultu_sigma": gurultu_sigma
        }