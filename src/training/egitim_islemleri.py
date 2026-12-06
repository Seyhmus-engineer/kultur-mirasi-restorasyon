import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset
from tqdm.auto import tqdm


# Proje ana klasörünü Python'un arama yoluna ekle.
proje_koku = Path(__file__).resolve().parents[2]

if str(proje_koku) not in sys.path:
    sys.path.insert(0, str(proje_koku))

from src.data.veri_kumesi import KulturMirasiDataset
from src.evaluation.goruntu_metrikleri import metrikleri_hesapla
from src.models.unet import UNet
from src.models.nafnet import NAFNet
from src.training.kayip_fonksiyonu import MSESSIMKaybi


def egitim_turu(
    model,
    yukleyici,
    kayip_fonksiyonu,
    optimizer,
    cihaz,
    epoch,
):
    """
    Bir eğitim turu gerçekleştirir.

    epoch sıfırdan başlar: ilk tur için 0 gönderilir.
    """

    if epoch < 0:
        raise ValueError("Epoch sıfır veya daha büyük olmalı.")

    # Mevcut veri kümesindeki epoch bilgisinin doğru kullanılabilmesi için.
    if yukleyici.num_workers != 0:
        raise ValueError("Bu sürümde num_workers=0 kullanılmalı.")

    # Pilot deneyde Subset kullanılırsa ana veri kümesine ulaş.
    ana_veri = yukleyici.dataset

    while isinstance(ana_veri, Subset):
        ana_veri = ana_veri.dataset

    if not hasattr(ana_veri, "set_epoch"):
        raise ValueError("Eğitim veri kümesinde set_epoch bulunamadı.")

    # Her turda eğitim parçalarının ve karma bozulmaların değişebilmesi için.
    ana_veri.set_epoch(epoch)

    model.train()

    toplam_kayip = 0.0
    toplam_ornek = 0

    for grup in tqdm(yukleyici, desc=f"Eğitim {epoch + 1}", leave=False):
        girdi = grup["girdi"].to(cihaz)
        hedef = grup["hedef"].to(cihaz)

        optimizer.zero_grad(set_to_none=True)

        cikti = model(girdi)
        kayip = kayip_fonksiyonu(cikti, hedef)

        if not torch.isfinite(kayip).item():
            raise ValueError("Eğitim sırasında geçersiz kayıp oluştu.")

        kayip.backward()
        optimizer.step()

        grup_boyutu = girdi.shape[0]
        toplam_kayip += kayip.item() * grup_boyutu
        toplam_ornek += grup_boyutu

    if toplam_ornek == 0:
        raise ValueError("Eğitim yükleyicisinde örnek bulunamadı.")

    return toplam_kayip / toplam_ornek


@torch.no_grad()
def dogrulama_turu(model, yukleyici, kayip_fonksiyonu, cihaz):
    """
    Model çıktısını ve bozulmuş girdiyi hedefle karşılaştırır.

    PSNR ve SSIM önce her görüntü için ayrı hesaplanır,
    ardından görüntü sayısına göre ortalamaları alınır.
    """

    model.eval()

    toplam_kayip = 0.0
    model_psnr = 0.0
    model_ssim = 0.0
    girdi_psnr = 0.0
    girdi_ssim = 0.0

    toplam_ornek = 0
    aralik_disi_deger = 0
    toplam_deger = 0

    for grup in tqdm(yukleyici, desc="Doğrulama", leave=False):
        girdi = grup["girdi"].to(cihaz)
        hedef = grup["hedef"].to(cihaz)

        cikti = model(girdi)
        kayip = kayip_fonksiyonu(cikti, hedef)

        if not torch.isfinite(kayip).item():
            raise ValueError("Doğrulama sırasında geçersiz kayıp oluştu.")

        model_metrikleri = metrikleri_hesapla(cikti, hedef)
        girdi_metrikleri = metrikleri_hesapla(girdi, hedef)

        grup_boyutu = girdi.shape[0]

        toplam_kayip += kayip.item() * grup_boyutu
        model_psnr += model_metrikleri["psnr"].sum().item()
        model_ssim += model_metrikleri["ssim"].sum().item()
        girdi_psnr += girdi_metrikleri["psnr"].sum().item()
        girdi_ssim += girdi_metrikleri["ssim"].sum().item()

        aralik_disi_deger += (
            ((cikti < 0.0) | (cikti > 1.0)).sum().item()
        )
        toplam_deger += cikti.numel()
        toplam_ornek += grup_boyutu

    if toplam_ornek == 0:
        raise ValueError("Doğrulama yükleyicisinde örnek bulunamadı.")

    return {
        "ornek_sayisi": toplam_ornek,
        "kayip": toplam_kayip / toplam_ornek,
        "model_psnr": model_psnr / toplam_ornek,
        "model_ssim": model_ssim / toplam_ornek,
        "girdi_psnr": girdi_psnr / toplam_ornek,
        "girdi_ssim": girdi_ssim / toplam_ornek,
        "aralik_disi_yuzde": 100.0 * aralik_disi_deger / toplam_deger,
    }


def main():
    """
    Yalnızca doğrulama bağlantısını kontrol eder.

    Bu bölüm optimizer oluşturmaz, eğitim yapmaz ve dosya kaydetmez.
    """

    torch.manual_seed(42)

    cihaz = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    dogrulama_verisi = KulturMirasiDataset(
        bolum="validation",
        bozulma_turu="gaussian",
    )

    # Kontrol için yalnızca ilk iki doğrulama örneğini kullan.
    if len(dogrulama_verisi) < 2:
        raise ValueError("Kontrol için en az iki doğrulama örneği gerekli.")

    kontrol_verisi = Subset(dogrulama_verisi, [0, 1])

    kontrol_yukleyici = DataLoader(
        kontrol_verisi,
        batch_size=2,
        shuffle=False,
        num_workers=0,
    )

    kayip_fonksiyonu = MSESSIMKaybi().to(cihaz)

    print("--- EĞİTİM İŞLEMLERİ KONTROLÜ ---")
    print("Kullanılan cihaz:", cihaz)
    print("Toplam doğrulama görseli:", len(dogrulama_verisi))
    print("Kontrolde kullanılan örnek: 2")

    for model_adi, model_sinifi in [
        ("U-Net", UNet),
        ("NAFNet", NAFNet),
    ]:
        model = model_sinifi().to(cihaz)

        sonuc = dogrulama_turu(
            model,
            kontrol_yukleyici,
            kayip_fonksiyonu,
            cihaz,
        )

        print(f"\n{model_adi}")
        print("  Doğrulama örneği:", sonuc["ornek_sayisi"])
        print("  Deneme kaybı:", round(sonuc["kayip"], 6))
        print("  Model PSNR:", round(sonuc["model_psnr"], 4))
        print("  Model SSIM:", round(sonuc["model_ssim"], 6))
        print("  Girdi PSNR:", round(sonuc["girdi_psnr"], 4))
        print("  Girdi SSIM:", round(sonuc["girdi_ssim"], 6))
        print(
            "  Ham çıktıda aralık dışı değer: %",
            round(sonuc["aralik_disi_yuzde"], 2),
        )

    print("\nEğitim yapılmadı, ağırlıklar güncellenmedi.")
    print("EGITIM_ISLEMLERI_KONTROL_TAMAM")


if __name__ == "__main__":
    main()