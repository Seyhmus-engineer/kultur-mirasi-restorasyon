import sys
from pathlib import Path

import torch


# Proje ana klasörünü Python'un arama yoluna ekle.
proje_koku = Path(__file__).resolve().parents[2]

if str(proje_koku) not in sys.path:
    sys.path.insert(0, str(proje_koku))

from src.data.veri_kumesi import KulturMirasiDataset
from src.models.unet import UNet
from src.models.nafnet import NAFNet
from src.training.kayip_fonksiyonu import MSESSIMKaybi


def model_kontrol(ad, model_sinifi, girdi, hedef, kayip_fonksiyonu):
    model = model_sinifi().to(girdi.device)
    model.train()

    cikti = model(girdi)

    if cikti.shape != hedef.shape:
        raise ValueError(f"{ad}: Çıktı ve hedef boyutları farklı.")

    if not torch.isfinite(cikti).all().item():
        raise ValueError(f"{ad}: Çıktıda geçersiz değer var.")

    kayip = kayip_fonksiyonu(cikti, hedef)

    if not torch.isfinite(kayip).item():
        raise ValueError(f"{ad}: Kayıp değeri geçersiz.")

    # Gradyanları hesapla; ağırlıkları güncelleme.
    kayip.backward()

    gradyanlar = [
        parametre.grad
        for parametre in model.parameters()
        if parametre.requires_grad
    ]

    if any(gradyan is None for gradyan in gradyanlar):
        raise ValueError(f"{ad}: Bazı gradyanlar oluşmadı.")

    if not all(
        torch.isfinite(gradyan).all().item()
        for gradyan in gradyanlar
    ):
        raise ValueError(f"{ad}: Geçersiz gradyan bulundu.")

    if not any(
        torch.count_nonzero(gradyan).item() > 0
        for gradyan in gradyanlar
    ):
        raise ValueError(f"{ad}: Sıfırdan farklı gradyan yok.")

    with torch.no_grad():
        sinir_disi_oran = (
            ((cikti < 0.0) | (cikti > 1.0))
            .float()
            .mean()
            .item()
            * 100
        )

        en_kucuk = cikti.min().item()
        en_buyuk = cikti.max().item()

    print(f"\n{ad}")
    print("  Çıktı boyutu:", cikti.shape)
    print(
        "  Ham çıktı aralığı:",
        round(en_kucuk, 4),
        "-",
        round(en_buyuk, 4),
    )
    print("  Aralık dışındaki değerler: %", round(sinir_disi_oran, 2))
    print("  Deneme birleşik kaybı:", round(kayip.item(), 6))
    print("  Gradyan kontrolü: BAŞARILI")


def sinir_disi_gradyan_kontrol(cihaz, kayip_fonksiyonu):
    # Biri 0'ın altında, diğeri 1'in üstünde iki yapay örnek.
    tahmin = torch.empty(2, 3, 16, 16, device=cihaz)
    tahmin[0].fill_(-0.4)
    tahmin[1].fill_(1.4)
    tahmin.requires_grad_(True)

    hedef = torch.full_like(tahmin, 0.5)

    kayip = kayip_fonksiyonu(tahmin, hedef)

    if not torch.isfinite(kayip).item():
        raise ValueError("Aralık dışı deneme kaybı geçersiz.")

    kayip.backward()

    if tahmin.grad is None:
        raise ValueError("Aralık dışı örneklerde gradyan oluşmadı.")

    if not torch.isfinite(tahmin.grad).all().item():
        raise ValueError("Aralık dışı örneklerde gradyan geçersiz.")

    # Düşük tahmin artmalı, yüksek tahmin azalmalı.
    dusuk_yon_dogru = (tahmin.grad[0] < 0).all().item()
    yuksek_yon_dogru = (tahmin.grad[1] > 0).all().item()

    if not dusuk_yon_dogru or not yuksek_yon_dogru:
        raise ValueError("Aralık dışı gradyan yönü beklenenden farklı.")


def main():
    torch.manual_seed(42)

    cihaz = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    # Aynı eğitim örneğini iki model için de kullan.
    egitim_verisi = KulturMirasiDataset(
        bolum="train",
        bozulma_turu="gaussian",
    )
    egitim_verisi.set_epoch(0)

    ornek = egitim_verisi[0]

    girdi = ornek["girdi"].unsqueeze(0).to(cihaz)
    hedef = ornek["hedef"].unsqueeze(0).to(cihaz)

    kayip_fonksiyonu = MSESSIMKaybi().to(cihaz)

    print("--- MODEL VE KAYIP BAĞLANTISI ---")
    print("Kullanılan cihaz:", cihaz)
    print("Eğitim örneği:", ornek["dosya"])
    print("Girdi boyutu:", girdi.shape)
    print("Hedef boyutu:", hedef.shape)

    model_kontrol(
        "U-Net",
        UNet,
        girdi,
        hedef,
        kayip_fonksiyonu,
    )

    model_kontrol(
        "NAFNet",
        NAFNet,
        girdi,
        hedef,
        kayip_fonksiyonu,
    )

    sinir_disi_gradyan_kontrol(cihaz, kayip_fonksiyonu)

    print("\nAralık dışı gradyan kontrolü: BAŞARILI")
    print("MODEL_KAYIP_BAGLANTISI_TAMAM")


if __name__ == "__main__":
    main()