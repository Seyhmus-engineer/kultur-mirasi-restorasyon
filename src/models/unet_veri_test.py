import sys
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader


# Dosya PyCharm'dan çalıştırıldığında proje klasörünü bul.
proje_koku = Path(__file__).resolve().parents[2]

if str(proje_koku) not in sys.path:
    sys.path.insert(0, str(proje_koku))

from src.data.veri_kumesi import KulturMirasiDataset
from src.models.unet import UNet


def main():
    torch.manual_seed(42)

    # GPU kullanılabiliyorsa bu küçük kontrolü GPU'da yap.
    cihaz = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    # Yalnızca eğitim bölümünden bir örnek kullanıyoruz.
    egitim_verisi = KulturMirasiDataset(
        bolum="train",
        bozulma_turu="gaussian",
    )
    egitim_verisi.set_epoch(0)

    veri_yukleyici = DataLoader(
        egitim_verisi,
        batch_size=1,
        shuffle=False,
        num_workers=0,
    )

    grup = next(iter(veri_yukleyici))

    girdi = grup["girdi"].to(cihaz)
    hedef = grup["hedef"].to(cihaz)

    model = UNet().to(cihaz)
    model.train()

    # İleri geçiş: bozulmuş görüntüyü modele ver.
    cikti = model(girdi)

    if cikti.shape != hedef.shape:
        raise ValueError(
            f"Çıktı ve hedef boyutları farklı: "
            f"{cikti.shape} / {hedef.shape}"
        )

    if not torch.isfinite(cikti).all().item():
        raise ValueError("Model çıktısında geçersiz değer var.")

    # MSE'yi burada yalnızca bağlantıyı test etmek için kullanıyoruz.
    kayip = nn.MSELoss()(cikti, hedef)

    if not torch.isfinite(kayip).item():
        raise ValueError("Kayıp değeri geçersiz.")

    # Geri geçiş: gradyanlar hesaplanır.
    # optimizer.step() olmadığı için model ağırlıkları güncellenmez.
    kayip.backward()

    sifir_olmayan_gradyan_var = False
    kontrol_edilen_parametre = 0

    for ad, parametre in model.named_parameters():
        if not parametre.requires_grad:
            continue

        if parametre.grad is None:
            raise ValueError(f"Gradyan oluşmadı: {ad}")

        if not torch.isfinite(parametre.grad).all().item():
            raise ValueError(f"Geçersiz gradyan bulundu: {ad}")

        if torch.count_nonzero(parametre.grad).item() > 0:
            sifir_olmayan_gradyan_var = True

        kontrol_edilen_parametre += 1

    if not sifir_olmayan_gradyan_var:
        raise ValueError("Sıfırdan farklı gradyan bulunamadı.")

    print("--- U-NET VE VERİ BAĞLANTISI ---")
    print("Kullanılan cihaz:", cihaz)
    print("Örnek dosya:", grup["dosya"][0])
    print("Bozulma:", grup["bozulma"][0])
    print("Girdi boyutu:", girdi.shape)
    print("Hedef boyutu:", hedef.shape)
    print("Çıktı boyutu:", cikti.shape)
    print("Deneme MSE kaybı:", round(kayip.item(), 6))
    print("Kontrol edilen parametre tensörü:", kontrol_edilen_parametre)
    print("Gradyan kontrolü: BAŞARILI")
    print("UNET_VERI_BAGLANTISI_TAMAM")


if __name__ == "__main__":
    main()