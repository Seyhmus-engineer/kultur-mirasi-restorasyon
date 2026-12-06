import torch
from torch import nn
from torch.nn import functional as F
from pytorch_msssim import SSIM


class MSESSIMKaybi(nn.Module):
    """
    0–1 aralığındaki RGB görüntüler için birleşik kayıp.

    Toplam kayıp = mse_agirligi * MSE
                 + ssim_agirligi * (1 - SSIM)
    """

    def __init__(self, mse_agirligi=0.7, ssim_agirligi=0.3):
        super().__init__()

        if mse_agirligi < 0 or ssim_agirligi < 0:
            raise ValueError("Kayıp ağırlıkları negatif olamaz.")

        if mse_agirligi + ssim_agirligi == 0:
            raise ValueError("İki ağırlık aynı anda sıfır olamaz.")

        self.mse_agirligi = mse_agirligi
        self.ssim_agirligi = ssim_agirligi

        self.ssim_hesaplayici = SSIM(
            data_range=1.0,
            size_average=True,
            channel=3,
            win_size=11,
            win_sigma=1.5,
        )

    def forward(self, tahmin, hedef):
        if tahmin.ndim != 4 or tahmin.shape[1] != 3:
            raise ValueError(
                "Tahmin boyutu [grup, 3, yükseklik, genişlik] olmalı."
            )

        if tahmin.shape != hedef.shape:
            raise ValueError("Tahmin ve hedef boyutları aynı olmalı.")

        if tahmin.device != hedef.device:
            raise ValueError("Tahmin ve hedef aynı cihazda olmalı.")

        if tahmin.shape[-2] < 11 or tahmin.shape[-1] < 11:
            raise ValueError(
                "SSIM için görüntünün iki kenarı da en az 11 piksel olmalı."
            )

        # İleride karma hassasiyet kullanılırsa bu hesaplamayı float32 yap.
        with torch.autocast(device_type=tahmin.device.type, enabled=False):
            tahmin = tahmin.float()
            hedef = hedef.float()

            # MSE ham çıktıyı kullanır.
            mse_degeri = F.mse_loss(tahmin, hedef)

            # SSIM için tahmini 0–1 aralığına sınırla.
            sinirli_tahmin = tahmin.clamp(0.0, 1.0)
            ssim_degeri = self.ssim_hesaplayici(
                sinirli_tahmin, hedef
            )

            toplam_kayip = (
                self.mse_agirligi * mse_degeri
                + self.ssim_agirligi * (1.0 - ssim_degeri)
            )

        return toplam_kayip


def gradyan_kontrol(tensor):
    if tensor.grad is None:
        raise ValueError("Gradyan oluşmadı.")

    if not torch.isfinite(tensor.grad).all().item():
        raise ValueError("Gradyanda geçersiz değer bulundu.")

    if torch.count_nonzero(tensor.grad).item() == 0:
        raise ValueError("Gradyanın tüm değerleri sıfır.")


def main():
    # Bu bölüm yalnızca fonksiyonu test eder; model eğitmez.
    from skimage.metrics import structural_similarity

    torch.manual_seed(42)

    cihaz = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    kayip_fonksiyonu = MSESSIMKaybi().to(cihaz)

    # Küçük, yapay bir örnek oluştur.
    referans = torch.rand(1, 3, 64, 64, device=cihaz)
    farkli = (referans * 0.8).detach().requires_grad_(True)

    ayni_kayip = kayip_fonksiyonu(referans, referans)
    farkli_kayip = kayip_fonksiyonu(farkli, referans)

    if abs(ayni_kayip.item()) > 0.00001:
        raise ValueError("Aynı görüntülerin kaybı sıfıra yakın değil.")

    if not torch.isfinite(farkli_kayip).item():
        raise ValueError("Farklı görüntülerin kaybı geçersiz.")

    if farkli_kayip.item() <= ayni_kayip.item():
        raise ValueError("Farklı görüntülerin kaybı beklenenden düşük.")

    # Birleşik kaybın gradyanını kontrol et.
    farkli_kayip.backward()
    gradyan_kontrol(farkli)

    # SSIM bölümünün tek başına da gradyan ürettiğini kontrol et.
    sadece_ssim = MSESSIMKaybi(
        mse_agirligi=0.0,
        ssim_agirligi=1.0,
    ).to(cihaz)

    ssim_tahmin = farkli.detach().clone().requires_grad_(True)
    ssim_kaybi = sadece_ssim(ssim_tahmin, referans)
    ssim_kaybi.backward()
    gradyan_kontrol(ssim_tahmin)

    # SSIM sonucunu mevcut scikit-image paketiyle karşılaştır.
    with torch.no_grad():
        torch_ssim = kayip_fonksiyonu.ssim_hesaplayici(
            farkli.detach(), referans
        ).item()

    referans_np = referans[0].permute(1, 2, 0).cpu().numpy()
    farkli_np = farkli[0].detach().permute(1, 2, 0).cpu().numpy()

    skimage_ssim = structural_similarity(
        referans_np,
        farkli_np,
        data_range=1.0,
        channel_axis=-1,
        gaussian_weights=True,
        sigma=1.5,
        use_sample_covariance=False,
    )

    ssim_farki = abs(torch_ssim - float(skimage_ssim))

    if ssim_farki > 0.001:
        raise ValueError(
            f"SSIM sonuçları beklenenden farklı: {ssim_farki}"
        )

    print("--- KAYIP FONKSİYONU KONTROLÜ ---")
    print("Kullanılan cihaz:", cihaz)
    print("Aynı görüntü kaybı:", round(ayni_kayip.item(), 8))
    print("Farklı görüntü kaybı:", round(farkli_kayip.item(), 6))
    print("PyTorch SSIM:", round(torch_ssim, 6))
    print("Scikit-image SSIM:", round(float(skimage_ssim), 6))
    print("SSIM sonuç farkı:", round(ssim_farki, 8))
    print("Birleşik kayıp gradyanı: BAŞARILI")
    print("SSIM gradyanı: BAŞARILI")
    print("KAYIP_KONTROL_TAMAM")


if __name__ == "__main__":
    main()