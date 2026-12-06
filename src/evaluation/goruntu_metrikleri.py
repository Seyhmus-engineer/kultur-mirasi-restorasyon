import torch
from pytorch_msssim import ssim


@torch.no_grad()
def metrikleri_hesapla(tahmin, hedef):
    """
    Her görüntü için ayrı ayrı MSE, PSNR ve SSIM hesaplar.

    Girdi boyutu: [grup, 3, yükseklik, genişlik]
    Hedef aralığı: 0–1

    Tahmin, ölçümden önce 0–1 aralığına sınırlandırılır.
    Sonuçlar grup boyutu kadar değer içeren tensörlerdir.
    """

    if tahmin.ndim != 4 or tahmin.shape[1] != 3:
        raise ValueError(
            "Tahmin boyutu [grup, 3, yükseklik, genişlik] olmalı."
        )

    if tahmin.shape != hedef.shape:
        raise ValueError("Tahmin ve hedef boyutları aynı olmalı.")

    if tahmin.device != hedef.device:
        raise ValueError("Tahmin ve hedef aynı cihazda olmalı.")

    if tahmin.shape[0] == 0:
        raise ValueError("Görüntü grubu boş olamaz.")

    if tahmin.shape[-2] < 11 or tahmin.shape[-1] < 11:
        raise ValueError(
            "SSIM için görüntünün iki kenarı da en az 11 piksel olmalı."
        )

    if not torch.isfinite(tahmin).all().item():
        raise ValueError("Tahminde geçersiz değer bulundu.")

    if not torch.isfinite(hedef).all().item():
        raise ValueError("Hedefte geçersiz değer bulundu.")

    with torch.autocast(device_type=tahmin.device.type, enabled=False):
        tahmin = tahmin.float().clamp(0.0, 1.0)
        hedef = hedef.float()

        if hedef.min().item() < 0.0 or hedef.max().item() > 1.0:
            raise ValueError("Hedef görüntü 0–1 aralığında olmalı.")

        # Her görüntünün bütün kanalları ve pikselleri üzerinden MSE.
        mse_degerleri = ((tahmin - hedef) ** 2).mean(dim=(1, 2, 3))

        # Veri aralığı 1 olduğu için PSNR = -10 * log10(MSE).
        # MSE sıfırsa PSNR matematiksel olarak sonsuzdur.
        psnr_degerleri = -10.0 * torch.log10(mse_degerleri)

        # Her görüntü için ayrı SSIM değeri.
        ssim_degerleri = ssim(
            tahmin,
            hedef,
            data_range=1.0,
            size_average=False,
            win_size=11,
            win_sigma=1.5,
        )

    return {
        "mse": mse_degerleri,
        "psnr": psnr_degerleri,
        "ssim": ssim_degerleri,
    }


def main():
    # Yalnızca yapay örneklerle ölçüm fonksiyonunu kontrol eder.
    cihaz = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    referans = torch.full((1, 3, 32, 32), 0.5, device=cihaz)
    farkli = torch.full_like(referans, 0.4)

    ayni_sonuc = metrikleri_hesapla(referans, referans)
    farkli_sonuc = metrikleri_hesapla(farkli, referans)

    # Aynı görüntüde MSE sıfır, PSNR sonsuz ve SSIM yaklaşık 1 olmalı.
    if not torch.isinf(ayni_sonuc["psnr"]).all().item():
        raise ValueError("Aynı görüntünün PSNR değeri sonsuz olmalı.")

    if not torch.allclose(
        ayni_sonuc["ssim"],
        torch.ones_like(ayni_sonuc["ssim"]),
        atol=0.00001,
    ):
        raise ValueError("Aynı görüntünün SSIM değeri 1'e yakın değil.")

    # 0.5 ve 0.4 arasındaki fark için MSE = 0.01, PSNR ≈ 20 dB.
    farkli_psnr = farkli_sonuc["psnr"][0].item()

    if abs(farkli_psnr - 20.0) > 0.001:
        raise ValueError("Bilinen örneğin PSNR değeri beklenenden farklı.")

    # Negatif çıktı, ölçümde sıfıra sınırlandırılmalı.
    negatif = torch.full_like(referans, -0.2)
    sifir = torch.zeros_like(referans)

    negatif_sonuc = metrikleri_hesapla(negatif, referans)
    sifir_sonuc = metrikleri_hesapla(sifir, referans)

    if not torch.allclose(
        negatif_sonuc["psnr"], sifir_sonuc["psnr"], atol=0.00001
    ):
        raise ValueError("PSNR sınırlandırma kontrolü başarısız.")

    if not torch.allclose(
        negatif_sonuc["ssim"], sifir_sonuc["ssim"], atol=0.00001
    ):
        raise ValueError("SSIM sınırlandırma kontrolü başarısız.")

    # Bir grupta her görüntü için ayrı değer döndüğünü kontrol et.
    toplu_tahmin = torch.cat([referans, farkli], dim=0)
    toplu_hedef = referans.repeat(2, 1, 1, 1)
    toplu_sonuc = metrikleri_hesapla(toplu_tahmin, toplu_hedef)

    if toplu_sonuc["psnr"].shape != (2,):
        raise ValueError("Gruptaki PSNR değerlerinin boyutu yanlış.")

    if toplu_sonuc["ssim"].shape != (2,):
        raise ValueError("Gruptaki SSIM değerlerinin boyutu yanlış.")

    print("--- GÖRÜNTÜ METRİKLERİ KONTROLÜ ---")
    print("Kullanılan cihaz:", cihaz)
    print("Aynı görüntü PSNR:", ayni_sonuc["psnr"][0].item())
    print("Aynı görüntü SSIM:", round(ayni_sonuc["ssim"][0].item(), 6))
    print("Farklı görüntü PSNR:", round(farkli_psnr, 4), "dB")
    print(
        "Farklı görüntü SSIM:",
        round(farkli_sonuc["ssim"][0].item(), 6),
    )
    print("Sınırlandırma kontrolü: BAŞARILI")
    print("Grup kontrolü: BAŞARILI")
    print("GORUNTU_METRIKLERI_TAMAM")


if __name__ == "__main__":
    main()