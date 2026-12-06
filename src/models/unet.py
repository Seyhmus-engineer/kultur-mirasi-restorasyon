import torch
from torch import nn


def iki_evrisim(giris_kanali, cikis_kanali):
    """Arka arkaya iki evrişim katmanı."""
    return nn.Sequential(
        nn.Conv2d(giris_kanali, cikis_kanali, kernel_size=3, padding=1),
        nn.ReLU(inplace=True),
        nn.Conv2d(cikis_kanali, cikis_kanali, kernel_size=3, padding=1),
        nn.ReLU(inplace=True),
    )


class UNet(nn.Module):
    def __init__(self):
        super().__init__()

        # Görüntü özelliklerini çıkaran bölüm
        self.kodlayici1 = iki_evrisim(3, 32)
        self.kodlayici2 = iki_evrisim(32, 64)
        self.kodlayici3 = iki_evrisim(64, 128)

        self.kucult = nn.MaxPool2d(kernel_size=2, stride=2)

        # En küçük boyuttaki ara bölüm
        self.orta = iki_evrisim(128, 256)

        # Görüntü boyutunu tekrar büyüten bölüm
        self.buyut3 = nn.ConvTranspose2d(
            256, 128, kernel_size=2, stride=2
        )
        self.cozucu3 = iki_evrisim(256, 128)

        self.buyut2 = nn.ConvTranspose2d(
            128, 64, kernel_size=2, stride=2
        )
        self.cozucu2 = iki_evrisim(128, 64)

        self.buyut1 = nn.ConvTranspose2d(
            64, 32, kernel_size=2, stride=2
        )
        self.cozucu1 = iki_evrisim(64, 32)

        # Tekrar üç renk kanallı görüntü üret
        self.son_katman = nn.Conv2d(32, 3, kernel_size=1)

    def forward(self, x):
        if x.ndim != 4 or x.shape[1] != 3:
            raise ValueError(
                "Girdi boyutu [grup, 3, yukseklik, genislik] olmalı."
            )

        yukseklik, genislik = x.shape[-2:]

        if (
            yukseklik < 8
            or genislik < 8
            or yukseklik % 8 != 0
            or genislik % 8 != 0
        ):
            raise ValueError(
                "Görüntünün yüksekliği ve genişliği 8'in katı olmalı."
            )

        # Kodlayıcı
        k1 = self.kodlayici1(x)
        k2 = self.kodlayici2(self.kucult(k1))
        k3 = self.kodlayici3(self.kucult(k2))

        # Orta bölüm
        orta = self.orta(self.kucult(k3))

        # Çözücü: önce büyüt, sonra ilgili kodlayıcı çıktısıyla birleştir
        c3 = self.buyut3(orta)
        c3 = torch.cat([c3, k3], dim=1)
        c3 = self.cozucu3(c3)

        c2 = self.buyut2(c3)
        c2 = torch.cat([c2, k2], dim=1)
        c2 = self.cozucu2(c2)

        c1 = self.buyut1(c2)
        c1 = torch.cat([c1, k1], dim=1)
        c1 = self.cozucu1(c1)

        # Verilerimiz 0–1 aralığında olduğu için çıktı da bu aralıkta.
        cikis = torch.sigmoid(self.son_katman(c1))

        return cikis


if __name__ == "__main__":
    # Bu sadece modelin çalışmasını kontrol eder; eğitim yapmaz.
    model = UNet()
    model.eval()

    ornek_girdi = torch.rand(1, 3, 256, 256)

    with torch.no_grad():
        ornek_cikti = model(ornek_girdi)

    assert ornek_cikti.shape == ornek_girdi.shape
    assert torch.isfinite(ornek_cikti).all()

    parametre_sayisi = sum(
        parametre.numel() for parametre in model.parameters()
    )

    print("--- U-NET MODEL KONTROLÜ ---")
    print("Girdi boyutu:", ornek_girdi.shape)
    print("Çıktı boyutu:", ornek_cikti.shape)
    print("Parametre sayısı:", parametre_sayisi)
    print(
        "Çıktı aralığı:",
        round(ornek_cikti.min().item(), 4),
        "-",
        round(ornek_cikti.max().item(), 4),
    )
    print("UNET_MODEL_KONTROL_TAMAM")