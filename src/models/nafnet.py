import torch
from torch import nn
from torch.nn import functional as F


class KanalNorm(nn.Module):
    """Her piksel için kanallar üzerinde normalleştirme."""

    def __init__(self, kanal_sayisi):
        super().__init__()
        self.norm = nn.LayerNorm(kanal_sayisi, eps=1e-6)

    def forward(self, x):
        # [grup, kanal, yükseklik, genişlik]
        # -> [grup, yükseklik, genişlik, kanal]
        x = x.permute(0, 2, 3, 1)
        x = self.norm(x)

        # Eski boyut sırasına dön.
        return x.permute(0, 3, 1, 2)


class NAFBlok(nn.Module):
    """NAFNet yapısındaki temel işlem bloğu."""

    def __init__(self, kanal_sayisi):
        super().__init__()

        self.norm1 = KanalNorm(kanal_sayisi)

        self.genislet = nn.Conv2d(
            kanal_sayisi, kanal_sayisi * 2, kernel_size=1
        )

        self.derinlik_evrisimi = nn.Conv2d(
            kanal_sayisi * 2,
            kanal_sayisi * 2,
            kernel_size=3,
            padding=1,
            groups=kanal_sayisi * 2,
        )

        self.kanal_dikkati = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(kanal_sayisi, kanal_sayisi, kernel_size=1),
        )

        self.toparla = nn.Conv2d(
            kanal_sayisi, kanal_sayisi, kernel_size=1
        )

        self.norm2 = KanalNorm(kanal_sayisi)

        self.ileri_genislet = nn.Conv2d(
            kanal_sayisi, kanal_sayisi * 2, kernel_size=1
        )

        self.ileri_toparla = nn.Conv2d(
            kanal_sayisi, kanal_sayisi, kernel_size=1
        )

        self.beta = nn.Parameter(
            torch.zeros(1, kanal_sayisi, 1, 1)
        )
        self.gamma = nn.Parameter(
            torch.zeros(1, kanal_sayisi, 1, 1)
        )

    @staticmethod
    def kapi(x):
        """Kanalları ikiye ayırıp birbiriyle çarpar."""
        ilk, ikinci = x.chunk(2, dim=1)
        return ilk * ikinci

    def forward(self, girdi):
        x = self.norm1(girdi)
        x = self.genislet(x)
        x = self.derinlik_evrisimi(x)
        x = self.kapi(x)

        x = x * self.kanal_dikkati(x)
        x = self.toparla(x)

        ara = girdi + self.beta * x

        x = self.norm2(ara)
        x = self.ileri_genislet(x)
        x = self.kapi(x)
        x = self.ileri_toparla(x)

        return ara + self.gamma * x


class NAFNet(nn.Module):
    def __init__(
        self,
        genislik=16,
        kodlayici_bloklari=(1, 1, 1, 2),
        orta_blok_sayisi=2,
        cozucu_bloklari=(1, 1, 1, 1),
    ):
        super().__init__()

        if len(kodlayici_bloklari) != len(cozucu_bloklari):
            raise ValueError(
                "Kodlayıcı ve çözücü aşamalarının sayısı eşit olmalı."
            )

        self.giris = nn.Conv2d(3, genislik, kernel_size=3, padding=1)
        self.cikis = nn.Conv2d(genislik, 3, kernel_size=3, padding=1)

        self.kodlayicilar = nn.ModuleList()
        self.kucultuculer = nn.ModuleList()
        self.buyutuculer = nn.ModuleList()
        self.cozuculer = nn.ModuleList()

        kanal = genislik

        # Kodlayıcı: özellikleri çıkar ve görüntü boyutunu küçült.
        for blok_sayisi in kodlayici_bloklari:
            self.kodlayicilar.append(
                nn.Sequential(
                    *[NAFBlok(kanal) for _ in range(blok_sayisi)]
                )
            )

            self.kucultuculer.append(
                nn.Conv2d(kanal, kanal * 2, kernel_size=2, stride=2)
            )

            kanal *= 2

        # Orta bölüm.
        self.orta = nn.Sequential(
            *[NAFBlok(kanal) for _ in range(orta_blok_sayisi)]
        )

        # Çözücü: görüntü boyutunu tekrar büyüt.
        for blok_sayisi in cozucu_bloklari:
            self.buyutuculer.append(
                nn.Sequential(
                    nn.Conv2d(kanal, kanal * 2, kernel_size=1, bias=False),
                    nn.PixelShuffle(2),
                )
            )

            kanal //= 2

            self.cozuculer.append(
                nn.Sequential(
                    *[NAFBlok(kanal) for _ in range(blok_sayisi)]
                )
            )

        self.boyut_kati = 2 ** len(kodlayici_bloklari)

    def forward(self, girdi):
        if girdi.ndim != 4 or girdi.shape[1] != 3:
            raise ValueError(
                "Girdi boyutu [grup, 3, yükseklik, genişlik] olmalı."
            )

        yukseklik, genislik = girdi.shape[-2:]

        # Gerekirse sağa ve alta geçici dolgu ekle.
        dolgu_y = (-yukseklik) % self.boyut_kati
        dolgu_x = (-genislik) % self.boyut_kati

        dolgulu_girdi = F.pad(girdi, (0, dolgu_x, 0, dolgu_y))

        x = self.giris(dolgulu_girdi)
        atlamalar = []

        for kodlayici, kucult in zip(
            self.kodlayicilar, self.kucultuculer
        ):
            x = kodlayici(x)
            atlamalar.append(x)
            x = kucult(x)

        x = self.orta(x)

        for cozucu, buyut, atlama in zip(
            self.cozuculer,
            self.buyutuculer,
            reversed(atlamalar),
        ):
            x = buyut(x)
            x = x + atlama
            x = cozucu(x)

        # Model, girdi görüntüsüne eklenecek bir düzeltme üretir.
        x = self.cikis(x) + dolgulu_girdi

        # Eklenen dolguyu çıkar.
        return x[:, :, :yukseklik, :genislik]


def main():
    # Bu bölüm modeli kontrol eder; ağırlıkları güncellemez.
    torch.manual_seed(42)

    cihaz = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = NAFNet().to(cihaz)
    model.train()

    ornek_girdi = torch.rand(1, 3, 256, 256, device=cihaz)
    ornek_cikti = model(ornek_girdi)

    if ornek_cikti.shape != ornek_girdi.shape:
        raise ValueError("Modelin girdi ve çıktı boyutları eşleşmiyor.")

    if not torch.isfinite(ornek_cikti).all().item():
        raise ValueError("Model çıktısında geçersiz değer var.")

    # Yalnızca geri geçişi kontrol etmek için bir deneme kaybı.
    deneme_kaybi = F.mse_loss(ornek_cikti, ornek_girdi)
    deneme_kaybi.backward()

    gradyanlar = [
        parametre.grad
        for parametre in model.parameters()
        if parametre.requires_grad
    ]

    if any(gradyan is None for gradyan in gradyanlar):
        raise ValueError("Bazı parametrelerde gradyan oluşmadı.")

    if not all(
        torch.isfinite(gradyan).all().item()
        for gradyan in gradyanlar
    ):
        raise ValueError("Geçersiz gradyan bulundu.")

    if not any(
        torch.count_nonzero(gradyan).item() > 0
        for gradyan in gradyanlar
    ):
        raise ValueError("Sıfırdan farklı gradyan bulunamadı.")

    # Farklı boyutlu girdilerde ekleme/çıkarma işlemini de kontrol et.
    with torch.no_grad():
        farkli_girdi = torch.rand(1, 3, 65, 70, device=cihaz)
        farkli_cikti = model(farkli_girdi)

    if farkli_cikti.shape != farkli_girdi.shape:
        raise ValueError("Farklı boyut kontrolü başarısız.")

    parametre_sayisi = sum(
        parametre.numel() for parametre in model.parameters()
    )

    print("--- NAFNET MODEL KONTROLÜ ---")
    print("Kullanılan cihaz:", cihaz)
    print("Girdi boyutu:", ornek_girdi.shape)
    print("Çıktı boyutu:", ornek_cikti.shape)
    print("Parametre sayısı:", parametre_sayisi)
    print(
        "Çıktı aralığı:",
        round(ornek_cikti.min().item(), 4),
        "-",
        round(ornek_cikti.max().item(), 4),
    )
    print("Farklı boyut kontrolü: BAŞARILI")
    print("Gradyan kontrolü: BAŞARILI")
    print("NAFNET_MODEL_KONTROL_TAMAM")


if __name__ == "__main__":
    main()