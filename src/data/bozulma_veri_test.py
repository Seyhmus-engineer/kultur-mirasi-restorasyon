import torch
from torch.utils.data import DataLoader

from veri_kumesi import KulturMirasiDataset


modlar = [
    "gaussian",
    "hareket",
    "gurultu",
    "gaussian_gurultu",
    "hareket_gurultu",
    "karma"
]

ortak_hedef = None
ortak_konum = None
ortak_dosya = None

print("--- DOĞRULAMA MODLARI ---")

for mod in modlar:
    veri = KulturMirasiDataset(
        "validation",
        bozulma_turu=mod
    )

    ilk = veri[0]

    # Validation'da epoch değişse de örnek değişmemeli
    veri.set_epoch(10)
    ikinci = veri[0]

    sabit_mi = (
        torch.equal(ilk["girdi"], ikinci["girdi"])
        and torch.equal(ilk["hedef"], ikinci["hedef"])
        and ilk["bozulma"] == ikinci["bozulma"]
    )

    if not sabit_mi:
        raise ValueError(f"Doğrulama örneği sabit değil: {mod}")

    if ilk["girdi"].shape != torch.Size([3, 256, 256]):
        raise ValueError(f"Girdi boyutu yanlış: {mod}")

    if ilk["hedef"].shape != torch.Size([3, 256, 256]):
        raise ValueError(f"Hedef boyutu yanlış: {mod}")

    if (
        not torch.isfinite(ilk["girdi"]).all()
        or not torch.isfinite(ilk["hedef"]).all()
    ):
        raise ValueError(f"Geçersiz piksel değeri var: {mod}")

    if ilk["girdi"].min() < 0 or ilk["girdi"].max() > 1:
        raise ValueError(f"Girdi 0–1 aralığında değil: {mod}")

    if ilk["hedef"].min() < 0 or ilk["hedef"].max() > 1:
        raise ValueError(f"Hedef 0–1 aralığında değil: {mod}")

    if ortak_hedef is None:
        ortak_hedef = ilk["hedef"]
        ortak_konum = (ilk["x"], ilk["y"])
        ortak_dosya = ilk["dosya"]
    else:
        if not torch.equal(ortak_hedef, ilk["hedef"]):
            raise ValueError(f"Hedef parça değişti: {mod}")

        if ortak_konum != (ilk["x"], ilk["y"]):
            raise ValueError(f"Parça konumu değişti: {mod}")

        if ortak_dosya != ilk["dosya"]:
            raise ValueError(f"Kaynak dosya değişti: {mod}")

    fark = torch.mean(
        torch.abs(ilk["girdi"] - ilk["hedef"])
    ).item()

    print(
        f"{mod}: seçilen={ilk['bozulma']}, "
        f"sabit={sabit_mi}, fark={fark:.5f}"
    )

# Karma eğitim modunda dört örnekli bir grup oluştur
train_verisi = KulturMirasiDataset(
    "train",
    bozulma_turu="karma"
)
train_verisi.set_epoch(0)

yukleyici = DataLoader(
    train_verisi,
    batch_size=4,
    shuffle=True,
    num_workers=0,
    generator=torch.Generator().manual_seed(42)
)

grup = next(iter(yukleyici))

if grup["girdi"].shape != torch.Size([4, 3, 256, 256]):
    raise ValueError("Karma eğitim grubunun boyutu yanlış.")

if grup["hedef"].shape != torch.Size([4, 3, 256, 256]):
    raise ValueError("Karma hedef grubunun boyutu yanlış.")

print("\nKarma eğitim girdi boyutu:", grup["girdi"].shape)
print("Karma eğitim hedef boyutu:", grup["hedef"].shape)
print("Grupta seçilen bozulmalar:", grup["bozulma"])
print("KARMA_VERI_KONTROL_TAMAM")