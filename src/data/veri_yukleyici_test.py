import torch
from torch.utils.data import DataLoader

from veri_kumesi import KulturMirasiDataset


train_verisi = KulturMirasiDataset("train")
validation_verisi = KulturMirasiDataset("validation")
test_verisi = KulturMirasiDataset("test")

print("Eğitim görseli:", len(train_verisi))
print("Doğrulama görseli:", len(validation_verisi))
print("Test görseli:", len(test_verisi))

# İlk kontrolü CPU'da ve tek işlemle yapıyoruz.
yukleyici = DataLoader(
    train_verisi,
    batch_size=4,
    shuffle=True,
    num_workers=0,
    generator=torch.Generator().manual_seed(42)
)

grup = next(iter(yukleyici))

girdi = grup["girdi"]
hedef = grup["hedef"]

if girdi.shape != torch.Size([4, 3, 256, 256]):
    raise ValueError(f"Girdi boyutu yanlış: {girdi.shape}")

if hedef.shape != torch.Size([4, 3, 256, 256]):
    raise ValueError(f"Hedef boyutu yanlış: {hedef.shape}")

if not torch.isfinite(girdi).all() or not torch.isfinite(hedef).all():
    raise ValueError("Girdi veya hedefte geçersiz sayı var.")

if girdi.min() < 0 or girdi.max() > 1:
    raise ValueError("Girdi değerleri 0–1 aralığında değil.")

if hedef.min() < 0 or hedef.max() > 1:
    raise ValueError("Hedef değerleri 0–1 aralığında değil.")

print("\nGirdi boyutu:", girdi.shape)
print("Hedef boyutu:", hedef.shape)
print("Veri tipi:", girdi.dtype)
print("Örnek dosya:", grup["dosya"][0])

ortalama_fark = torch.mean(torch.abs(girdi - hedef)).item()
print("Girdi-hedef ortalama farkı:", round(ortalama_fark, 5))

# Doğrulama örneği epoch değişse bile sabit mi?
ilk_ornek = validation_verisi[0]
validation_verisi.set_epoch(10)
ikinci_ornek = validation_verisi[0]

sabit_mi = (
    torch.equal(ilk_ornek["girdi"], ikinci_ornek["girdi"])
    and torch.equal(ilk_ornek["hedef"], ikinci_ornek["hedef"])
)

print("Doğrulama örneği sabit:", sabit_mi)

if not sabit_mi:
    raise ValueError("Doğrulama örneği sabit kalmadı.")

print("VERI_YUKLEYICI_TAMAM")