# Kültür Mirası Restorasyonu – Derin Öğrenme Tabanlı Görüntü İyileştirme

## Projenin Amacı

Bu proje, kültürel mirasa ait dijital sanat eserlerinde meydana gelen bulanıklık ve gürültü gibi görüntü bozulmalarının derin öğrenme yöntemleri kullanılarak giderilmesini amaçlamaktadır.

Proje kapsamında U-Net ve NAFNet model mimarileri kullanılmış, farklı görüntü bozulmaları için modeller eğitilmiş ve kullanıcı dostu bir Streamlit uygulaması geliştirilmiştir.

## Kullanılan Teknolojiler

- Python 3.10
- PyTorch
- CUDA 13.0
- OpenCV
- NumPy
- Scikit-image
- Matplotlib
- Streamlit
- Google Colab

## Veri Seti

Projede Rijksmuseum koleksiyonuna ait dijital sanat eserleri kullanılmıştır.

Veri hazırlama aşamasında görüntü kalite kontrolü, tekrar eden görüntülerin tespiti, benzerlik analizi ve veri seti ayrımı gerçekleştirilmiştir.

| Veri seti | Görüntü sayısı |
|---|---:|
| Eğitim | 3163 |
| Doğrulama | 395 |
| Test | 396 |
| Toplam | 3954 |

Ham görüntüler depo boyutunu kontrol altında tutmak amacıyla GitHub deposuna dahil edilmemiştir. Veri hazırlama kodları ve veri ayrım dosyaları paylaşılmıştır.

## Model Mimarileri

- U-Net
- NAFNet (Nonlinear Activation Free Network)

## Desteklenen Görüntü Bozulmaları

- Gaussian bulanıklığı
- Değişken Gaussian bulanıklığı
- Hareket bulanıklığı
- Değişken hareket bulanıklığı
- Görüntü gürültüsü
- Birleşik görüntü bozulmaları

## Değerlendirme Metrikleri

- PSNR – Peak Signal-to-Noise Ratio
- SSIM – Structural Similarity Index Measure
- MSE – Mean Squared Error

## Proje Klasör Yapısı

```text
kultur-mirasi-restorasyon/
├── app/
├── configs/
├── data/
│   ├── processed/
│   └── splits/
├── notebooks/
├── outputs/
│   ├── checkpoints/
│   ├── images/
│   └── metrics/
├── src/
│   ├── data/
│   ├── evaluation/
│   ├── models/
│   └── training/
├── .gitignore
├── requirements.txt
└── README.md
```

## Kurulum

Projeyi bilgisayarınıza indirin:

```bash
git clone https://github.com/Seyhmus-engineer/kultur-mirasi-restorasyon.git
cd kultur-mirasi-restorasyon
```

Python sanal ortamını oluşturun (Windows):

```bash
python -m venv .venv
```

Git Bash üzerinden sanal ortamı etkinleştirin:

```bash
source .venv/Scripts/activate
```

NVIDIA GPU ve uyumlu sürücü bulunan sistemlerde CUDA destekli PyTorch kurulumu:

```bash
pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu130
```

Gerekli diğer kütüphaneleri yükleyin:

```bash
pip install -r requirements.txt
```

## Uygulamanın Çalıştırılması

```bash
streamlit run app/miras_atolyesi.py
```

## Model Eğitimi

Model eğitim kodları `src/training/` klasöründe bulunmaktadır.

Google Colab üzerinde kullanılan eğitim notebooku:

`notebooks/kultur_mirasi_restorasyon.ipynb`

Eğitilmiş model dosyaları `outputs/checkpoints/` klasöründe paylaşılmaktadır. Uygun checkpoint dosyaları model çıkarımı veya eğitim devamı için kullanılabilir.

## Sonuçlar

Görüntü restorasyonu sonucunda elde edilen karşılaştırmalı görseller `outputs/images/`, değerlendirme sonuçları ise `outputs/metrics/` klasöründe bulunmaktadır.

## Dijital Dönüşüm

Proje, kültürel mirasın dijital ortamda korunması, görüntü kalitesinin iyileştirilmesi ve yapay zekâ destekli restorasyon süreçlerinin erişilebilir hale getirilmesi amacıyla geliştirilmiştir.