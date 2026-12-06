"""Miras Atölyesi · proje kökünden: streamlit run app/miras_atolyesi.py"""
from __future__ import annotations

import base64
import hashlib
import math
import sys
from io import BytesIO
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image, ImageCms, ImageOps, UnidentifiedImageError

BURADA = Path(__file__).resolve().parent
KOK = BURADA.parent if BURADA.name == "app" else BURADA
if str(KOK) not in sys.path:
    sys.path.insert(0, str(KOK))
CK = KOK / "outputs" / "checkpoints"
ORNEK = KOK / "outputs/images/tam_tablo_iki_yon/SK-A-3947/dikey"
MAX_BYT, MAX_PIKSEL = 32 * 1024**2, 12_000_000

BUL, SES, IKI = "Bulanıklık giderme", "Gürültü giderme", "Bulanıklık + gürültü"
# Etiket, nihai testte kullanılan deney klasörünün son eki, kullanıcıya açıklama.
PROFILLER = {
    BUL: (
        ("Hareket · 9 piksel", "hareket9_v1", "Yatay veya dikey doğrultuda uzayan sabit hareket izleri için."),
        ("Hareket · değişken", "degisken_hareket_v1_b16", "Çeşitli açılardaki hareket izleri; eğitim uzunlukları 3–15 piksel."),
        ("Gaussian · sabit", "gaussian_v1", "Her yöne eşit yayılan yumuşama; eğitim koşulu 9 × 9, σ = 3."),
        ("Gaussian · değişken", "degisken_gaussian_v1", "Farklı şiddetlerde, belirgin yönü olmayan bulanıklık için."),
    ),
    SES: (("Gaussian gürültü", "gurultu_gb1_b16", "Düz alanlarda görülen rastgele renk ve parlaklık dalgalanmaları için."),),
    IKI: (("Birleşik işlem", "birlesik_gb1_b16", "Bulanıklık ve rastgele gürültü bir aradaysa ikisini tek modelle azaltır."),),
}


def agirlik(profil):
    return CK / f"ana_nafnet_{profil}" / "best.pt"


def gorsel_ac(veri):
    """Yön bilgisi uygulanmış sRGB ve varsa ayrı saydamlık kanalı."""
    if len(veri) > MAX_BYT:
        raise ValueError("Dosya çok büyük. En fazla 32 MB boyutunda bir görsel seç.")
    with Image.open(BytesIO(veri)) as im:
        if im.format not in {"PNG", "JPEG", "WEBP"} or getattr(im, "n_frames", 1) != 1:
            raise ValueError("Tek kareli bir PNG, JPEG veya WebP seç.")
        w, h = im.size
        if max(w, 256) * max(h, 256) > MAX_PIKSEL:
            raise ValueError("Bu görsel yerel işleme sınırını aşıyor (12 MP; kısa kenar en az 256 sayılır).")
        if im.mode not in {"RGB", "RGBA", "L", "LA", "P"} or (im.format == "PNG" and veri[24] > 8):
            raise ValueError("Bu dosyayı 8 bit sRGB PNG veya JPEG kopyası olarak dışa aktar.")
        im = ImageOps.exif_transpose(im)
        alfa = (im.convert("RGBA").getchannel("A")
                if "A" in im.getbands() or "transparency" in im.info else None)
        if alfa is not None and alfa.getextrema() == (255, 255):
            alfa = None
        kaynak_profili = im.info.get("icc_profile")
        if kaynak_profili:
            try:
                yerel = im.convert("L" if im.mode in {"L", "LA"} else "RGB")
                rgb = ImageCms.profileToProfile(yerel, BytesIO(kaynak_profili), ImageCms.createProfile("sRGB"), outputMode="RGB")
            except (ImageCms.PyCMSError, OSError, ValueError) as exc:
                raise ValueError("Renk profili okunamadı. sRGB bir kopya seç.") from exc
        else:
            rgb = im.convert("RGB")
        return rgb, alfa


def alfali(rgb, alfa):
    if alfa is None:
        return rgb
    sonuc = rgb.convert("RGBA")
    sonuc.putalpha(alfa)
    return sonuc


def png(im):
    b = BytesIO()
    im.save(b, format="PNG", compress_level=3, icc_profile=ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes())
    return b.getvalue()


def durum_sozlugu(kayit, anahtarlar):
    if not isinstance(kayit, dict):
        raise ValueError("Bu dosya bir model ağırlığı değil.")
    eslesen = [s for s in (kayit, *kayit.values()) if isinstance(s, dict) and s.keys() == anahtarlar]
    if len(eslesen) != 1:
        raise ValueError("Ağırlıklar NAFNet mimarisiyle eşleşmedi. İlgili deneyin best.pt dosyasını kontrol et.")
    return eslesen[0]


def model_ac(yol, surum):
    import torch
    from src.models.nafnet import NAFNet

    # surum=(mtime_ns, boyut) dosya değiştiğinde Streamlit önbelleğini yeniler.
    cihaz = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = NAFNet()
    ham = torch.load(yol, map_location="cpu", weights_only=True)
    net.load_state_dict(durum_sozlugu(ham, net.state_dict().keys()), strict=True)
    return net.to(cihaz).eval(), cihaz


def parcala(rgb, tahmin, ilerle):
    from tam_tablo_hareket9 import BOY, baslangiclar, birlestir

    a = np.asarray(rgb)
    h, w = a.shape[:2]
    if min(h, w) < BOY:
        a = np.pad(a, ((0, max(0, BOY-h)), (0, max(0, BOY-w)), (0, 0)), mode="edge")
    toplam = len(baslangiclar(a.shape[0])) * len(baslangiclar(a.shape[1]))
    say = 0

    def adim(parca):
        nonlocal say
        cikti = tahmin(parca)
        say += 1
        if say == toplam or say % max(1, math.ceil(toplam / 25)) == 0:
            ilerle(say / toplam)
        return cikti

    return Image.fromarray(birlestir(a, adim)[:h, :w])


def iyilestir(rgb, net, cihaz, ilerle):
    import torch

    with torch.inference_mode():
        def tahmin(parca):
            t = torch.from_numpy(np.ascontiguousarray(parca.transpose(2, 0, 1)))
            t = t.unsqueeze(0).to(cihaz, dtype=torch.float32) / 255
            return net(t)[0].permute(1, 2, 0).cpu().numpy()
        return parcala(rgb, tahmin, ilerle)


def onizleme(im, detay):
    w, h = im.size
    if detay:
        a, b = min(w, 256), min(h, 256)
        x, y = (w-a)//2, (h-b)//2
        im = im.crop((x, y, x+a, y+b))
    else:
        im = im.copy()
    im.thumbnail((1050, 650), Image.Resampling.LANCZOS)
    return im


def perde(once, sonra, detay=False):
    """Aynı ölçek ve kırpımda, klavye ile de kullanılabilen çevrimdışı inceleme perdesi."""
    if once.size != sonra.size:
        raise ValueError("Önce ve sonra görselleri aynı ölçüde olmalı.")
    a, b = onizleme(once, detay), onizleme(sonra, detay)
    oran = a.width / a.height
    yuk = min(438, max(140, round(730 / oran)))
    def uri(im):
        return "data:image/png;base64," + base64.b64encode(png(im)).decode("ascii")
    html = PERDE.replace("__ORAN__", str(oran)).replace("__YUK__", str(yuk))
    return html.replace("__ONCE__", uri(a)).replace("__SONRA__", uri(b)), yuk + 41


PERDE = """<!doctype html><html lang="tr"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Önce ve sonra · Miras Atölyesi</title><style>
*{box-sizing:border-box}body{margin:0;font:13px system-ui;color:#f8f3e7;background:transparent}
.mat{display:grid;place-items:center;height:__YUK__px;background:#172d2a;border-radius:10px}
.eser{position:relative;width:min(100%,calc(__YUK__px * __ORAN__));aspect-ratio:__ORAN__;overflow:hidden;--p:50%;
background:repeating-conic-gradient(#e1ded3 0% 25%,#f0ede4 0% 50%) 50%/16px 16px}
img{display:block;position:absolute;width:100%;height:100%;inset:0}.once{clip-path:inset(0 calc(100% - var(--p)) 0 0)}
.sonra{clip-path:inset(0 0 0 var(--p))}.cizgi{position:absolute;top:0;bottom:0;left:var(--p);border-left:2px solid white;transform:translateX(-1px);pointer-events:none}
.tut{position:absolute;top:50%;left:var(--p);transform:translate(-50%,-50%);border:1px solid #f5ede1;border-radius:50%;
background:#183c36;color:white;width:35px;height:35px;display:grid;place-items:center;letter-spacing:2px;pointer-events:none}
.etiket{position:absolute;top:10px;background:#152b28ed;padding:4px 9px;border-radius:4px;font-size:12px;color:white;pointer-events:none}
.sol{left:10px}.sag{right:10px}input{position:absolute;inset:0;width:100%;height:100%;margin:0;opacity:0;cursor:ew-resize;touch-action:pan-y}
.eser:focus-within{outline:3px solid #d5a459;outline-offset:-3px}footer{color:#51615d;text-align:center;line-height:1.3;padding:8px 3px 0;font-size:12px}
@media(prefers-color-scheme:dark){footer{color:#7d9289}}
</style></head><body><div class="mat"><div class="eser" id="eser">
<img class="sonra" alt="İyileştirilmiş görsel" src="__SONRA__"><img class="once" alt="Yüklenen görsel" src="__ONCE__">
<span class="etiket sol">Önce</span><span class="etiket sag">Sonra</span><span class="cizgi"></span><span class="tut" aria-hidden="true">‹ ›</span>
<input id="ayrac" type="range" min="0" max="100" value="50" aria-label="Görüntü karşılaştırma ayracı" aria-valuetext="Yüzde 50 önce"></div></div>
<footer>Ayracı sürükleyin veya odaklayıp sağ ve sol ok tuşlarını kullanın.</footer>
<script>const s=document.getElementById('ayrac'),e=document.getElementById('eser');
s.oninput=()=>{e.style.setProperty('--p',s.value+'%');s.setAttribute('aria-valuetext','Yüzde '+s.value+' önce')};
</script></body></html>"""


STIL = """<style>
.block-container{max-width:1240px;padding-top:3.2rem}
.ma-hero{box-sizing:border-box;isolation:isolate;position:relative;overflow:hidden;
  background:#193632;color:#f9f4e6!important;border-radius:14px;padding:26px 34px 27px;margin:0 0 .55rem;
  border:1px solid #34534a;border-bottom:4px solid #b99356}
.ma-hero:after,.ma-hero:before{content:'';position:absolute;z-index:-1;width:260px;height:260px;right:-55px;top:-115px;
  border:1px solid #759082;border-radius:50%;box-shadow:0 0 0 18px #193632,0 0 0 19px #536f60,0 0 0 40px #193632,0 0 0 41px #496256}
.ma-hero:before{right:25px;top:35px;opacity:.42}
.ma-hero h1{font:normal clamp(2.4rem,5vw,3.45rem)/1.12 Georgia,serif!important;
  letter-spacing:-.035em!important;color:#fff8eb!important;margin:.3rem 0 .45rem!important;padding:0!important}
.ma-hero p{max-width:630px;line-height:1.5;color:#e4e9df;margin:0;font-size:1rem}
.ma-kicker,.ma-label{font:700 .68rem/1.4 system-ui,sans-serif;letter-spacing:.15em}
.ma-kicker{color:#e4c58a}.ma-label{display:block;color:#997138;margin:0 0 .3rem}
.ma-empty{display:grid;place-content:center;text-align:center;min-height:250px;background:#eeeae0;color:#3c514a;
  border:1px dashed #9aab9b;border-radius:10px;padding:1.8rem}
.ma-empty strong{font:normal 1.55rem Georgia,serif}.ma-empty small{display:block;margin:.65rem 0}
button[kind="primary"]{background:#22594d!important;border-color:#22594d!important;color:white!important}
button[kind="primary"]:disabled{opacity:.65}button[kind="primary"]:focus-visible{outline:3px solid #b58a4b}
@media(max-width:680px){.ma-hero{padding:20px}.ma-hero:after,.ma-hero:before{opacity:.22}}
</style>"""
KAPAK = """<header class="ma-hero"><div class="ma-kicker">KÜLTÜREL MİRAS &nbsp; / &nbsp; DİJİTAL RESTORASYON</div>
<h1>Miras Atölyesi</h1><p>Kültürel miras görsellerinde bulanıklığı ve gürültüyü giderin.
İyileştirmeyi eserin aynı ayrıntısı üzerinde karşılaştırın.</p></header>"""


def dosya_verisi(y):
    if y.size > MAX_BYT:
        raise ValueError("En fazla 32 MB boyutunda bir görsel yükleyin.")
    return y.getvalue()


def olcum_alani(st, giris, sonuc, kimlik):
    from tam_tablo_hareket9 import puan
    with st.expander("Temiz referansla ölçüm · isteğe bağlı"):
        st.caption("Aynı eserin aynı kadrajda, aynı boyutta ve hizalı temiz kopyasını seçin. Önceden iyileştirilmiş bir çıktı, temiz referans sayılmaz.")
        dos = st.file_uploader("Temiz referans", type=["png", "jpg", "jpeg", "webp"], key="temiz_ref")
        if dos is None:
            st.session_state.pop("olcum", None)
            return
        try:
            ham = dosya_verisi(dos)
            rk = (kimlik, hashlib.sha256(ham).hexdigest())
            if st.button("PSNR ve SSIM hesapla"):
                ref, alfa = gorsel_ac(ham)
                if ref.size != giris.size or min(ref.size) < 7:
                    raise ValueError("Boyutlar eşleşmeli ve her kenar en az 7 piksel olmalı.")
                if alfa is not None or giris.mode == "RGBA":
                    raise ValueError("Bu ölçüm için iki görsel de opak olmalı.")
                with st.spinner("Referansla karşılaştırılıyor…"):
                    a = np.asarray(ref)
                    deger = [puan(a, np.asarray(im.convert("RGB"))) for im in (giris, sonuc)]
                st.session_state.olcum = (rk, deger)
            kayit = st.session_state.get("olcum")
            if kayit and kayit[0] == rk:
                fmt = lambda x: "∞" if math.isinf(x) else f"{x:.2f}"
                st.table([{"Görsel": n, "PSNR (dB)": fmt(p), "SSIM": f"{s:.4f}"}
                          for n, (p, s) in zip(("Yüklenen", "İyileştirilen"), kayit[1])])
        except (ValueError, OSError, Image.DecompressionBombError) as exc:
            st.warning(str(exc))


def arayuz():
    import streamlit as st
    import streamlit.components.v1 as components

    st.set_page_config(page_title="Miras Atölyesi", layout="wide", initial_sidebar_state="collapsed")
    st.html(STIL)
    st.html(KAPAK)
    durum = st.session_state
    ornek_girdi, ornek_cikti = ORNEK/"bulanik.png", ORNEK/"nafnet.png"
    arsiv_var = ornek_girdi.is_file() and ornek_cikti.is_file()
    secili = st.cache_resource(show_spinner=False, max_entries=2)(model_ac)
    def ornek_sec():
        durum["ornek"] = True
        durum["islem"] = BUL
        durum["bul_profil"] = PROFILLER[BUL][0][0]
    def ornek_kapat():
        durum["ornek"] = False

    sol, sag = st.columns([1, 2.05], gap="large")
    girdi = alfa = imza = None
    ad = ""
    with sol, st.container(border=True):
        st.html('<span class="ma-label">01 &nbsp; / &nbsp; HAZIRLIK</span>')
        st.subheader("Eser ve işlem")
        dos = st.file_uploader("Eser görseli", type=["jpg", "jpeg", "png", "webp"],
                               key="eser", on_change=ornek_kapat)
        st.caption("JPEG, PNG veya WebP · 32 MB / 12 MP · 8 bit")
        ham = None
        try:
            if dos is not None:
                ham, ad = dosya_verisi(dos), dos.name
            elif ornek_girdi.is_file():
                if durum.get("ornek"):
                    st.button("Örneği kaldır", on_click=ornek_kapat)
                    ham, ad = ornek_girdi.read_bytes(), "SK-A-3947_dikey9.png"
                else:
                    st.button("Örnek eserle çalış", on_click=ornek_sec)
            if ham is not None:
                girdi, alfa = gorsel_ac(ham)
                imza = hashlib.sha256(ham).hexdigest()
        except (ValueError, OSError, Image.DecompressionBombError) as exc:
            st.error(f"Görsel açılamadı: {exc}")
        islem = st.radio("Uygulanacak işlem", list(PROFILLER), key="islem")
        secenekler = {p[0]: p for p in PROFILLER[islem]}
        etiket = st.selectbox("Bulanıklık türü", list(secenekler), key="bul_profil") if islem == BUL else next(iter(secenekler))
        _, profil, aciklama = secenekler[etiket]
        st.caption(aciklama)
        ag = agirlik(profil)
        ist = ag.stat() if ag.is_file() else None
        surum = (ist.st_mtime_ns, ist.st_size) if ist else None
        kimlik = (imza, profil, surum)
        if durum.get("secim") != kimlik:
            for anahtar in ("sonuc", "olcum"):
                durum.pop(anahtar, None)
            durum["secim"] = kimlik
        if ist is None:
            st.info("Bu işlem için model henüz eklenmemiş.")
            with st.expander("Beklenen dosya konumu"):
                st.code(ag.relative_to(KOK).as_posix(), language=None)
        basla = st.button("Görüntüyü iyileştir", type="primary", width="stretch", disabled=girdi is None or ist is None)
        if basla:
            durum.pop("sonuc", None)
            durum.pop("olcum", None)
            cubuk = st.progress(0, text="Model hazırlanıyor…")
            try:
                t0 = perf_counter()
                net, cihaz = secili(str(ag), surum)
                im = iyilestir(girdi, net, cihaz, lambda v: cubuk.progress(v, text=f"Görsel işleniyor · %{v*100:.0f}"))
                durum["sonuc"] = (png(alfali(im, alfa)), perf_counter()-t0)
            except Exception as exc:
                st.error("İşlem tamamlanamadı. Dosyayı ve seçilen modelin ağırlığını kontrol edin.")
                with st.expander("Hata ayrıntısı"):
                    st.text(str(exc))
            finally:
                cubuk.empty()

    with sag:
        st.html('<span class="ma-label">02 &nbsp; / &nbsp; İNCELEME</span>')
        sonuc = durum.get("sonuc")
        if girdi is not None:
            once = alfali(girdi, alfa)
            st.subheader("Önce ve sonra" if sonuc else "Yüklenen eser")
            st.text(f"{Path(ad).name}  ·  {girdi.width} × {girdi.height} piksel")
            if not sonuc:
                st.image(onizleme(once, False), width="stretch")
                st.caption("Sonucu karşılaştırmak için soldan işlemi başlatın.")
                return
            with Image.open(BytesIO(sonuc[0])) as f:
                sonra = f.copy()
        elif arsiv_var:
            st.subheader("Atölyeden bir örnek")
            st.caption("SK-A-3947 · 9 piksel dikey hareket · daha önce kaydedilmiş sonuç")
            try:
                with Image.open(ornek_girdi) as f, Image.open(ornek_cikti) as g:
                    once, sonra = f.convert("RGB"), g.convert("RGB")
                if once.size != sonra.size:
                    raise ValueError("Örnek görsellerin boyutları eşleşmiyor.")
            except (OSError, ValueError, Image.DecompressionBombError):
                st.info("Kayıtlı örnek açılamadı. Kendi görselinizi yükleyebilirsiniz.")
                return
        else:
            st.subheader("İnceleme masası")
            st.html('<div class="ma-empty"><strong>Henüz bir eser seçilmedi</strong><small>Soldan bir görsel yükleyerek başlayın.</small></div>')
            return
        detay = st.radio("İnceleme ölçeği", ["Tam eser", "Merkez detayı"], horizontal=True)
        belge, boy = perde(once, sonra, detay == "Merkez detayı")
        components.html(belge, height=boy, scrolling=False)
        if sonuc is not None and girdi is not None:
            st.caption(f"{etiket} · {sonuc[1]:.1f} saniye · çıktı özgün boyutunda")
            st.download_button("Sonucu PNG olarak indir", sonuc[0], file_name=f"{Path(ad).stem}_{profil}.png",
                               mime="image/png", on_click="ignore", type="primary")
            olcum_alani(st, once, sonra, kimlik)


def yerel_kontrol():
    yol = agirlik("hareket9_v1")
    stat = yol.stat()
    net, cihaz = model_ac(str(yol), (stat.st_mtime_ns, stat.st_size))
    for yon in ("yatay", "dikey"):
        d = ORNEK.parent/yon
        girdi, _ = gorsel_ac((d/"bulanik.png").read_bytes())
        tahmin = iyilestir(girdi, net, cihaz, lambda _: None)
        with Image.open(BytesIO(png(tahmin))) as yeni, Image.open(d/"nafnet.png") as onceki:
            if yeni.size != onceki.size:
                raise SystemExit(f"{yon}: boyutlar farklı.")
            fark = np.abs(np.asarray(yeni.convert("RGB"), dtype=np.int16) - np.asarray(onceki.convert("RGB"), dtype=np.int16))
        print(f"{yon}: en büyük kanal farkı = {fark.max()}, farklı piksel = {(fark != 0).any(axis=2).sum()}")
        if fark.any():
            raise SystemExit("Piksel eşleşmesi sağlanmadı. Aynı model, cihaz ve kayıpsız PNG çiftini kontrol edin.")
    print("ATOLYE_PIKSEL_KONTROL_TAMAM")


if __name__ == "__main__":
    if "--kontrol" in sys.argv:
        yerel_kontrol()
    else:
        arayuz()
