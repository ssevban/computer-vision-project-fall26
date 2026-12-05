# Kamufle Nesne Bölütlemede Segment Anything Model (SAM)

BİL458 Bilgisayarlı Görme, 2026-2027 Güz dönem projesi.

SAM'in kamufle nesnelerdeki başarım açığının ne kadarının daha iyi istemlerle, ne kadarının az etiketli ince ayarla kapatılabildiğini inceliyoruz. COD10K ve CAMO üzerinde eğitim ve test, NC4K dış test, DUTS alt kümesi kontrol deneyi olarak kullanılıyor. Karşılaştırılan yöntemler:

- U-Net (ImageNet ön eğitimli kodlayıcı), temel çizgi
- Sıfır-atış SAM, kutu ve nokta istemleri
- Maske kod çözücüsü ince ayarlanmış SAM (görüntü kodlayıcısı dondurulmuş)
- İki aşamalı otomatik yöntem: U-Net kaba maskesinden kutu istemi, ardından SAM

Metrikler: S-measure, E-measure, ağırlıklı F-measure, MAE, IoU, çıkarım süresi. Tüm sonuçlar 3 tohumda ortalama ± std.

## Kurulum

```bash
git clone https://github.com/ssevban/computer-vision-project-fall26.git
cd computer-vision-project-fall26
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
nbstripout --install
```

`nbstripout --install` her bilgisayarda ayrıca çalıştırılmalı. Repoya değil yerel `.git/config` dosyasına yazılıyor; çalıştırılmazsa notebook çıktıları commit'e girer.

## Veri

Veri setleri repoya girmez, `data/` altına indirilir:

```text
data/
  COD10K/   Fan vd., CVPR 2020 (SINet reposu, mmcheng.net/cod veya HF: nobg/COD10K)
  CAMO/     SINet-V2 reposundaki test paketleri veya HF: cod-tdq/cod
  NC4K/     HF: nobg/NC4K, yalnızca dış test
  DUTS/     kontrol deneyi için alt küme
```

Lisanslar akademik ve ticari olmayan kullanım içindir. Eğitim, doğrulama ve test ayrımları `splits/` altındaki dosyalarda sabittir; bütün kod bu dosyaları okur, ayrımı kendi içinde yeniden yapmaz.

## Klasör yapısı

```text
src/
  data.py               veri okuma, split dosyaları, az etiket alt kümeleri, dönüşümler
  metrics.py            S/E/Fw-measure, MAE, IoU
  unet.py               U-Net modeli
  train_unet.py         U-Net eğitimi
  sam_utils.py          SAM yükleme, embedding çıkarma, kod çözücü
  prompts.py            kutu ve nokta istemleri, kutu sapması, otomatik kutu
  train_sam_decoder.py  SAM kod çözücü ince ayarı
  evaluate.py           tüm yöntemleri test kümelerinde çalıştırma, görüntü bazlı CSV
  stats.py              ortalama ± std, Wilcoxon testi, özet tablolar
splits/                 sabit split ve az etiket alt kümesi dosyaları
results/                seed ve özet CSV'leri
figures/                rapor ve sunum grafikleri
demo/app.py             Gradio demosu
kaggle/                 Kaggle kernel tanımları
notebooks/              teslim edilecek notebook
```

## Görev dağılımı

| Modül | Sorumlu |
|---|---|
| `data.py`, `sam_utils.py`, `prompts.py`, `train_sam_decoder.py`, `demo/app.py` | Sevban |
| `metrics.py`, `unet.py`, `train_unet.py`, `evaluate.py`, `stats.py` | Ahmet |
| `notebooks/BIL458_proje.ipynb`, rapor, sunum | Ortak |

Ortak arayüz: `data.py` her örnek için görüntü, maske ve id döndürür; `evaluate.py` her yöntemden orijinal çözünürlükte ikili maske bekler.

## Kurallar

- `data/`, `embeddings/`, `checkpoints/`, model ağırlıkları ve `kaggle.json` commit'lenmez.
- Kod `src/` altında yazılır, notebook yalnızca import edip sonuç üretir.
- Notebook'ta `RUN_TRAINING = False` iken kayıtlı checkpoint ve CSV'lerden çalışır; Restart & Run All hatasız geçmelidir.
- Kaggle'a göndermeden önce her değişiklik 20-30 görüntülük küçük bir alt kümede yerelde denenir.
