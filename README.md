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
python3.12 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
nbstripout --install
```

Testler `tests/` altında, kökten çalıştırılır:

```bash
pytest
```

Python 3.12 kullanılmalı; 3.15'te scikit-image (pysodmetrics bağımlılığı) için hazır paket bulunmadığından kurulum başarısız oluyor.

`nbstripout --install` her bilgisayarda ayrıca çalıştırılmalı. Repoya değil yerel `.git/config` dosyasına yazılıyor; çalıştırılmazsa notebook çıktıları commit'e girer.

## Veri

Veri setleri repoya girmez. Her küme `data/<veri>/<küme>/` altında, görüntüler `Imgs/` (jpg), maskeler `GT/` (png) klasöründe, aynı dosya adıyla durur:

```text
data/
  cod10k/train/{Imgs,GT}   3040 kamufle görüntü, HF: nobg/COD10K (train)
  cod10k/test/{Imgs,GT}    2026, HF: cod-tdq/cod (Dataset/TestDataset/COD10K)
  camo/train/{Imgs,GT}     1000, HF: cod-tdq/cod (TrainValDataset içindeki camourflage_*)
  camo/test/{Imgs,GT}      250, HF: cod-tdq/cod (Dataset/TestDataset/CAMO)
  nc4k/test/{Imgs,GT}      4121, HF: nobg/NC4K, yalnızca dış test
  duts/test/{Imgs,GT}      5019 (DUTS-TE), HF: nobg/DUTS, kontrol deneyi için alt küme seçilir
```

COD10K Fan vd. (CVPR 2020), CAMO Le vd. (2019), NC4K Lv vd. (CVPR 2021), DUTS Wang vd. (CVPR 2017).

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

Kimin ne yapacağı, modüller arası ortak formatlar ve iş sırası [GOREV_DAGILIMI.md](GOREV_DAGILIMI.md) dosyasında.

## Kurallar

- `data/`, `embeddings/`, `checkpoints/`, model ağırlıkları ve `kaggle.json` commit'lenmez.
- Kod `src/` altında yazılır, notebook yalnızca import edip sonuç üretir.
- Notebook'ta `RUN_TRAINING = False` iken kayıtlı checkpoint ve CSV'lerden çalışır; Restart & Run All hatasız geçmelidir.
- Kaggle'a göndermeden önce her değişiklik 20-30 görüntülük küçük bir alt kümede yerelde denenir.
