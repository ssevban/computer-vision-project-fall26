# Görev Dağılımı

## Özet

**Sevban: veri ve SAM tarafı**
Veri setlerini okuyan ve split'leri üreten `data.py`, SAM'i yükleyip embedding çıkaran `sam_utils.py`, istemleri üreten `prompts.py`, sıfır-atış SAM deneyleri, SAM kod çözücü ince ayarı, otomatik kutu yöntemi, Kaggle kernel'leri ve Gradio demosu.

**Ahmet: temel çizgi ve değerlendirme tarafı**
Metrikleri hesaplayan `metrics.py` ve birim testleri, U-Net modeli ve eğitimi, bütün yöntemleri aynı şekilde ölçen `evaluate.py`, ortalama ± std ve Wilcoxon testini yapan `stats.py`, NC4K ve DUTS testleri, grafikler.

**Ortak**
Teslim notebook'u, başarısızlık analizi, rapor, sunum ve demo videosu.

## Deney kararları

- **SAM:** orijinal SAM, ViT-B checkpoint. Görüntü kodlayıcısı ve istem kodlayıcısı dondurulur, yalnızca maske kod çözücüsü eğitilir.
- **Eğitim verisi:** COD10K train'in kamufle görüntüleri + CAMO train. Doğrulama kümesi bu birleşik train'den sabit tohumla %10. Veri indikten sonra sayılar doğrulanıp buraya yazılacak.
- **Test kümeleri:** COD10K test (kamufle görüntüler) ve CAMO test; NC4K dış test; DUTS alt kümesi kontrol deneyi.
- **Veri artırma:** yok. SAM embedding'leri önceden çıkarıldığı için SAM tarafında artırma yapılamıyor; adil karşılaştırma için U-Net de artırmasız eğitilir. Raporda kısıt olarak belirtilecek.
- **U-Net:** ResNet-34 kodlayıcı (ImageNet), 352x352 girdi, Adam.
- **Kayıp:** her iki modelde Dice + BCE.
- **Model seçimi:** en düşük doğrulama kaybı. Test kümesi seçimde kullanılmaz.
- **İstemler:** kutu sapması ±%5, %10, %20; nokta sayısı 1, 3, 5. Kod çözücü eğitiminde istem olarak sapmalı GT kutusu.
- **Otomatik kutu:** U-Net olasılık haritası eşiklenir, bağlı bileşenlerden kutu çıkarılır. Eşik doğrulama kümesinde seçilir.
- **Metrikler:** S-measure, E-measure, ağırlıklı F-measure, MAE, IoU, çıkarım süresi. Yöntem farkları görüntü bazında eşleştirilmiş Wilcoxon testiyle (α = 0.05).
- **Henüz belirlenmedi:** epoch sayıları, öğrenme oranları, yığın boyutları. İlk denemelerden sonra buraya yazılacak.

## Ortak sözleşme

İkimizin paralel çalışabilmesi için aşağıdaki formatlar sabittir. Değişecekse önce konuşulur.

- **Tohumlar:** 42, 0, 1.
- **Split dosyaları:** `splits/<veri>_<küme>.txt`, her satırda bir görüntü id'si. Örnek: `splits/cod10k_train.txt`, `splits/cod10k_val.txt`, `splits/cod10k_test.txt`, `splits/nc4k_test.txt`.
- **Az etiket alt kümeleri:** `splits/train_n<sayı>_s<tohum>.txt`. Sayılar: 50, 100, 250, 500 ve tümü. Aynı tohumda U-Net ve SAM aynı dosyayı kullanır.
- **Veri örneği:** `data.py` her örnek için `{"image": HxWx3 uint8 RGB, "mask": HxW uint8 {0,1}, "id": str}` döndürür.
- **Tahminler:** her yöntem tahminini orijinal çözünürlükte, 0-255 gri tonlu PNG olasılık haritası olarak `preds/<yöntem>/<veri>/<id>.png` yoluna yazar. `preds/` repoya girmez.
- **Yöntem adları:** `unet_n<sayı>_s<tohum>`, `sam_zs_box`, `sam_zs_box_j<sapma>`, `sam_zs_pt<nokta sayısı>`, `sam_ft_n<sayı>_s<tohum>`, `sam_auto_s<tohum>`.
- **Görüntü bazlı sonuç CSV'si:** `results/per_image.csv`, sütunlar `method, dataset, seed, n_labels, id, Sm, Em, wFm, MAE, IoU, time_ms`.

## Veri paylaşımı

- Veri setlerini Sevban indirir, README'deki `data/` yapısına göre düzenler.
- Düzenlenmiş veri tek bir private Kaggle dataset olarak yüklenir, Ahmet collaborator eklenir.
- Kaggle kernel'leri ve yerel denemeler bu dataset'i kullanır; kimse veriyi ayrıca kendi düzeninde indirmez.
- SAM embedding'leri de çıkarıldıktan sonra ayrı bir Kaggle dataset olarak paylaşılır.

## Git akışı

- `main` her zaman çalışan kodu tutar, doğrudan `main`'e push yapılmaz.
- Herkes kendi branch'inde çalışır: `sevban/<iş>` ve `ahmet/<iş>`, örnek `sevban/data`, `ahmet/metrics`.
- İş bitince GitHub'da `main`'e pull request açılır, diğer kişi göz atıp merge eder.
- Çalışmaya başlamadan önce kendi branch'ine güncel `main` alınır: `git fetch origin && git rebase origin/main`.
- Başkasının sorumlu olduğu dosyaya dokunmadan önce haber verilir. Ortak sözleşmedeki formatlar değişecekse önce konuşulur.
- `sevban/data` (`data.py` + `splits/`) ilk merge edilecek iş. Ahmet U-Net eğitimini gerçek veriyle bu merge'den sonra çalıştırır.

## Sevban

1. **`src/data.py`**
   - COD10K, CAMO, NC4K ve DUTS okuyucuları, yukarıdaki örnek formatında.
   - Resmi train'den sabit tohumla %10 doğrulama kümesi ayırma, split dosyalarını yazma.
   - Az etiket alt kümelerini her tohum için üretme.
   - U-Net için 352x352 dönüşümü (Ahmet kullanacak).
2. **`src/sam_utils.py`**
   - SAM ViT-B checkpoint'ini yükleme.
   - Uzun kenarı 1024 olacak şekilde yeniden boyutlandırma, normalizasyon, padding.
   - Görüntü embedding'lerini float16 olarak `embeddings/<veri>/<id>.npy` yoluna yazma (tek sefer).
   - İstemle kod çözücü çalıştırma, düşük çözünürlüklü maskeyi orijinal boyuta geri ölçekleme.
3. **`src/prompts.py`**
   - GT maskeden kutu istemi, ±%5, %10 ve %20 konum sapmasıyla.
   - Maske içinden 1, 3 ve 5 nokta istemi, tohuma bağlı.
   - U-Net olasılık haritasından otomatik kutu (eşikleme + bağlı bileşen).
4. **Sıfır-atış SAM deneyleri:** kutu, sapmalı kutu ve nokta istemleriyle test kümelerinde `preds/` üretme. Raporda bunların GT'den türetilen "oracle" istemler olduğu belirtilecek.
5. **`src/train_sam_decoder.py`**
   - Görüntü kodlayıcısı dondurulmuş, sadece maske kod çözücüsü eğitilir.
   - Kayıp: Dice + BCE. Eğitimde istem olarak sapmalı GT kutusu.
   - En iyi doğrulama kaybıyla model seçimi.
   - Her az etiket seviyesi × 3 tohum.
6. **Otomatik kutu yöntemi:** U-Net tahmininden kutu üretip ince ayarlı SAM'e verme. Ahmet'in U-Net tahminlerine bağlıdır.
7. **`kaggle/`:** embedding çıkarma ve kod çözücü eğitimi için kernel tanımları.
8. **`demo/app.py`:** Gradio arayüzü. Kullanıcı tıklar veya kutu çizer; sıfır-atış SAM, ince ayarlı SAM ve U-Net maskeleri yan yana gösterilir.

## Ahmet

1. **`src/metrics.py`**
   - `pysodmetrics` üzerinden S-measure, E-measure, ağırlıklı F-measure ve MAE, ayrıca IoU.
   - Birim testleri: GT'nin kendisi verildiğinde S ve E 1, MAE 0 çıkmalı; boş tahmin ve boş maske durumları; boyut uyuşmazlığında hata.
2. **`src/unet.py`:** `segmentation-models-pytorch` U-Net, ImageNet ön eğitimli ResNet-34 kodlayıcı.
3. **`src/train_unet.py`**
   - 352x352 girdi, Dice + BCE, Adam, en iyi doğrulama kaybıyla model seçimi.
   - Tüm veri ve her az etiket seviyesi × 3 tohum.
   - Test kümelerinde olasılık haritalarını `preds/` altına yazma. Otomatik kutu yöntemi bu çıktıları kullanır, öncelikli iş budur.
4. **`src/evaluate.py`**
   - `preds/` altındaki her yöntemi GT ile karşılaştırıp `results/per_image.csv` dosyasını yazma.
   - Çıkarım süresi ölçümü, aynı GPU'da.
5. **`src/stats.py`**
   - Tohumlar üzerinden ortalama ± std, özet tablolar.
   - Görüntü bazında eşleştirilmiş Wilcoxon testi.
   - COD10K üst sınıflarına göre kırılım (suda, karada, havada, amfibi). Sınıf bilgisi COD10K dosya adlarından okunacak, formatı veri inince doğrulanmalı.
6. **NC4K dış testi ve DUTS kontrol deneyi:** aynı değerlendirme hattıyla.
7. **Grafikler (`figures/`):** öğrenme eğrileri, etiket sayısına karşı S-measure, kutu sapmasına karşı başarım, örnek tahmin görselleri.

## Ortak

- **`notebooks/BIL458_proje.ipynb`:** şablon başlıklarıyla, `src/` modüllerini import eder. `RUN_TRAINING = False` iken kayıtlı sonuçlardan çalışır. Restart & Run All hatasız geçmeli.
- **Başarısızlık analizi:** en kötü örnekler; nesne boyutu, kapanma ve çoklu nesne durumları.
- **Rapor:** Sevban yöntem ve uygulama, Ahmet giriş, deneysel sonuçlar, tartışma ve etik. Özet ve sonuç ortak.
- **Sunum:** en fazla 10 slayt, görev dağılımı slaydı, demo videosu yedeği. İkimiz de her kısmı anlatabilecek kadar birbirimizin kodunu okumuş olmalıyız.

## Bağımlılıklar

```text
data.py ──► train_unet.py ──► U-Net preds ──► otomatik kutu (sam_auto)
   │
   └──► sam_utils.py + prompts.py ──► sıfır-atış SAM ──► train_sam_decoder.py

metrics.py ──► evaluate.py ──► stats.py ──► grafikler, notebook, rapor
```

İlk iş `data.py` ve split dosyaları: diğer her şey bunlara bağlı. `metrics.py` veriden bağımsız olduğu için Ahmet buna hemen başlayabilir.
