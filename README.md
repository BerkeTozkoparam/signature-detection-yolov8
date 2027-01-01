# Signature Detection (YOLOv8)

Taranmış kira/sözleşme belgelerinde **imza, baş harf (initials), karartma (redaction) ve tarih** alanlarını YOLOv8 ile tespit eden pipeline.

Bu repo, `İmza_veri_incleme.ipynb` Colab notebook'unun temizlenmiş ve modüler hâlidir. Notebook'taki deneysel adımlar (kontur analizi, kernel taraması vb.) pipeline'a alınmadı.

## Sınıflar

| id (kaynak) | YOLO id | Ad |
|---|---|---|
| 1 | 0 | signature |
| 2 | 1 | initials |
| 3 | 2 | redaction |
| 4 | 3 | date |

## Kurulum

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Veri seti repo'da yoktur. Ham veri klasörünü `data/raw/` altına bağlayın (kaynak: `archive-6`):

```bash
ln -s /path/to/archive-6 data/raw
```

Beklenen yapı: `images/`, `train.csv`, `test.csv`, `image_ids.csv`, `categories.csv`.

## Kullanım

```bash
# 1. Veri keşfi: istatistikler ve figürler -> outputs/
signature-detection eda

# 2. YOLO formatında dataset üretimi (ön işleme + etiket dönüşümü) -> data/processed/
signature-detection build

# 3. Eğitim ve test seti değerlendirmesi -> runs/, outputs/metrics_test.json
signature-detection train --device mps      # Apple Silicon
signature-detection train --device 0        # CUDA GPU

# 4. Tek görselde tahmin
signature-detection predict --weights runs/<run>/weights/best.pt \
    --image path/to/belge.heic --output outputs/predictions/belge.jpg

# Testler
pytest
```

## Pipeline

1. **Veri birleştirme** (`data.py`): `image_ids.csv` içindeki `id` değerleri dosyanın ortasında sıfırlanıyor (iki numaralandırma bloğu). Her satıra `block_id` verilip görseller `(block_id, image_id)` ile eşleştiriliyor. Train ve test CSV'lerinde aynı kutuların bir kısmı iki kez geçiyor; tam kopyalar tekilleştiriliyor (9215 → 8022 kutu).
2. **Doküman bazlı bölme** (`splitting.py`): Aynı belgeye ait sayfalar aynı split'te kalıyor (GSA dosya adındaki sözleşme kimliğine göre). Oran: %80 train / %10 val / %10 test, `seed=42`. Sonuç: 2180 / 245 / 340 görsel.
3. **Ön işleme** (`preprocessing.py`): gri tonlama, Gauss bulanıklaştırma, Otsu eşikleme, yatay çizgi temizleme (60×1 açma), gürültü temizleme (2×2 açma). Çıktı ikili maske.
4. **Etiket dönüşümü** (`dataset.py`): Sol-üst `(x, y, w, h)` kutuları YOLO merkez formatına çevrilir, sınıf id'leri 0'dan başlar. Sınır dışına taşan kutular hata olarak raporlanır.
5. **Eğitim** (`train.py`): YOLOv8s, 50 epoch, 640 px, batch 16, augmentasyon parametreleri notebook'taki en iyi modelle aynı. Sonrasında en iyi checkpoint test setinde değerlendirilir.
6. **Tahmin** (`predict.py`): HEIC/HEIF desteği (EXIF yönü düzeltilerek), isteğe bağlı ön işleme.

## Çıktılar

EDA çıktıları `outputs/` altında:

- `eda_summary.json`: kutu/görsel/doküman sayıları
- `tables/split_summary.csv`, `tables/class_distribution.csv`, `tables/box_size_by_class.csv`
- `figures/class_distribution.png`, `figures/box_sizes.png`, `figures/sample_annotation_and_mask.png`

## Notlar

- **Ön işleme tutarlılığı:** Model, ön işlenmiş (ikili maske) görüntülerle eğitiliyor. Tahminde de `preprocess=True` (varsayılan) kullanılmalıdır. Notebook'un son hücresinde ham görüntü üzerinde tahmin yapılmıştı; bu eğitim koşuluyla uyuşmuyor.
- **Veri ve ağırlıklar repo dışındadır:** `data/`, `runs/` ve `*.pt` dosyaları `.gitignore` ile dışlanır.
- **Colab → yerel:** Notebook'taki `device=0` (CUDA) yerine cihaz otomatik seçilir (CUDA > MPS > CPU).
