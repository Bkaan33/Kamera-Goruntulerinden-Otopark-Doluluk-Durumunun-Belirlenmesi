# Kamera Görüntülerinden Otopark Doluluk Durumunun Belirlenmesi

Kamera görüntülerinden park alanlarının doluluk durumunu analiz etmeyi ve güncel boş yer sayısını göstermeyi amaçlayan bir görüntü işleme projesi.

## Amaç

Otopark görüntüsünde önceden tanımlanan park alanlarını dolu veya boş olarak sınıflandırmak. Boş alanların yeşil, dolu alanların kırmızı çerçevelerle gösterilmesi ve toplam boş yer sayısının ekrana yansıtılması hedeflenmektedir.

## Projenin mevcut aşaması

Depoda görüntü ön işleme, doluluk tespiti ve fotoğraf/video/kamera çalıştırma kodları bulunmaktadır. `dataset/` klasörü 12 PKLot fotoğrafı, 37 park alanının koordinatları, gerçek doluluk etiketleri ve fareyle ROI seçim aracını içerir. Sayısal başarı hedefleri henüz kabul edilmiş deneysel sonuçlar değildir.

## Hızlı başlangıç

### Kolay Tek Tık Kurulum (Windows — Python kurulu olmasa bile çalışır)
1. **`kurulum.bat`** dosyasına çift tıkla *(Python 3.11, GPU/CPU PyTorch, YOLO, OpenCV ve GUI'yi otomatik kurar, isterse masaüstüne kısayol ekler)*.
2. **`baslat.bat`** dosyasına çift tıkla *(masaüstü uygulaması doğrudan açılır)*.

### Manuel Kurulum ve Komut Satırı
```bash
python -m pip install -r requirements.txt

# 1) Çoklu kamera (MetaPKLot: PKLot + CNRPark-EXT) veri seti ve test videosunu indir
python dataset/prepare_multicamera.py

# 2) Evrensel çoklu-kamera sınıflandırıcıyı eğit (models/spot_classifier.pt)
python tests/train_spot_classifier.py

# 3) Masaüstü arayüzünü (GUI) aç — tek tıkla fotoğraf/video/kamera analizi ve ROI çizimi
python app.py   # veya Windows'ta baslat.bat dosyasına çift tıkla

# Alternatif: komut satırından çalıştır (boş referans gerekmez!)
python detector/main.py --source dataset/images/2012-12-11_17_06_09.jpg --auto-spots   # ROI'siz BOŞ+DOLU tarama
python detector/main.py --source dataset/images/2012-12-11_17_06_09.jpg --cnn
python detector/main.py --source dataset/videos/carPark.mp4 --rois dataset/videos/carPark_rois.json --hybrid
python detector/main.py --source dataset/videos/carPark.mp4 --auto   # ROI'siz otomatik araç sayımı
```

Kendi otoparkının (fotoğraf, `.mp4` video veya canlı kamera `0`) koordinatlarını seçmek için:

```bash
python dataset/roi_selector.py --image otopark_videosu.mp4 --output dataset/kendi_rois.json
```

Sol tuşla dikdörtgen çiz, `p` ile 4-köşe eğik çokgen (poligon) moduna geç, `s` ile kaydet, `q` ile çık.
Kurulum, JSON formatı, gerçek etiketler ve test komutları için
[veri seti açıklamasına](dataset/README.md) bak.

## Evrensel Çoklu-Kamera Ölçüm Sonuçları (4 Hiç Görülmemiş Kamera)

Model 8 farklı kamera (PKLot PUCPR/UFPR05 + CNRPark-EXT cam1–6, 17.475 park yeri) ile eğitilmiş ve **eğitimde hiç görülmeyen 4 ayrı kamerada** (PKLot UFPR04 + CNRPark-EXT cam7–9, toplam 66 fotoğraf, 3.042 park yeri, Güneşli/Bulutlu/Yağmurlu) boş referans fotoğrafı olmadan ölçülmüştür (`python tests/benchmark_universal.py`):

| Yöntem | UFPR04 Doğruluk | 4 Yeni Kamera Toplam | Yanlış Boş | Ort. Sayım Hatası | Hız (RTX 3050) |
|---|---|---|---|---|---|
| OpenCV Kenar Oranı (referanssız) | %85.19 | %73.24 | 780 | 11.91 | ~72 FPS |
| YOLO11s-seg (Zero-Shot) | %84.72 | %94.25 | 156 | 2.35 | ~11 FPS |
| **Çoklu-Kamera CNN (`--cnn`)** | **%99.77** | **%98.29** | **22** | **0.36** | **~50 FPS** |
| **Hibrit CNN + YOLO (`--hybrid`)** | **%99.77** | **%98.26** | **25** | **0.41** | **~9–18 FPS** |

> Hibrit (`--hybrid`) ve otomatik (`--auto`) modlar ilk karede kamera açısını otomatik algılar: normal CCTV açılarında `yolo11s-seg.pt`, kuşbakışı/drone açılarında ise `yolo11s-obb.pt` modeline geçer.

## Kullanılması planlanan teknolojiler

- Python
- OpenCV (`cv2`)
- NumPy
- Video kaydı, webcam veya IP kamera görüntüsü

## Planlanan yöntem

1. Park alanlarını ilgi bölgeleri (ROI) olarak işaretlemek ve koordinatlarını kaydetmek.
2. Görüntüyü gri tona dönüştürmek.
3. Gaussian bulanıklaştırma ile gürültüyü azaltmak.
4. Uyarlamalı eşikleme uygulamak.
5. Her ROI içindeki piksel yoğunluğunu ölçerek dolu/boş kararı vermek.
6. Alanların durumunu renkli çerçevelerle göstermek ve boş yer sayısını hesaplamak.

Karar eşiğinin değeri ve yönü örnek dolu ve boş alanlarla belirlenecek; farklı ışık ve gölge koşullarında doğrulanacaktır.

## Geliştirme aşamaları

| Aşama | Beklenen çıktı |
|---|---|
| Sabit fotoğraf | ROI koordinatları ve fotoğraf üzerinde doluluk tespiti |
| Video | Kare bazında güncellenen doluluk durumu ve boş yer sayacı |
| Simülasyon ve test | Işık, gölge ve hareket senaryoları için ölçüm tablosu |
| Canlı kamera | Kamera akışında çalışan prototip ve kurulum açıklaması |

## Başarı ölçütleri

- **Doluluk doğruluğu:** Doğru sınıflandırılan park alanı sayısının değerlendirilen toplam alan sayısına oranı.
- **Boş yer sayım hatası:** Tahmin edilen ve gerçek boş yer sayıları arasındaki mutlak fark.
- **İşlem süresi:** Kare başına ortalama işlem süresi.
- **Kare hızı:** Video ve canlı kamera aşamalarında saniyede işlenen kare sayısı.

Gerçek doluluk etiketleri elle hazırlanacaktır. Sayısal başarı ve performans değerleri testler tamamlandıktan sonra raporlanacaktır.

## Kaynaklar

1. OpenCV. [Smoothing Images](https://docs.opencv.org/4.x/d4/d13/tutorial_py_filtering.html).
2. OpenCV. [Image Thresholding](https://docs.opencv.org/4.x/d7/d4d/tutorial_py_thresholding.html).
3. OpenCV. [Getting Started with Videos](https://docs.opencv.org/4.x/dd/d43/tutorial_py_video_display.html).
4. de Almeida ve diğerleri (2015). *PKLot - A robust dataset for parking lot classification*. Expert Systems with Applications, 42(11), 4937-4949. [DOI: 10.1016/j.eswa.2015.02.009](https://doi.org/10.1016/j.eswa.2015.02.009).

PKLot'un UFPR04 bölümünden 12 örnek fotoğraf bu depoda kullanılmıştır. Görüntü ve etiketlerin kaynakları, lisansı ve dönüşüm adımları [dataset/SOURCES.md](dataset/SOURCES.md) içinde açıklanır. Projedeki yöntem OpenCV ile ROI içi piksel sayımıdır; PKLot makalesindeki modelin uygulandığı iddia edilmez.
