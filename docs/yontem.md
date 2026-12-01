# Yöntem Açıklaması ve Kaynak Planı (İP 3)

Sorumlu: Kutay KAYA

Bu doküman, park alanlarının doluluk durumunu belirlemek için izlenecek görüntü işleme adımlarını, kullanılacak araçları ve teknik kaynakları açıklar. Ön işleme adımlarındaki parametreler `src/preprocessing.py` içindeki mevcut uygulamayla uyumludur.

## Kullanılan araçlar

| Araç | Kullanım amacı |
|---|---|
| Python 3 | Ana geliştirme dili |
| OpenCV (`opencv-python`) | Görüntü/video okuma, filtreleme, eşikleme, morfolojik işlemler, çizim |
| NumPy | Piksel dizileri ve sayısal hesaplamalar |
| cvzone | Ekrana metin/çerçeve yazdırma gibi yardımcı görselleştirme işlemleri (planlanan) |

## İşlem hattı

```
Görüntü girişi → ROI'lerin yüklenmesi → Ön işleme → ROI bazında doluluk kararı → Sayaç ve görselleştirme
```

### 1. Görüntü girişi

- Sabit fotoğraf: `cv2.imread`
- Video ve canlı kamera (webcam / IP kamera): `cv2.VideoCapture`

Tüm kaynaklar aynı kare işleme fonksiyonuna verilir; böylece geliştirme aşamaları (fotoğraf → video → kamera) arasında işlem hattı değişmez.

### 2. ROI (ilgi bölgesi) tanımlama

Park alanları `dataset/roi_selector.py` ile fareyle bir defaya mahsus işaretlenir (`cv2.setMouseCallback`) ve JSON olarak kaydedilir. Program her çalıştığında koordinatları bu dosyadan okur. Kamera sabit olduğu sürece ROI'lerin yeniden işaretlenmesi gerekmez.

ROI dosyası formatı (`dataset/rois.json`):

```json
{"spots": [{"id": 0, "x": 18, "y": 396, "width": 90, "height": 96}, ...]}
```

`(x, y)` park yerinin sol üst köşesi, `width` ve `height` genişlik ve yüksekliğidir (piksel). Her park yeri için isteğe bağlı bir `points` alanı eğik park yerinin köşelerini verebilir. `points` varsa beyaz pikseller sadece bu çokgenin içinde sayılır. PKLot'ta park yerleri eğik olduğundan dikdörtgenler komşu araçları da içine alıyordu; `dataset/rois_poligon.json` kaynak annotasyonlardaki çokgenleri içerir ve varsayılan ROI dosyasıdır (`dataset/make_polygon_rois.py` ile üretilir).

### 3. Ön işleme (`preprocess_image`)

| Adım | OpenCV fonksiyonu | Parametre | Amaç |
|---|---|---|---|
| Gri tonlama | `cv2.cvtColor` | `COLOR_BGR2GRAY` | Renk bilgisini atıp tek kanala indirmek, işlem yükünü azaltmak |
| Gaussian bulanıklaştırma | `cv2.GaussianBlur` | 3×3 çekirdek, σ = 1 | Sensör gürültüsünü azaltmak [1] |
| Uyarlamalı eşikleme | `cv2.adaptiveThreshold` | Gaussian yöntemi, ters ikili, blok boyutu 25, C = 16 | Eşiği her bölge için yerel olarak hesaplayarak ışık farklarından etkilenmemek [2] |
| Genişletme | `cv2.dilate` | 3×3 çekirdek, 1 iterasyon | Araç kenarlarını kalınlaştırıp belirginleştirmek |

Ters ikili eşikleme sonucunda kenar ve doku içeren bölgeler (araçlar) beyaz, düz zemin siyah görünür.

Detector, bu çıktıya ek olarak 5×5 **medyan filtre** (`cv2.medianBlur`) uygular; tek tük beyaz noktalar temizlenir. `--median 0` ile kapatılabilir. Ön işleme kodunun kendisi (`src/preprocessing.py`) değiştirilmemiştir.

### 4. Doluluk kararı

Her ROI için işlenmiş görüntüdeki beyaz piksel sayısı `cv2.countNonZero` ile hesaplanır ve ROI alanına oranlanır:

```
doluluk_orani = beyaz_piksel_sayisi / roi_alani
doluluk_orani > esik  →  DOLU
doluluk_orani ≤ esik  →  BOŞ
```

Sabit piksel sayısı yerine oran kullanılması, kararın görüntü çözünürlüğünden ve ROI boyutundan bağımsız olmasını sağlar.

Bu yöntemin eşiği **0.26**'dır (PKLot UFPR04'ün 3 ayar fotoğrafında seçildi). Test fotoğraflarında dolu alanların oran medyanı 0.38, boş alanlarınki 0.14'tür. Referans fotoğrafı yoksa (`--no-reference`) bu yöntem kullanılır.

### 4b. Boş referansla karşılaştırma (varsayılan)

Kenar oranı yönteminde bazı park yerleri her fotoğrafta aynı şekilde yanlış sınıflanıyordu: kaldırım ve çim kenarındaki yerler boşken "dolu", koyu renkli araçlar "boş" çıkıyordu. Bunun için aynı kameradan çekilmiş **tamamen boş otopark fotoğrafı** referans olarak kullanılır. ROI dosyasında `reference_image` alanı bu fotoğrafı gösterir.

Her park yeri için:

```
doku = gri ton standart sapması (park yeri içinde) / görüntünün medyan parlaklığı
fark = doku(şu anki kare) − doku(boş referans)
fark > 0.05  →  DOLU
```

Medyan parlaklığa bölmek, iki fotoğraf arasındaki genel ışık farkını dengeler. Kaldırım, çim ve ağaç gibi kalıcı dokular referansta da bulunduğu için farkta birbirini götürür. Eşik 0.05, ayar setinin dolu fotoğraflarında seçildi. Bu yöntem test doğruluğunu %83.8'den %90.1'e çıkarmıştır. Sınırlaması: referans tek bir ışık koşulunu temsil eder; güneşli havada ağaç gölgeleri boş yerleri "dolu" gösterebilir. Kamera konumu değişirse ROI ile birlikte referans da yeniden çekilmelidir.

### 4c. İzlenmeyen park yerleri

Ağaç tepesi gibi kalıcı bir engelin altında kalan park yerleri kameradan görünmez; bu yerlerde hiçbir yöntem güvenilir karar veremez. ROI dosyasında böyle bir yer `"visible": false` ile işaretlenir: durumu "bilinmiyor" olarak döner, gri çizilir ve boş yer sayacına katılmaz. Karar için `dataset/yaprak_orani.py`, boş referans fotoğrafta her park yerinin yaprakla kaplı oranını ölçer. PKLot UFPR04'te 18 numaralı yer (%48 kaplı) izlenmemektedir.

### 4d. Öğrenen model (isteğe bağlı)

`--model` seçeneği ile karar, tek bir eşik yerine küçük bir **lojistik regresyon** modeliyle verilir. Model her park yeri için beş ölçümün boş referansa göre farkını kullanır: doku, kenar oranı, parlaklık, renk ortalaması (Lab a/b) ve renk sapması. Çıktısı dolu olma olasılığıdır; 0.5'in üstü DOLU sayılır. Model `tests/model_egit.py` ile NumPy kullanılarak eğitilir ve `dataset/model.json` dosyasına kaydedilir; çalışırken ek kütüphane gerekmez. Fotoğraf bazında çapraz doğrulamada %94.2 doğruluk verir (aynı fotoğraflarda doku eşiği %92.4), ancak yanlış boş sayısını artırır ve sadece bu kamera için eğitilmiştir (ayrıntı: `docs/test_plani.md`).

### 5. Sayaç ve görselleştirme

- Boş alanlar yeşil, dolu alanlar kırmızı çerçeve ile çizilir.
- Toplam boş yer sayısı ekranda metin olarak gösterilir ("Boş: 7 / 20" gibi).

### 6. Video ve kamerada kararlılık

Video ve canlı kamerada, geçen bir yaya veya anlık ışık değişimi tek bir karede yanlış karara yol açabilir. Bunu önlemek için her alanın durumu son N karedeki kararların çoğunluğuna göre belirlenir.

### 7. Hata yönetimi

Aşağıdaki durumlarda program çökmek yerine anlaşılır bir mesaj vererek sonlanır veya devam eder:

- Görüntü/video dosyasının bulunamaması
- Kameranın açılamaması
- ROI dosyasının eksik veya bozuk olması
- Video akışından boş kare gelmesi

## Uygulanan iyileştirmeler

İlk planda öneri olarak yazılan medyan filtre, eğik çokgen ROI ve boş referansla karşılaştırma ölçülerek denenmiştir. Test doğruluğu %82.3'ten (dikdörtgen ROI, kenar oranı) %90.1'e (çokgen ROI, boş referans) çıkmıştır; görünmeyen 18 numaralı yer izlenmediğinde izlenen 36 yerde %91.7'dir (ayrıntı: `docs/test_plani.md`, "Denenen yöntemler").

## Kaynaklar

README'deki numaralandırma korunmuş ve devam ettirilmiştir.

1. OpenCV. *Smoothing Images*. https://docs.opencv.org/4.x/d4/d13/tutorial_py_filtering.html
2. OpenCV. *Image Thresholding*. https://docs.opencv.org/4.x/d7/d4d/tutorial_py_thresholding.html
3. OpenCV. *Getting Started with Videos*. https://docs.opencv.org/4.x/dd/d43/tutorial_py_video_display.html
4. de Almeida ve diğerleri (2015). *PKLot – A robust dataset for parking lot classification*. Expert Systems with Applications, 42(11), 4937–4949. https://doi.org/10.1016/j.eswa.2015.02.009
5. OpenCV. *Morphological Transformations*. https://docs.opencv.org/4.x/d9/d61/tutorial_py_morphological_ops.html
6. OpenCV. *Mouse as a Paint-Brush*. https://docs.opencv.org/4.x/db/d5b/tutorial_py_mouse_handling.html
7. NumPy Documentation. https://numpy.org/doc/stable/
8. R. C. Gonzalez, R. E. Woods. *Digital Image Processing*. Pearson.
