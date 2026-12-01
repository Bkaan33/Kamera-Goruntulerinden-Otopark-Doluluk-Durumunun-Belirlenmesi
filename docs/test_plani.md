# Test ve Kabul Planı (İP 6)

Sorumlu: Kutay KAYA

Bu doküman, sistemin nasıl test edileceğini, hangi metriklerin ölçüleceğini ve sistemin hangi koşullarda kabul edilmiş sayılacağını tanımlar. Kabul ölçütleri **hedeftir**; sabit fotoğraf aşamasının ölçülen sonuçları en alttaki "Sonuçlar" bölümündedir.

## Test verisi

- PKLot UFPR04 kamerasından 12 fotoğraf, 37 park alanı (`dataset/`, Berke Kaan KAÇAR) [4]: güneşli, bulutlu ve yağmurlu havadan 4'er fotoğraf
- İleride ekip tarafından çekilecek fotoğraf ve videolar (S2, S3, S5–S7 için)

Gerçek dolu/boş etiketleri kaynak annotasyonlardan alınmıştır ve `dataset/labels/` klasöründedir. `dataset/manifest.json` her hava grubunun ilk fotoğrafını **ayar** (calibration, 3 fotoğraf), kalanları **test** (9 fotoğraf) olarak ayırır. Eşik ve diğer ayarlar sadece ayar fotoğraflarında seçilir; raporlanan başarı sadece test fotoğraflarından hesaplanır. Aynı fotoğraflarda hem ayar yapıp hem ölçülseydi sonuç olduğundan iyi çıkardı.

### Etiket dosyası formatı

Etiket dosyası ile sistem çıktısı aynı formattadır; değerlendirme scripti ikisini karşılaştırır.

```json
{
  "image": "otopark_01.jpg",
  "scenario": "S1",
  "spots": [
    {"id": 0, "occupied": true},
    {"id": 1, "occupied": false}
  ]
}
```

`id` değerleri ROI dosyasındaki park alanı sırasıyla aynıdır.

## Ölçülecek metrikler

| Metrik | Tanım |
|---|---|
| Doğruluk | Doğru sınıflandırılan alan sayısı / toplam alan sayısı |
| Sayım hatası | \|tahmin edilen boş alan sayısı − gerçek boş alan sayısı\|, görüntüler üzerinden ortalama |
| İşlem süresi | Kare başına ortalama işlem süresi (ms), `time.perf_counter` ile |
| Kare hızı | Saniyede işlenen kare sayısı (FPS) |

Ek olarak dolu alanın "boş" sanılması (yanlış boş) ayrıca raporlanır; çünkü sürücüyü dolu yere yönlendirmek, boş alanı dolu göstermekten daha rahatsız edici bir hatadır.

## Test senaryoları

| No | Senaryo | Amaç |
|---|---|---|
| S1 | Normal gün ışığı | Temel performansı ölçmek |
| S2 | Bina veya ağaç gölgesinin park alanlarına düşmesi | Gölgenin yanlış "dolu" kararına yol açıp açmadığını görmek |
| S3 | Aracın gölgesinin komşu boş alana düşmesi | Komşu alan etkisini ölçmek |
| S4 | Bulutlu / yağmurlu hava | Düşük kontrast koşulunu test etmek |
| S5 | Akşam / düşük ışık | Karanlıkta eşiklemenin davranışını görmek |
| S6 | Güneş parlaması / yansıma | Aşırı parlak bölgelerin etkisini ölçmek |
| S7 | Alandan geçen yaya veya araç (video) | Zamansal kararlılığı test etmek |
| S8 | Hatalı giriş (olmayan dosya, açılamayan kamera, eksik ROI dosyası) | Hata yönetimini doğrulamak |

## Kabul ölçütleri (hedef)

| Ölçüt | Hedef |
|---|---|
| Normal ışıkta (S1) doğruluk | ≥ %95 |
| Gölge, hava ve ışık senaryolarında (S2–S6) doğruluk | ≥ %85 |
| Ortalama sayım hatası | ≤ 1 alan / görüntü |
| 720p karede işlem süresi | ≤ 100 ms (≥ 10 FPS), standart dizüstü bilgisayarda |
| Hatalı girişler (S8) | Program çökmez, anlaşılır hata mesajı verir |

Hedefler, sabit fotoğraf aşamasındaki ilk ölçümlerden sonra ekipçe gözden geçirilebilir.

## Testlerin çalıştırılması

Tüm ölçüm tek komutla yapılır (depo kökünde):

```bash
python tests/run_all.py            # eşiği ayar setinde seçer, test setinde ölçer
python tests/run_all.py --compare  # tüm yöntem varyantlarını karşılaştırır
```

`run_all.py` tahminleri `sonuclar/predictions/` altına yazar ve test fotoğraflarını `tests/evaluate.py` ile değerlendirir. Tek tek çalıştırmak için:

```bash
python tests/evaluate.py --labels <etiket klasörü> --predictions <tahmin klasörü>
```

## Sonuçlar: sabit fotoğraf aşaması

Ölçüm tarihi: Aralık 2026. Seçilen ayarlar: eğik çokgen ROI (`dataset/rois_poligon.json`) ve **boş referansla karşılaştırma** (doku farkı eşiği **0.05**, ayar fotoğraflarında seçildi). Boş referans, ayar setindeki tamamen boş yağmurlu fotoğraftır (`2012-12-08_19_00_15.jpg`); eşik seçimi ve ölçümden çıkarılmıştır. Süreler 1280×720 karede, bulut ortamında ölçülmüştür.

| Senaryo | Görüntü sayısı | Doğruluk | Ort. sayım hatası | Yanlış boş | Ort. süre (ms) |
|---|---|---|---|---|---|
| S1 (güneşli) | 3 | %87.4 | 4.67 | 2 | 9.2 |
| S2 | – | ölçülmedi | | | |
| S3 | – | ölçülmedi | | | |
| S4 (bulutlu + yağmurlu) | 6 | %91.4 | 2.50 | 7 | 9.1 |
| S5 | – | ölçülmedi | | | |
| S6 | – | ölçülmedi | | | |
| S7 | – | ölçülmedi (video yok) | | | |
| **Toplam (test)** | **9** | **%90.1** | **3.22** | **9** | **~9** |

Hava durumuna göre test doğruluğu: güneşli %87.4, bulutlu %88.3, yağmurlu %94.6. Test setinde 333 park alanı kararından 33'ü hatalıdır: 9 yanlış boş, 24 yanlış dolu.

**S8 (hatalı giriş):** Olmayan fotoğraf, olmayan video, açılamayan kamera, eksik ROI dosyası ve bozuk JSON denendi. Beşinde de program çökmeden açıklayıcı bir hata mesajı verip çıkış kodu 1 ile sonlandı. ✅

### Kabul ölçütleriyle karşılaştırma

| Ölçüt | Hedef | Ölçülen | Durum |
|---|---|---|---|
| S1 doğruluk | ≥ %95 | %87.4 | ❌ |
| S4 doğruluk | ≥ %85 | %91.4 | ✅ |
| Ortalama sayım hatası | ≤ 1 alan | 3.22 alan | ❌ |
| İşlem süresi (720p) | ≤ 100 ms | ~9 ms | ✅ |
| Hatalı girişler (S8) | Çökmez | Çökmedi | ✅ |

### Denenen yöntemler

Her satırda eşik sadece ayar fotoğraflarına göre seçilmiştir (`python tests/run_all.py --compare`). Referanslı satırda referans fotoğrafı ayar setinden çıkarıldığı için ayar doğruluğu 2 fotoğraftan hesaplanmıştır.

| Varyant | Eşik | Ayar | Test (9) |
|---|---|---|---|
| Dikdörtgen ROI, kenar oranı (`rois.json`) | 0.23 | %87.4 | %82.3 |
| Dikdörtgen + medyan 5 | 0.24 | %87.4 | %81.4 |
| Eğik çokgen ROI | 0.24 | %88.3 | %82.6 |
| Eğik çokgen + medyan 5 | 0.26 | %89.2 | %83.8 |
| **Eğik çokgen + boş referans (seçilen)** | **0.05** | **%93.2** | **%90.1** |

**Kenar oranı yöntemi** (ilk plan): ön işlenmiş görüntüdeki beyaz piksel oranı eşikle karşılaştırılır. En iyi hâli %83.8 test doğruluğu, 32 yanlış boş verdi. Hataların çoğu her fotoğrafta aynı park yerlerinde tekrar ediyordu: kaldırım ve çim kenarındaki yerler boşken "dolu", koyu renkli araçlar ve ağacın örttüğü araçlar "boş" çıkıyordu.

**Boş referans yöntemi:** Her park yerinin gri ton değişkenliği, aynı kameradan çekilmiş boş otopark fotoğrafındaki aynı park yeriyle karşılaştırılır. Kaldırım, çim ve ağaç gibi her zaman orada olan dokular referansta da bulunduğu için birbirini götürür; koyu araçlar da asfalttan farklı olduğu için yakalanır. Yanlış boş sayısı 32'den 9'a indi. Eşik seçimi kararlıdır: test setinde 0.04–0.10 arasındaki her eşik %88'in üzerinde sonuç verir.

Ayrıca gölge etkisini azaltmak için yüksek frekanslı doku ölçüsü denenmiş, ancak ayar setinde boş güneşli fotoğraf olmadığı için eşik ayarlanamamış ve sonuç kötüleşmiştir (%72–75); bu yöntem kullanılmamıştır.

### Gözlenen hata kaynakları

- **Güneşli havada ağaç gölgeleri:** Referans fotoğraf yağmurlu ve gölgesizdir. Güneşli boş fotoğrafta (`2012-12-24_18_25_14.jpg`) ağaç gölgesi düşen 12 boş park yeri "dolu" sayılmıştır. 24 yanlış dolu hatanın 12'si bu tek fotoğraftandır.
- **Ağaç altı park yerleri:** Sağdaki ağaç altı yerlerde araç yaprakların arkasında kaldığında karar güvenilmezdir.
- **Tek referans:** Referans tek bir ışık koşulunu temsil eder; ışık koşulu referanstan ne kadar farklıysa hata o kadar artar (yağmurlu %94.6, güneşli %87.4).

### Sonraki adımlar için öneriler

- Her ışık koşulu için ayrı boş referans (ör. güneşli öğlen, akşam, bulutlu) kullanmak ve karede en yakın parlaklıktaki referansı seçmek. Bu, gölge hatalarını doğrudan hedefler.
- Ayar setine boş ve güneşli fotoğraflar eklemek; şu anki ayar setinde boş fotoğraf yalnızca referansın kendisidir.
- Kamera konumu değiştiğinde ROI ile birlikte boş referansın da yeniden çekilmesi gerekir; ekip kendi kamerasında bu iki dosyayı birlikte hazırlamalı.
- S2, S3, S5–S7 için ekip kendi görüntülerini çekmeli.
