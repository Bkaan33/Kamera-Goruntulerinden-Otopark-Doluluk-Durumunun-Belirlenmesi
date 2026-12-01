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

Ölçüm tarihi: Aralık 2026. Seçilen ayarlar: eğik çokgen ROI (`dataset/rois_poligon.json`) ve **boş referansla karşılaştırma** (doku farkı eşiği **0.05**, ayar fotoğraflarında seçildi). Boş referans, ayar setindeki tamamen boş yağmurlu fotoğraftır (`2012-12-08_19_00_15.jpg`); eşik seçimi ve ölçümden çıkarılmıştır. 18 numaralı park yeri ağaç tepesinin altında kaldığı için **izlenmiyor** olarak işaretlenmiştir (aşağıya bakın); tablo izlenen 36 yeri sayar. Süreler 1280×720 karede, bulut ortamında ölçülmüştür.

| Senaryo | Görüntü sayısı | Doğruluk | Ort. sayım hatası | Yanlış boş | Ort. süre (ms) |
|---|---|---|---|---|---|
| S1 (güneşli) | 3 | %89.8 | 3.67 | 0 | ~9 |
| S2 | – | ölçülmedi | | | |
| S3 | – | ölçülmedi | | | |
| S4 (bulutlu + yağmurlu) | 6 | %92.6 | 2.33 | 6 | ~9 |
| S5 | – | ölçülmedi | | | |
| S6 | – | ölçülmedi | | | |
| S7 | – | ölçülmedi (video yok) | | | |
| **Toplam (test)** | **9** | **%91.7** | **2.78** | **6** | **~9** |

Test setinde izlenen 324 park yeri kararından 27'si hatalıdır: 6 yanlış boş, 21 yanlış dolu. 18 numaralı yer de sayılırsa (37 yer, 333 karar) doğruluk **%90.1**'dir. Hava durumuna göre (36 yer): güneşli %89.8, bulutlu %89.8, yağmurlu %95.4. Aynı ölçüm Kutay'ın dizüstü bilgisayarında ~10 ms/kare sürmüştür.

**Çapraz doğrulama (ek kontrol):** Ayar seti sadece 3 fotoğraf olduğu için, her fotoğraf sırayla dışarıda bırakılıp eşik kalan fotoğraflarda seçilerek ölçüm tekrarlanmıştır (referans fotoğrafı hariç 11 fotoğraf). Doğruluk 37 yerde %89.7, izlenen 36 yerde %90.9 çıkmıştır; her turda seçilen eşik 0.05–0.07 arasındadır. Bu, 0.05 eşiğinin tesadüf olmadığını gösterir.

**S8 (hatalı giriş):** Olmayan fotoğraf, olmayan video, açılamayan kamera, eksik ROI dosyası, bozuk JSON ve okunamayan referans fotoğrafı denendi. Hepsinde program çökmeden açıklayıcı bir hata mesajı verip çıkış kodu 1 ile sonlandı. ✅

### Kabul ölçütleriyle karşılaştırma

| Ölçüt | Hedef | Ölçülen | Durum |
|---|---|---|---|
| S1 doğruluk | ≥ %95 | %89.8 | ❌ |
| S4 doğruluk | ≥ %85 | %92.6 | ✅ |
| Ortalama sayım hatası | ≤ 1 alan | 2.78 alan | ❌ |
| İşlem süresi (720p) | ≤ 100 ms | ~9–10 ms | ✅ |
| Hatalı girişler (S8) | Çökmez | Çökmedi | ✅ |

### Denenen yöntemler

Her satırda eşik sadece ayar fotoğraflarına göre seçilmiştir (`python tests/run_all.py --compare`). Referanslı satırda referans fotoğrafı ayar setinden çıkarıldığı için ayar doğruluğu 2 fotoğraftan hesaplanmıştır.

| Varyant | Eşik | Ayar | Test (37 yer) | Test (izlenen 36 yer) |
|---|---|---|---|---|
| Dikdörtgen ROI, kenar oranı (`rois.json`) | 0.23 | %87.4 | %82.3 | %82.7 |
| Dikdörtgen + medyan 5 | 0.24 | %87.4 | %81.4 | %81.2 |
| Eğik çokgen ROI | 0.24 | %88.3 | %82.6 | %83.0 |
| Eğik çokgen + medyan 5 | 0.26 | %89.2 | %83.8 | %84.0 |
| **Eğik çokgen + boş referans (seçilen)** | **0.05** | **%93.2** | **%90.1** | **%91.7** |

**Kenar oranı yöntemi** (ilk plan): ön işlenmiş görüntüdeki beyaz piksel oranı eşikle karşılaştırılır. En iyi hâli %83.8 test doğruluğu, 32 yanlış boş verdi. Hataların çoğu her fotoğrafta aynı park yerlerinde tekrar ediyordu: kaldırım ve çim kenarındaki yerler boşken "dolu", koyu renkli araçlar ve ağacın örttüğü araçlar "boş" çıkıyordu.

**Boş referans yöntemi:** Her park yerinin gri ton değişkenliği, aynı kameradan çekilmiş boş otopark fotoğrafındaki aynı park yeriyle karşılaştırılır. Kaldırım, çim ve ağaç gibi her zaman orada olan dokular referansta da bulunduğu için birbirini götürür; koyu araçlar da asfalttan farklı olduğu için yakalanır.

**İzlenmeyen park yeri:** 18 numaralı yer, kenar oranı ve referans yöntemlerinin ikisinde de her fotoğrafta yanlış sınıflanıyordu (referans yönteminde 6 fotoğrafın 5'inde). Boş referans fotoğrafında bu yerin alanının yaklaşık %48'i ağaç tepesiyle kaplıdır (`python dataset/yaprak_orani.py`); araç kameradan görünmez. Gerçek sistemlerde kurulum sırasında görünmeyen yerler işaretlenir; bu yer de ROI dosyasında `"visible": false` yapılmış, gri çizilir ve boş yer sayacına katılmaz ("Boş: X / 36"). Bu karar etiketlere değil, referans fotoğraftaki görünürlüğe dayanır. Yaprak oranı %35 olan 34 numaralı yer izlenmeye devam eder.

**Öğrenen model (isteğe bağlı, `--model`):** Elle tek bir eşik koymak yerine beş ölçümü (doku, kenar oranı, parlaklık, renk ortalaması ve renk sapmasının boş referansa göre farkları) birlikte kullanan küçük bir lojistik regresyon modeli eğitilmiştir (`python tests/model_egit.py`, sadece NumPy). Model ayrı bir test seti bırakmadan 11 fotoğrafın hepsiyle eğitildiği için başarısı **fotoğraf bazında çapraz doğrulama** ile ölçülmüştür: her fotoğraf, o fotoğrafı hiç görmemiş modelle değerlendirilir.

| Yöntem (izlenen 36 yer, 11 fotoğraf, çapraz doğrulama) | Doğruluk | Yanlış boş | Yanlış dolu |
|---|---|---|---|
| Doku farkı, eşik 0.05 (varsayılan) | %92.4* | 7 | 23 |
| Öğrenen model (düzenleme 1.0) | **%94.2** | 12 | 11 |

\* Sabit 0.05 eşiğiyle aynı 11 fotoğrafta (eşik, ayar setinden seçildiği için bu satır tam bağımsız değildir). Eşik her turda yeniden seçildiğinde %90.9.

Model toplam hatayı 30'dan 23'e indirir (%92.4 → %94.2); ıslak zeminli boş otopark (`2012-12-22_19_20_16`) ve önünde çalı olan araç gibi hataları düzeltir. Düzenleme gücü 0.1–10 arasında değiştirildiğinde sonuç %93.4–94.2 arasında kalır. Bedeli: test planına göre en kötü hata türü olan **yanlış boş** 7'den 12'ye çıkar. Ayrıca 11 fotoğrafın hepsi aynı kameradandır; farklı bir otopark veya kamerada model yeniden eğitilmelidir. Bu nedenlerle varsayılan yöntem doku eşiği olarak bırakılmış, model seçenek olarak eklenmiştir. Model eğitimde gördüğü fotoğraflarda neredeyse hatasız göründüğünden, gözle kontrol için `python tests/model_egit.py --gorsel` ile her fotoğrafı onu görmemiş modelle çizdirin (`sonuclar/model_cv/`).

**Denenip kullanılmayanlar:**
- *Yüksek frekanslı doku (gölgeye dayanıklılık için):* Ayar setinde boş güneşli fotoğraf olmadığı için eşik ayarlanamadı; sonuç %72–75'e düştü.
- *Birden fazla boş referans (karedeki ışığa en yakın olanı seçmek):* Çapraz doğrulamada %88.3 ile tek referanstan (%89.7) kötü çıktı. Elde sadece 4 boş fotoğraf var ve bunlardan yalnızca biri güneşli; yöntem daha fazla boş fotoğrafla yeniden denenmelidir.

### Gözlenen hata kaynakları

- **Güneşli havada ağaç gölgeleri:** Referans fotoğraf yağmurlu ve gölgesizdir. Güneşli boş fotoğrafta (`2012-12-24_18_25_14.jpg`) ağaç gölgesi düşen 11 boş park yeri "dolu" sayılmıştır; 21 yanlış dolu hatanın yarısından fazlası bu tek fotoğraftandır.
- **Islak zemin ve akşam ışığı:** Su birikintileri ve ıslak asfalt doku oluşturur; bu fotoğraflardaki yanlış dolu kararların puanları eşiğin hemen üstündedir (0.051–0.073).
- **Ağaç arkasındaki araçlar:** Sağdaki ve soldaki ağaçların yaprakları aracın bir kısmını örttüğünde karar güvenilmezdir.
- **Etiketlenmemiş araçlar:** Fotoğraflardaki bazı araçlar (ör. ağaçların arkasında, yol kenarında) PKLot'un etiketlediği 37 yerin dışındadır; sistem bu araçlara bakmaz. Bu bir hata değil, ROI kapsamıdır.

### Sonraki adımlar için öneriler

- Farklı ışık koşullarında (güneşli öğlen, akşam, ıslak zemin) daha fazla boş otopark fotoğrafı toplayıp çoklu referans yöntemini yeniden denemek. Bu, gölge ve ıslak zemin hatalarını doğrudan hedefler.
- Daha fazla etiketli fotoğrafla öğrenen modeli yeniden eğitip ayrı bir test setinde ölçmek; o zaman varsayılan yöntem olarak değerlendirilebilir.
- Kamera konumu değiştiğinde ROI, boş referans ve görünmeyen yerler birlikte yeniden belirlenmelidir (`roi_selector.py`, `yaprak_orani.py`).
- S2, S3, S5–S7 için ekip kendi görüntülerini çekmeli.
