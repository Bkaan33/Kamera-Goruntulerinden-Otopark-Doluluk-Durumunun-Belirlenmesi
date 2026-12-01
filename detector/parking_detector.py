"""Park alanı doluluk tespiti (Kutay KAYA).

ROI koordinatlarını okur, her park alanındaki beyaz piksel oranını hesaplar
ve dolu/boş kararı verir. Ön işleme için src/preprocessing.py kullanılır.

ROI dosyası (dataset/rois.json) formatı:
    {
      "spots": [
        {"id": 0, "x": 40, "y": 60, "width": 107, "height": 48},
        {"id": 1, "x": 160, "y": 60, "width": 107, "height": 48}
      ]
    }
Koordinatlar piksel cinsindendir; (x, y) park yerinin sol üst köşesidir.
Aynı kamera açısı ve görüntü boyutu için geçerlidir.

İsteğe bağlı "points" alanı eğik park yerinin köşelerini verir:
    {"id": 0, "x": 18, "y": 396, "width": 90, "height": 96,
     "points": [[x1, y1], [x2, y2], [x3, y3], [x4, y4]]}
"points" varsa sayım sadece bu çokgenin içinde yapılır; yoksa dikdörtgenin
tamamı kullanılır. dataset/rois_poligon.json bu biçimdedir.

İsteğe bağlı "visible": false, kameradan görünmeyen (ör. ağaç tepesinin altında
kalan) park yerini işaretler. Bu yerin durumu "bilinmiyor" (occupied: None)
olarak döner, gri çizilir ve boş yer sayacına katılmaz.

İki karar yöntemi vardır:
  1. Kenar oranı (varsayılan): ön işlenmiş görüntüde beyaz piksel oranı > eşik → DOLU.
  2. Boş referansla karşılaştırma: ROI dosyasında "reference_image" (aynı kameradan,
     tamamen boş otopark fotoğrafı) varsa veya referans verilirse, her park yerinin
     gri ton değişkenliği (standart sapma / görüntünün medyan parlaklığı) boş
     referanstaki aynı park yerininkiyle karşılaştırılır. Fark > doku eşiği → DOLU.
     Kaldırım, çim ve ağaç gibi her zaman orada olan dokular referansta da
     bulunduğu için birbirini götürür; koyu renkli araçlar da yakalanır.
"""

import json
import sys
from collections import deque
from pathlib import Path

import cv2
import numpy as np

# Ön işleme src/preprocessing.py içinde (Furkan TAŞKIRAN)
PREPROCESSING_KLASORU = Path(__file__).resolve().parent.parent / "src"
sys.path.insert(0, str(PREPROCESSING_KLASORU))
from preprocessing import preprocess_image  # noqa: E402

DATASET_KLASORU = Path(__file__).resolve().parent.parent / "dataset"
VARSAYILAN_ROI_DOSYASI = DATASET_KLASORU / "rois_poligon.json"
if not VARSAYILAN_ROI_DOSYASI.exists():
    VARSAYILAN_ROI_DOSYASI = DATASET_KLASORU / "rois.json"

# Beyaz piksel oranı bu değerin üzerindeyse alan DOLU sayılır.
# 0.26 ve medyan 5, PKLot UFPR04 ayar (calibration) fotoğraflarında
# eğik çokgen ROI'lerle seçildi (bkz. docs/test_plani.md, tests/run_all.py).
VARSAYILAN_ESIK = 0.26

# Boş referans yönteminde doku farkı eşiği. 0.05, PKLot UFPR04'ün dolu ayar
# fotoğraflarında seçildi (bkz. docs/test_plani.md).
VARSAYILAN_DOKU_ESIK = 0.05

# Eşiklemeden sonra küçük beyaz noktaları temizleyen medyan filtre çekirdeği.
# 0 verilirse uygulanmaz.
VARSAYILAN_MEDYAN = 5


class ROIHatasi(Exception):
    """ROI dosyası okunamadığında veya geçersiz olduğunda fırlatılır."""


def load_rois(yol=VARSAYILAN_ROI_DOSYASI):
    """dataset/rois.json dosyasını okur, her alan için {"id", "x", "y", "width", "height"} döndürür."""
    yol = Path(yol)
    if not yol.exists():
        raise ROIHatasi(f"ROI dosyası bulunamadı: {yol}")

    try:
        with open(yol, encoding="utf-8") as f:
            ham = json.load(f)
    except (OSError, ValueError) as e:
        raise ROIHatasi(f"ROI dosyası okunamadı ({yol.name}): {e}") from e

    alanlar = ham.get("spots") if isinstance(ham, dict) else ham
    if not isinstance(alanlar, list) or not alanlar:
        raise ROIHatasi(f"ROI dosyasında 'spots' listesi yok veya boş: {yol}")

    rois, gorulen_idler = [], set()
    for i, a in enumerate(alanlar):
        try:
            roi = {"id": a.get("id", i), "x": int(a["x"]), "y": int(a["y"]),
                   "width": int(a["width"]), "height": int(a["height"])}
        except (KeyError, TypeError, ValueError, AttributeError):
            raise ROIHatasi(f"{i}. alanda id/x/y/width/height eksik veya hatalı: {a}") from None
        if roi["width"] <= 0 or roi["height"] <= 0:
            raise ROIHatasi(f"{i}. alanın genişlik/yüksekliği pozitif olmalı: {a}")
        gorunur = a.get("visible", True)
        if not isinstance(gorunur, bool):
            raise ROIHatasi(f"{i}. alanın 'visible' değeri true/false olmalı: {gorunur}")
        roi["visible"] = gorunur
        if roi["id"] in gorulen_idler:
            raise ROIHatasi(f"Aynı id birden fazla kez kullanılmış: {roi['id']}")
        gorulen_idler.add(roi["id"])
        if "points" in a:
            try:
                noktalar = np.array(a["points"], dtype=np.int32).reshape(-1, 2)
            except (TypeError, ValueError):
                raise ROIHatasi(f"{i}. alanın 'points' değeri hatalı: {a['points']}") from None
            if len(noktalar) < 3:
                raise ROIHatasi(f"{i}. alanın çokgeni en az 3 köşe içermeli.")
            roi["points"] = noktalar
        rois.append(roi)
    return rois


def referans_yolu(roi_yolu):
    """ROI dosyasındaki "reference_image" alanını (dosyaya göre göreli) çözer; yoksa None."""
    try:
        with open(roi_yolu, encoding="utf-8") as f:
            ham = json.load(f)
    except (OSError, ValueError):
        return None
    ad = ham.get("reference_image") if isinstance(ham, dict) else None
    return (Path(roi_yolu).resolve().parent / ad) if ad else None


def referans_oku(yol):
    goruntu = cv2.imread(str(yol))
    if goruntu is None:
        raise ROIHatasi(f"Boş referans fotoğrafı okunamadı: {yol}")
    return goruntu


def kose_noktalari(roi):
    """Çizim için köşeler: çokgen varsa onun, yoksa dikdörtgenin köşeleri."""
    if "points" in roi:
        return roi["points"]
    x, y, w, h = roi["x"], roi["y"], roi["width"], roi["height"]
    return np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], dtype=np.int32)


class ParkingDetector:
    """Her karede park alanlarının doluluğunu belirler.

    gecmis > 1 verilirse (video/kamera), her alanın kararı son N karedeki
    kararların çoğunluğuna göre verilir; anlık titremeler engellenir.
    """

    def __init__(self, rois, esik=None, gecmis=1, medyan=VARSAYILAN_MEDYAN, referans=None):
        self.rois = rois
        self.medyan = medyan
        self._maskeler = {}
        self._gecmis = {r["id"]: deque(maxlen=gecmis) for r in rois}
        self._kontrol_edilen_boyut = None
        self._referans_doku = None
        if referans is not None:
            self._referans_doku = self._doku_hesapla(referans)
        if esik is None:
            esik = VARSAYILAN_DOKU_ESIK if self.referansli else VARSAYILAN_ESIK
        self.esik = esik

    @property
    def referansli(self):
        return self._referans_doku is not None

    def _parca_ve_maske(self, roi, h_img, w_img):
        x1, y1 = max(roi["x"], 0), max(roi["y"], 0)
        x2 = max(min(roi["x"] + roi["width"], w_img), x1)
        y2 = max(min(roi["y"] + roi["height"], h_img), y1)
        return (slice(y1, y2), slice(x1, x2)), self._maske(roi, x1, y1, (y2 - y1, x2 - x1))

    def _doku_hesapla(self, frame):
        """Her park yeri için gri ton standart sapması / görüntünün medyan parlaklığı."""
        gri = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (5, 5), 0)
        medyan_parlaklik = max(float(np.median(gri)), 1.0)
        h_img, w_img = gri.shape[:2]
        doku = {}
        for roi in self.rois:
            dilim, maske = self._parca_ve_maske(roi, h_img, w_img)
            parca = gri[dilim]
            if parca.size == 0:
                doku[roi["id"]] = 0.0
                continue
            _, sapma = cv2.meanStdDev(parca, mask=maske)
            doku[roi["id"]] = float(sapma[0][0]) / medyan_parlaklik
        return doku

    def _sinirlari_kontrol_et(self, yukseklik, genislik):
        """ROI'ler görüntünün dışına taşıyorsa bir kez uyarır."""
        if self._kontrol_edilen_boyut == (yukseklik, genislik):
            return
        self._kontrol_edilen_boyut = (yukseklik, genislik)
        tasanlar = [r["id"] for r in self.rois
                    if r["x"] < 0 or r["y"] < 0
                    or r["x"] + r["width"] > genislik or r["y"] + r["height"] > yukseklik]
        if tasanlar:
            print(f"Uyarı: {len(tasanlar)} park alanı görüntünün ({genislik}x{yukseklik}) "
                  f"dışına taşıyor: {tasanlar[:10]}. ROI dosyası bu görüntü boyutu "
                  f"için hazırlanmamış olabilir.")

    def _maske(self, roi, x1, y1, sekil):
        """Çokgen ROI için kırpılmış parçaya göre maske (önbellekli)."""
        if "points" not in roi or 0 in sekil:
            return None
        anahtar = (roi["id"], x1, y1, sekil)
        if anahtar not in self._maskeler:
            maske = np.zeros(sekil, np.uint8)
            cv2.fillPoly(maske, [roi["points"] - [x1, y1]], 255)
            self._maskeler[anahtar] = maske
        return self._maskeler[anahtar]

    def detect(self, frame):
        """Bir kareyi işler. Her alan için {"id", "occupied", "ratio", "score", "points"}
        döndürür. "score" kararda kullanılan değerdir: referans yoksa kenar oranı,
        varsa boş referansa göre doku farkı."""
        if frame is None or frame.size == 0:
            raise ValueError("Boş kare alındı.")

        islenmis = preprocess_image(frame)
        if self.medyan and self.medyan > 1:
            islenmis = cv2.medianBlur(islenmis, self.medyan | 1)
        h_img, w_img = islenmis.shape[:2]
        self._sinirlari_kontrol_et(h_img, w_img)

        doku = self._doku_hesapla(frame) if self.referansli else None

        sonuclar = []
        for roi in self.rois:
            dilim, maske = self._parca_ve_maske(roi, h_img, w_img)
            parca = islenmis[dilim]
            if maske is None:
                alan = parca.size
                oran = cv2.countNonZero(parca) / alan if alan else 0.0
            else:
                alan = cv2.countNonZero(maske)
                oran = cv2.countNonZero(cv2.bitwise_and(parca, maske)) / alan if alan else 0.0

            puan = doku[roi["id"]] - self._referans_doku[roi["id"]] if doku else oran

            if roi.get("visible", True):
                gecmis = self._gecmis[roi["id"]]
                gecmis.append(puan > self.esik)
                dolu = sum(gecmis) > len(gecmis) / 2
            else:
                dolu = None  # kameradan görünmüyor

            sonuclar.append({"id": roi["id"], "occupied": dolu,
                             "ratio": round(oran, 4), "score": round(puan, 4),
                             "points": kose_noktalari(roi)})
        return sonuclar


def bos_sayisi(sonuclar):
    """Boş park yeri sayısı (izlenmeyen yerler hariç)."""
    return sum(1 for s in sonuclar if s["occupied"] is False)


def izlenen_sayisi(sonuclar):
    """Kameradan görünen, yani sayaca katılan park yeri sayısı."""
    return sum(1 for s in sonuclar if s["occupied"] is not None)


def save_predictions(sonuclar, goruntu_adi, yol, senaryo=None):
    """Sonuçları tests/evaluate.py'nin okuduğu JSON formatında kaydeder:
    {"image": ..., "scenario": ..., "spots": [{"id": 0, "occupied": true, "ratio": 0.42}, ...]}
    """
    veri = {"image": goruntu_adi}
    if senaryo:
        veri["scenario"] = senaryo
    veri["spots"] = [{"id": s["id"], "occupied": s["occupied"], "ratio": s["ratio"],
                      **({"score": s["score"]} if "score" in s else {})}
                     for s in sonuclar]
    Path(yol).parent.mkdir(parents=True, exist_ok=True)
    with open(yol, "w", encoding="utf-8") as f:
        json.dump(veri, f, ensure_ascii=False, indent=2)
