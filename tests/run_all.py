"""Veri setindeki tüm fotoğraflarda detector'ı çalıştırıp ölçen script (Kutay KAYA).

1. Eşik verilmezse, dataset/manifest.json'da "calibration" olarak ayrılan
   fotoğraflarda en yüksek doğruluğu veren eşiği seçer.
2. Seçilen eşikle tüm fotoğrafların tahminlerini
   sonuclar/predictions/<calibration|test>/ altına kaydeder.
3. Sadece "test" fotoğraflarında tests/evaluate.py ile ölçer; hava durumuna göre
   doğruluğu ve kare başına süreyi yazdırır.

ROI dosyasında "reference_image" varsa (rois_poligon.json'da var) boş referans
yöntemi kullanılır. Referans fotoğrafı ayar setindendir; eşik seçiminden ve
ölçümden çıkarılır.

Kullanım (depo kökünde):
    python tests/run_all.py                    # varsayılan: çokgen ROI + boş referans
    python tests/run_all.py --no-reference     # sadece kenar oranı
    python tests/run_all.py --rois dataset/rois.json --median 0
    python tests/run_all.py --threshold 0.25   # eşiği elle ver
    python tests/run_all.py --compare          # ROI ve medyan varyantlarını karşılaştır
"""

import argparse
import json
import sys
import time
from pathlib import Path

import cv2

KOK = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(KOK / "detector"))
sys.path.insert(0, str(KOK / "tests"))
from evaluate import degerlendir  # noqa: E402
from parking_detector import (VARSAYILAN_MEDYAN, VARSAYILAN_ROI_DOSYASI,  # noqa: E402
                              ParkingDetector, load_rois, referans_oku, referans_yolu,
                              save_predictions)

DATASET = KOK / "dataset"
ORAN_ESIKLERI = [i / 100 for i in range(5, 81)]
DOKU_ESIKLERI = [i / 200 for i in range(-20, 101)]


def veriyi_yukle():
    manifest = json.loads((DATASET / "manifest.json").read_text(encoding="utf-8"))
    ornekler = []
    for g in manifest["images"]:
        goruntu = cv2.imread(str(DATASET / "images" / g["image"]))
        if goruntu is None:
            raise SystemExit(f"Hata: {g['image']} okunamadı.")
        etiket = json.loads((DATASET / "labels" / (Path(g["image"]).stem + ".json"))
                            .read_text(encoding="utf-8"))
        ornekler.append({**g, "frame": goruntu,
                         "labels": {s["id"]: s["occupied"] for s in etiket["spots"]}})
    return ornekler


def oranlari_hesapla(ornekler, rois, medyan, referans=None):
    """Her fotoğraf için karar puanlarını ve işlem süresini (ms) hesaplar."""
    detector = ParkingDetector(rois, medyan=medyan, referans=referans)
    detector.detect(ornekler[0]["frame"])  # ısınma (maskeler önbelleğe alınır)
    for o in ornekler:
        bas = time.perf_counter()
        sonuc = detector.detect(o["frame"])
        o["sure_ms"] = (time.perf_counter() - bas) * 1000
        o["oranlar"] = {s["id"]: s["score"] for s in sonuc}
        o["sonuc"] = sonuc
        o["gizli"] = {s["id"] for s in sonuc if s["occupied"] is None}


def dogruluk(ornekler, esik):
    dogru = toplam = 0
    for o in ornekler:
        for i, dolu in o["labels"].items():
            if i in o.get("gizli", ()):
                continue  # izlenmeyen park yeri
            dogru += (o["oranlar"][i] > esik) == dolu
            toplam += 1
    return dogru / toplam if toplam else 0.0


def esik_sec(ayar, referansli=False):
    # Eşitlikte, oran için 0.25'e, referans için 0.05'e en yakın eşik seçilir.
    adaylar, merkez = (DOKU_ESIKLERI, 0.05) if referansli else (ORAN_ESIKLERI, 0.25)
    return max(adaylar, key=lambda t: (round(dogruluk(ayar, t), 6), -abs(t - merkez)))


def ayir(ornekler, haric=None):
    return ([o for o in ornekler if o["split"] == "calibration" and o["image"] != haric],
            [o for o in ornekler if o["split"] == "test" and o["image"] != haric])


def referansi_hazirla(roi_yolu, kapali=False):
    yol = None if kapali else referans_yolu(roi_yolu)
    return (referans_oku(yol), Path(yol).name) if yol else (None, None)


def karsilastir(ornekler):
    varyantlar = [("Dikdörtgen", DATASET / "rois.json", 0, False),
                  ("Dikdörtgen + medyan 5", DATASET / "rois.json", 5, False),
                  ("Çokgen", DATASET / "rois_poligon.json", 0, False),
                  ("Çokgen + medyan 5", DATASET / "rois_poligon.json", 5, False),
                  ("Çokgen + boş referans", DATASET / "rois_poligon.json", 5, True)]
    gizli = {r["id"] for r in load_rois(DATASET / "rois_poligon.json")
             if not r.get("visible", True)} if (DATASET / "rois_poligon.json").exists() else set()
    print(f"\n{'Varyant':<24}{'Eşik':>6}{'Ayar':>8}{'Test (tüm)':>12}{'Test (izlenen)':>16}")
    print("-" * 66)
    for ad, roi_yolu, medyan, referansli in varyantlar:
        if not roi_yolu.exists():
            print(f"{ad:<24}  {roi_yolu.name} yok, atlandı")
            continue
        referans, ref_adi = referansi_hazirla(roi_yolu, kapali=not referansli)
        if referansli and referans is None:
            print(f"{ad:<24}  referans yok, atlandı")
            continue
        oranlari_hesapla(ornekler, load_rois(roi_yolu), medyan, referans)
        ayar, test = ayir(ornekler, ref_adi)
        for o in ornekler:
            o["gizli"] = gizli
        t = esik_sec(ayar, referansli)
        izlenen = dogruluk(test, t)
        for o in ornekler:
            o["gizli"] = set()
        print(f"{ad:<24}{t:>6.2f}{dogruluk(ayar, t):>8.1%}{dogruluk(test, t):>12.1%}{izlenen:>16.1%}")
    print("\nEşik her satırda sadece ayar fotoğraflarına göre (izlenen yerlerde) seçildi; "
          "referans fotoğrafı kullanılan satırda ayar setinden çıkarıldı.")
    if gizli:
        print(f"'Test (tüm)' 37 yerin hepsini, 'Test (izlenen)' görünmeyen {sorted(gizli)} "
              "hariç yerleri sayar.")


def main():
    ap = argparse.ArgumentParser(description="Veri setinde toplu ölçüm")
    ap.add_argument("--rois", default=str(VARSAYILAN_ROI_DOSYASI))
    ap.add_argument("--median", type=int, default=VARSAYILAN_MEDYAN)
    ap.add_argument("--threshold", type=float, help="Verilmezse ayar setinde seçilir")
    ap.add_argument("--out", default=str(KOK / "sonuclar" / "predictions"))
    ap.add_argument("--no-reference", action="store_true", help="Boş referansı kullanma")
    ap.add_argument("--compare", action="store_true", help="Varyantları karşılaştır")
    args = ap.parse_args()

    ornekler = veriyi_yukle()
    if args.compare:
        karsilastir(ornekler)
        return 0

    rois = load_rois(args.rois)
    referans, ref_adi = referansi_hazirla(args.rois, args.no_reference)
    oranlari_hesapla(ornekler, rois, args.median, referans)
    ayar, test = ayir(ornekler, ref_adi)
    esik = args.threshold if args.threshold is not None else esik_sec(ayar, referans is not None)
    kaynak = "elle verildi" if args.threshold is not None else "ayar setinde seçildi"

    yontem = f"boş referans ({ref_adi})" if ref_adi else "kenar oranı"
    print(f"ROI: {Path(args.rois).name}  yöntem: {yontem}  medyan: {args.median}  "
          f"eşik: {esik:.3f} ({kaynak})")
    print(f"Ayar fotoğrafları ({len(ayar)}): doğruluk {dogruluk(ayar, esik):.1%}")

    cikti = Path(args.out)
    for o in ayar + test:
        for s in o["sonuc"]:
            if s["occupied"] is not None:
                s["occupied"] = s["score"] > esik
        save_predictions(o["sonuc"], o["image"], cikti / o["split"] / (Path(o["image"]).stem + ".json"),
                         o["scenario"])

    # evaluate.py sadece test fotoğraflarının etiketlerini görsün
    etiket_klasoru = cikti.parent / "test_labels"
    etiket_klasoru.mkdir(parents=True, exist_ok=True)
    for o in test:
        ad = Path(o["image"]).stem + ".json"
        (etiket_klasoru / ad).write_text((DATASET / "labels" / ad).read_text(encoding="utf-8"),
                                         encoding="utf-8")

    print(f"\nTest fotoğrafları ({len(test)}) - tests/evaluate.py:")
    degerlendir(etiket_klasoru, cikti / "test")

    print("\nHava durumuna göre (test):")
    for hava in ("Sunny", "Cloudy", "Rainy"):
        grup = [o for o in test if o["weather"] == hava]
        if grup:
            print(f"  {hava:<7} {len(grup)} fotoğraf  doğruluk {dogruluk(grup, esik):.1%}")

    sureler = [o["sure_ms"] for o in ayar + test]
    ort = sum(sureler) / len(sureler)
    h, w = ornekler[0]["frame"].shape[:2]
    print(f"\nİşlem süresi ({w}x{h}): ortalama {ort:.1f} ms/kare (~{1000 / ort:.0f} FPS)")
    print(f"Tahminler: {cikti}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
