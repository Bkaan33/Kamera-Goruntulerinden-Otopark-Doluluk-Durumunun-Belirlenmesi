"""Doluluk için küçük bir lojistik regresyon modeli eğitir ve dürüstçe ölçer (Kutay KAYA).

Girdi özellikleri (her park yeri için, boş referanstaki aynı yere göre farklar):
    doku farkı, kenar oranı farkı, parlaklık farkı, renk ortalaması farkı, renk sapması farkı
Özellikler detector/parking_detector.py içindeki ParkingDetector.ozellikler ile
hesaplanır; yani eğitim ve çalıştırma aynı kodu kullanır.

Ölçüm: fotoğraf bazında çapraz doğrulama (leave-one-image-out). Her fotoğraf için
model o fotoğraf hiç görülmeden kalan fotoğraflarla eğitilir ve o fotoğrafta ölçülür.
Referans fotoğrafı ve izlenmeyen park yerleri hariç tutulur.

Kullanım (depo kökünde):
    python tests/model_egit.py            # çapraz doğrulama + dataset/model.json yaz
    python tests/model_egit.py --no-save  # sadece ölç
    python tests/model_egit.py --gorsel   # her fotoğrafı, onu görmemiş modelle çizip
                                          # sonuclar/model_cv/ altına kaydet

Yalnızca NumPy ve OpenCV kullanır.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

KOK = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(KOK / "detector"))
sys.path.insert(0, str(KOK / "tests"))
from parking_detector import (VARSAYILAN_MODEL_DOSYASI, ParkingDetector,  # noqa: E402
                              kose_noktalari, load_rois, referans_oku, referans_yolu)
from run_all import veriyi_yukle  # noqa: E402

OZELLIK_ADLARI = ["doku_farki", "oran_farki", "parlaklik_farki", "renk_farki", "renk_sapma_farki"]


def egit(X, y, l2=1.0, adim=200):
    """L2 düzenlemeli lojistik regresyon (Newton yöntemi). Standartlaştırılmış X bekler."""
    n, d = X.shape
    Xb = np.hstack([np.ones((n, 1)), X])
    w = np.zeros(d + 1)
    ceza = np.eye(d + 1) * l2
    ceza[0, 0] = 0.0  # sabit terim cezalandırılmaz
    for _ in range(adim):
        p = 1.0 / (1.0 + np.exp(-Xb @ w))
        gradyan = Xb.T @ (p - y) + ceza @ w
        hessian = (Xb * (p * (1 - p))[:, None]).T @ Xb + ceza
        adim_w = np.linalg.solve(hessian, gradyan)
        w -= adim_w
        if np.abs(adim_w).max() < 1e-8:
            break
    return w[0], w[1:]


def model_kur(X, y, l2):
    ort, sapma = X.mean(0), X.std(0)
    sapma[sapma == 0] = 1.0
    sabit, katsayi = egit((X - ort) / sapma, y, l2)
    return {"features": OZELLIK_ADLARI, "mean": ort.tolist(), "std": sapma.tolist(),
            "coef": katsayi.tolist(), "intercept": float(sabit)}


def tahmin(model, X):
    z = (X - np.array(model["mean"])) / np.array(model["std"])
    return 1.0 / (1.0 + np.exp(-(model["intercept"] + z @ np.array(model["coef"]))))


def gorsel_kaydet(o, rois, gizli, olasilik):
    """Fotoğrafı, o fotoğrafı görmemiş modelin tahminleriyle çizer."""
    import cv2
    from main import ciz  # detector/main.py
    ids = [i for i in sorted(o["labels"]) if i not in gizli]
    olasiliklar = dict(zip(ids, olasilik))
    sonuc = [{"id": r["id"], "points": kose_noktalari(r),
              "occupied": None if r["id"] in gizli else bool(olasiliklar[r["id"]] > 0.5),
              "score": 0.0 if r["id"] in gizli else float(olasiliklar[r["id"]])} for r in rois]
    cikti = KOK / "sonuclar" / "model_cv" / o["image"]
    cikti.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(cikti), ciz(o["frame"], sonuc, 0.5, yontem="model (CV)"))


def main():
    ap = argparse.ArgumentParser(description="Doluluk modelini eğit ve çapraz doğrulama ile ölç")
    ap.add_argument("--rois", default=str(KOK / "dataset" / "rois_poligon.json"))
    ap.add_argument("--l2", type=float, default=1.0, help="Düzenleme gücü")
    ap.add_argument("--out", default=str(VARSAYILAN_MODEL_DOSYASI))
    ap.add_argument("--no-save", action="store_true")
    ap.add_argument("--gorsel", action="store_true",
                    help="Çapraz doğrulama tahminlerini sonuclar/model_cv/ altına çiz")
    args = ap.parse_args()

    rois = load_rois(args.rois)
    ref_yolu = referans_yolu(args.rois)
    if not ref_yolu:
        print("Hata: ROI dosyasında reference_image yok; model boş referans gerektirir.")
        return 1
    detector = ParkingDetector(rois, referans=referans_oku(ref_yolu))
    detector.model = {"mean": []}  # renk ölçümlerinin de hesaplanması için
    gizli = {r["id"] for r in rois if not r.get("visible", True)}

    ornekler = [o for o in veriyi_yukle() if o["image"] != Path(ref_yolu).name]
    for o in ornekler:
        olcumler = detector.ozellikler(o["frame"])
        o["X"] = np.array([detector.model_ozellikleri(olcumler[i], detector._referans[i])
                           for i in sorted(o["labels"]) if i not in gizli])
        o["y"] = np.array([float(o["labels"][i]) for i in sorted(o["labels"]) if i not in gizli])

    print(f"Çapraz doğrulama: {len(ornekler)} fotoğraf, her biri dışarıda bırakılarak "
          f"(izlenmeyen yerler hariç {len(ornekler[0]['y'])} park yeri)")
    print(f"{'Fotoğraf':<26}{'Hava':<8}{'Hata':>5}{'Y.boş':>7}{'Y.dolu':>8}")
    dogru = toplam = yb = yd = 0
    for o in ornekler:
        egitim = [d for d in ornekler if d is not o]
        model = model_kur(np.vstack([d["X"] for d in egitim]),
                          np.concatenate([d["y"] for d in egitim]), args.l2)
        olasilik = tahmin(model, o["X"])
        p = olasilik > 0.5
        gercek = o["y"] == 1
        if args.gorsel:
            gorsel_kaydet(o, rois, gizli, olasilik)
        dogru += (p == gercek).sum()
        toplam += len(gercek)
        b, d = int((~p & gercek).sum()), int((p & ~gercek).sum())
        yb, yd = yb + b, yd + d
        print(f"{o['image']:<26}{o['weather']:<8}{b + d:>5}{b:>7}{d:>8}")
    cv = dogru / toplam
    print(f"\nÇapraz doğrulama doğruluğu: {cv:.1%}  ({toplam} karar, {yb} yanlış boş, {yd} yanlış dolu)")

    if not args.no_save:
        model = model_kur(np.vstack([o["X"] for o in ornekler]),
                          np.concatenate([o["y"] for o in ornekler]), args.l2)
        model.update(threshold=0.5, l2=args.l2,
                     trained_on=[o["image"] for o in ornekler],
                     reference_image=Path(ref_yolu).name,
                     cv_accuracy=round(float(cv), 4),
                     note=("Tüm etiketli fotoğraflarla (referans hariç) eğitildi. Ayrı bir test "
                           "seti kalmadığı için başarı yalnızca çapraz doğrulama ile ölçülür. "
                           "Sadece bu kamera (PKLot UFPR04) için geçerlidir."))
        Path(args.out).write_text(json.dumps(model, ensure_ascii=False, indent=2) + "\n",
                                  encoding="utf-8")
        print(f"Model kaydedildi: {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
