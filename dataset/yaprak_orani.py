"""Boş referans fotoğrafında her park yerinin ne kadarının yaprakla kaplı olduğunu ölçer.

Ağaç tepesinin altında kalan park yerleri kameradan görünmez; bu yerler ROI
dosyasında "visible": false yapılabilir. Bu script karar için ölçüm verir:

    python dataset/yaprak_orani.py --rois dataset/rois_poligon.json
    python dataset/yaprak_orani.py --rois dataset/kendi_rois.json --reference dataset/images/bos.jpg --preview sonuclar/yaprak.png

Yaprak, HSV renk uzayında yeşil ton (H 30-90) ve yeterli doygunluk (S >= 40) olarak
kabul edilir. Yer seviyesindeki çalılar da yeşil sayıldığı için sonucu
önizleme görüntüsüyle kontrol edin.
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

KOK = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(KOK / "detector"))
from parking_detector import kose_noktalari, load_rois, referans_yolu  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--rois", default=str(KOK / "dataset" / "rois_poligon.json"))
    ap.add_argument("--reference", help="Boş otopark fotoğrafı (varsayılan: ROI dosyasındaki)")
    ap.add_argument("--limit", type=float, default=0.40, help="Bu oranın üstü uyarı alır")
    ap.add_argument("--preview", help="Yaprak maskesini ve oranları gösteren görüntüyü kaydet")
    args = ap.parse_args()

    yol = args.reference or referans_yolu(args.rois)
    goruntu = cv2.imread(str(yol)) if yol else None
    if goruntu is None:
        print("Hata: boş referans fotoğrafı bulunamadı; --reference ile verin.")
        return 1
    yaprak = cv2.inRange(cv2.cvtColor(goruntu, cv2.COLOR_BGR2HSV), (30, 40, 20), (90, 255, 255))
    onizleme = goruntu.copy()
    onizleme[yaprak > 0] = (0, 200, 0)

    print(f"{'id':>4} {'yaprak':>7}  durum")
    for roi in load_rois(args.rois):
        noktalar = kose_noktalari(roi)
        maske = np.zeros(yaprak.shape, np.uint8)
        cv2.fillPoly(maske, [noktalar], 255)
        oran = cv2.countNonZero(cv2.bitwise_and(yaprak, maske)) / max(cv2.countNonZero(maske), 1)
        durum = "izlenmiyor" if not roi.get("visible", True) else (
            "görünmüyor olabilir" if oran >= args.limit else "")
        print(f"{roi['id']:>4} {oran:>7.0%}  {durum}")
        renk = (0, 0, 255) if oran >= args.limit else (255, 255, 255)
        cv2.polylines(onizleme, [noktalar], True, renk, 2)
        cv2.putText(onizleme, f"{roi['id']}:{oran:.0%}", tuple(int(v) for v in noktalar.mean(0)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    if args.preview:
        Path(args.preview).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(args.preview, onizleme)
        print(f"Önizleme: {args.preview}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
