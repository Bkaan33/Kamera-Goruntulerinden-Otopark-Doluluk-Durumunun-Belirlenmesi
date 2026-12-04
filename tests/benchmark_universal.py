"""Tüm yöntemleri hiç görülmemiş 4 kamerada (PKLot UFPR04 + CNRPark-EXT cam7/8/9) kıyaslar.

Karşılaştırılan yöntemler:
  1. OpenCV Kenar Oranı (boş referans olmadan — yeni kamera senaryosu)
  2. YOLO11s-seg (Zero-Shot araç segmentasyonu + poligon kesişimi)
  3. Çoklu Kamera CNN (MobileNetV3-Small, 8 farklı kamerada eğitildi)
  4. Hibrit (CNN + YOLO11s-seg birleşimi)

Ölçülen metrikler: Doğruluk, Yanlış Boş, Yanlış Dolu, Ort. Sayım Hatası, Ort. Süre (ms / FPS).

Kullanım:
    .venv/Scripts/python.exe tests/benchmark_universal.py
    .venv/Scripts/python.exe tests/benchmark_universal.py --save-vis
"""

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

KOK = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(KOK / "detector"))
sys.path.insert(0, str(KOK / "tests"))

from main import ciz  # noqa: E402
from parking_detector import ParkingDetector, load_rois  # noqa: E402
from run_all import veriyi_yukle  # noqa: E402
from universal_detector import (  # noqa: E402
    VARSAYILAN_CNN_MODEL,
    VARSAYILAN_YOLO_AGIRLIK,
    CNNSpotDetector,
    HybridParkingDetector,
    YOLOParkingDetector,
)

MULTICAMERA_DIR = KOK / "dataset" / "multicamera"


def load_ufpr04_benchmark():
    """Depodaki 12 PKLot UFPR04 test/ayar fotoğrafını yükler."""
    rois = load_rois(KOK / "dataset" / "rois_poligon.json")
    samples = veriyi_yukle()
    records = []
    for s in samples:
        spots = []
        for r in rois:
            spot = dict(r)
            spot["occupied"] = bool(s["labels"][r["id"]])
            spots.append(spot)
        records.append({
            "camera": "pklot_ufpr04",
            "weather": s["weather"],
            "name": s["image"],
            "frame": s["frame"],
            "spots": spots,
        })
    return records


def load_unseen_multicamera_benchmark():
    """Eğitimde hiç görülmeyen CNRPark-EXT cam7, cam8, cam9 test fotoğraflarını yükler."""
    manifest_path = MULTICAMERA_DIR / "manifest.json"
    if not manifest_path.exists():
        return []
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    records = []
    for e in manifest["images"]:
        if e["split"] != "test":
            continue
        frame = cv2.imread(str(MULTICAMERA_DIR / e["image"]))
        if frame is None:
            continue
        spots = []
        for sp in e["spots"]:
            spots.append({
                "id": sp["id"],
                "x": sp["x"],
                "y": sp["y"],
                "width": sp["width"],
                "height": sp["height"],
                "points": np.array(sp["points"], dtype=np.int32),
                "visible": True,
                "occupied": bool(sp["occupied"]),
            })
        records.append({
            "camera": e["camera"],
            "weather": e["weather"],
            "name": Path(e["image"]).name,
            "frame": frame,
            "spots": spots,
        })
    return records


def run_method(name: str, detector_factory, records: list, vis_dir: Path | None = None):
    correct = total = yb = yd = 0
    count_errors = []
    times_ms = []
    per_cam = defaultdict(lambda: [0, 0])
    per_weather = defaultdict(lambda: [0, 0])

    # Aynı kamera için tek detector örneği (maskeler/modeller tekrar yüklenmez)
    det_cache = {}
    for idx, rec in enumerate(records):
        cam = rec["camera"]
        rois = [{k: v for k, v in s.items() if k != "occupied"} for s in rec["spots"]]
        # Farklı görüntülerde spot listesi değişebildiği için detector'ın rois listesini güncelle
        if cam not in det_cache:
            det_cache[cam] = detector_factory(rois)
            # Isınma (GPU kernel + maske ön-belleği)
            det_cache[cam].detect(rec["frame"])
        det = det_cache[cam]
        det.rois = rois
        if hasattr(det, "_cached_shape"):
            det._cached_shape = None
        if hasattr(det, "yolo") and hasattr(det.yolo, "_cached_shape"):
            det.yolo.rois = rois
            det.yolo._cached_shape = None
        if hasattr(det, "cnn"):
            det.cnn.rois = rois
        if hasattr(det, "_gecmis"):
            from collections import deque
            det._gecmis = {r["id"]: deque(maxlen=1) for r in rois}

        t0 = time.perf_counter()
        preds = det.detect(rec["frame"])
        dt_ms = (time.perf_counter() - t0) * 1000.0
        times_ms.append(dt_ms)

        pred_map = {p["id"]: p["occupied"] for p in preds}
        gt_empty = pred_empty = 0
        for s in rec["spots"]:
            if not s.get("visible", True):
                continue
            gt = s["occupied"]
            pr = pred_map[s["id"]]
            if pr is None:
                continue
            total += 1
            per_cam[cam][1] += 1
            per_weather[rec["weather"]][1] += 1
            if not gt:
                gt_empty += 1
            if not pr:
                pred_empty += 1
            if pr == gt:
                correct += 1
                per_cam[cam][0] += 1
                per_weather[rec["weather"]][0] += 1
            elif gt and not pr:
                yb += 1
            else:
                yd += 1
        count_errors.append(abs(pred_empty - gt_empty))

        if vis_dir is not None and idx % max(1, len(records) // 6) == 0:
            vis_dir.mkdir(parents=True, exist_ok=True)
            out_img = ciz(rec["frame"], preds, det.esik, fps=1000.0 / max(dt_ms, 0.1), yontem=name)
            cv2.imwrite(str(vis_dir / f"{cam}_{rec['name']}"), out_img)

    acc = correct / max(1, total)
    mean_err = sum(count_errors) / max(1, len(count_errors))
    mean_ms = sum(times_ms) / max(1, len(times_ms))
    return {
        "name": name,
        "acc": acc,
        "yb": yb,
        "yd": yd,
        "total": total,
        "mean_err": mean_err,
        "mean_ms": mean_ms,
        "fps": 1000.0 / max(mean_ms, 0.1),
        "per_cam": {k: v[0] / max(1, v[1]) for k, v in sorted(per_cam.items())},
        "per_weather": {k: v[0] / max(1, v[1]) for k, v in sorted(per_weather.items())},
    }


def print_table(title: str, results: list[dict]):
    print(f"\n=== {title} ===")
    print(f"{'Yöntem':<24}{'Doğruluk':>10}{'Y.Boş':>8}{'Y.Dolu':>8}{'Ort.Hata':>10}{'Süre(ms)':>10}{'FPS':>8}")
    print("-" * 78)
    for r in results:
        print(f"{r['name']:<24}{r['acc']:>9.2%}{r['yb']:>8}{r['yd']:>8}"
              f"{r['mean_err']:>10.2f}{r['mean_ms']:>10.1f}{r['fps']:>8.0f}")
    print("\nKamera bazlı doğruluk:")
    for r in results:
        cams = "  ".join(f"{k}:{v:.1%}" for k, v in r["per_cam"].items())
        print(f"  {r['name']:<22} {cams}")
    print("\nHava durumu bazlı doğruluk:")
    for r in results:
        ws = "  ".join(f"{k}:{v:.1%}" for k, v in r["per_weather"].items())
        print(f"  {r['name']:<22} {ws}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--yolo-weights", default=VARSAYILAN_YOLO_AGIRLIK)
    ap.add_argument("--cnn-model", default=str(VARSAYILAN_CNN_MODEL))
    ap.add_argument("--save-vis", action="store_true")
    args = ap.parse_args()

    ufpr04 = load_ufpr04_benchmark()
    unseen = load_unseen_multicamera_benchmark()
    all_unseen = ufpr04 + unseen
    print(f"Yüklendi: UFPR04={len(ufpr04)} foto, CNRPark cam7-9={len(unseen)} foto (Toplam {len(all_unseen)} foto)")

    # Ortak YOLO ve CNN ağırlıklarını bir kez yükleyip paylaşalım (hızlı ölçüm için)
    shared_yolo = YOLOParkingDetector(rois=[], weights=args.yolo_weights)
    has_cnn = Path(args.cnn_model).exists()
    shared_cnn = CNNSpotDetector(rois=[], model_path=args.cnn_model) if has_cnn else None

    def make_opencv(rois):
        return ParkingDetector(rois, referans=None)

    def make_yolo(rois):
        d = YOLOParkingDetector.__new__(YOLOParkingDetector)
        d.__dict__.update(shared_yolo.__dict__)
        d.rois = rois
        d.auto_mode = False
        d._cached_shape = None
        from collections import deque
        d._gecmis = {r["id"]: deque(maxlen=1) for r in rois}
        return d

    def make_cnn(rois):
        d = CNNSpotDetector.__new__(CNNSpotDetector)
        d.__dict__.update(shared_cnn.__dict__)
        d.rois = rois
        from collections import deque
        d._gecmis = {r["id"]: deque(maxlen=1) for r in rois}
        return d

    def make_hybrid(rois):
        d = HybridParkingDetector.__new__(HybridParkingDetector)
        d.rois = rois
        d.cnn = make_cnn(rois)
        d.yolo = make_yolo(rois)
        d.cnn_weight = 0.65
        d.esik = 0.45
        d.referansli = False
        d.auto_mode = False
        from collections import deque
        d._gecmis = {r["id"]: deque(maxlen=1) for r in rois}
        return d

    methods = [
        ("OpenCV Kenar (No-Ref)", make_opencv),
        ("YOLO11s-seg (ZeroShot)", make_yolo),
    ]
    if has_cnn:
        methods.append(("CNN (MobileNetV3)", make_cnn))
        methods.append(("Hibrit (CNN+YOLO)", make_hybrid))

    vis_root = KOK / "sonuclar" / "benchmark_vis" if args.save_vis else None

    res_ufpr = [run_method(m, fn, ufpr04, vis_root / "ufpr04" / m.split()[0] if vis_root else None) for m, fn in methods]
    print_table("1. Mevcut Depo Testi: PKLot UFPR04 (12 foto, 36 izlenen yer — eğitimde görülmedi)", res_ufpr)

    if unseen:
        res_unseen = [run_method(m, fn, unseen, vis_root / "cnr_unseen" / m.split()[0] if vis_root else None) for m, fn in methods]
        print_table("2. Yeni Kameralar: CNRPark-EXT cam7, cam8, cam9 (54 foto, 2610 yer — hiç görülmedi)", res_unseen)

        res_all = [run_method(m, fn, all_unseen) for m, fn in methods]
        print_table("3. GENEL TOPLAM (4 Hiç Görülmemiş Kamera, 66 foto, 3042 park yeri)", res_all)

        out_json = KOK / "sonuclar" / "benchmark_universal.json"
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps({
            "ufpr04": res_ufpr,
            "cnr_unseen": res_unseen,
            "overall_unseen": res_all,
        }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"\nRapor kaydedildi: {out_json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
