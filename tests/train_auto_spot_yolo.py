"""Sıfır-ROI otomatik park yeri + doluluk (empty/occupied) YOLO11s v2 eğitimi.

Önceki v1 eğitimindeki kısmi-etiketli PKLot gürültüsünü çıkarıp yalnızca
EKSİKSİZ ETİKETLİ ve çok çeşitli iki büyük veri setiyle 960px çözünürlükte eğitir:
  1. ACPDS (Action-Camera Parking Dataset): 231 benzersiz otopark/açı (train), 35 yeni otopark (val)
  2. CNRPark-EXT (cam1-cam5): 5 farklı CCTV kamerasından ~400 görüntü (train), cam6 (val)

Test için tamamen ayrılan (eğitime hiç girmeyen) kameralar:
  - ACPDS test (27 benzersiz yeni otopark, 1.490 park yeri)
  - CNRPark-EXT cam7, cam8, cam9 (54 görüntü, 2.610 park yeri)
  - PKLot UFPR04 (12 görüntü)

Kullanım:
    .venv/Scripts/python.exe tests/train_auto_spot_yolo.py
"""

import argparse
import io
import json
import random
import shutil
import sys
import tarfile
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2

KOK = Path(__file__).resolve().parent.parent
MULTICAMERA_DIR = KOK / "dataset" / "multicamera"
ACPDS_DIR = MULTICAMERA_DIR / "acpds"
CNR_EXT_DIR = MULTICAMERA_DIR / "cnr_full_train"
YOLO_DIR = MULTICAMERA_DIR / "yolo_spots_v2"
OUT_MODEL = KOK / "models" / "auto_spot_yolo.pt"

HF_BASE = "https://huggingface.co/datasets/DSBD-Research/MetaPKLot-Dataset/resolve/main/"
CNR_TRAIN_CAMS = [
    ("cnr_cam1", "annotations/original/spots/CNRPark-EXT/cnr-camera-1_spots.tar.xz"),
    ("cnr_cam2", "annotations/original/spots/CNRPark-EXT/cnr-camera-2_spots.tar.xz"),
    ("cnr_cam3", "annotations/original/spots/CNRPark-EXT/cnr-camera-3_spots.tar.xz"),
    ("cnr_cam4", "annotations/original/spots/CNRPark-EXT/cnr-camera-4_spots.tar.xz"),
    ("cnr_cam5", "annotations/original/spots/CNRPark-EXT/cnr-camera-5_spots.tar.xz"),
]


def download_bytes(url: str, timeout: int = 90) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "otopark-doluluk-projesi/2.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def prepare_expanded_cnr(per_cam: int = 75, seed: int = 42, workers: int = 12) -> list[dict]:
    """CNRPark-EXT cam1-cam5 üzerinden hava koşullarına dengeli ~375 temiz CCTV görüntüsü indirir."""
    CNR_EXT_DIR.mkdir(parents=True, exist_ok=True)
    meta_cache = CNR_EXT_DIR / "cnr_expanded_manifest.json"
    if meta_cache.exists():
        data = json.loads(meta_cache.read_text(encoding="utf-8"))
        if len(data) >= per_cam * len(CNR_TRAIN_CAMS) * 0.85:
            print(f"[CNRPark-EXT] Önbellekten yüklendi: {len(data)} görüntü")
            return data

    rng = random.Random(seed)
    entries = []
    queue = []

    for cam_name, arch_path in CNR_TRAIN_CAMS:
        print(f"[CNRPark-EXT] {cam_name} arşivi indiriliyor...")
        raw = download_bytes(HF_BASE + arch_path, timeout=120)
        with tarfile.open(fileobj=io.BytesIO(raw), mode="r:xz") as tf:
            m = next(x for x in tf.getmembers() if x.isfile() and x.name.endswith(".json"))
            coco = json.load(tf.extractfile(m))

        per_img = defaultdict(list)
        for a in coco["annotations"]:
            per_img[a["image_id"]].append(a)

        by_w = defaultdict(list)
        for im in coco["images"]:
            if len(per_img[im["id"]]) < 5:
                continue
            fn = im["file_name"].upper()
            wkey = "SUNNY" if "SUNNY" in fn else ("RAINY" if "RAIN" in fn else "OVERCAST")
            by_w[wkey].append(im)

        picked = []
        per_w = max(5, per_cam // 3)
        for wkey in ("SUNNY", "OVERCAST", "RAINY"):
            pool = sorted(by_w.get(wkey, []), key=lambda x: x["file_name"])
            if len(pool) <= per_w:
                picked.extend(pool)
            else:
                step = len(pool) / per_w
                seen = set()
                for i in range(per_w):
                    cand = pool[int(i * step + rng.uniform(0, step * 0.4)) % len(pool)]
                    if cand["id"] not in seen:
                        seen.add(cand["id"])
                        picked.append(cand)

        for idx, im in enumerate(picked):
            fname = f"{cam_name}_{idx:03d}_{Path(im['file_name']).name}"
            local_path = CNR_EXT_DIR / "images" / fname
            w, h = int(im["width"]), int(im["height"])
            spots = []
            for a in per_img[im["id"]]:
                bx, by, bw, bh = a["bbox"]
                spots.append({
                    "occupied": int(a["category_id"]) == 1,
                    "cx": (bx + bw / 2.0) / w,
                    "cy": (by + bh / 2.0) / h,
                    "bw": bw / w,
                    "bh": bh / h,
                })
            entries.append({"image": str(local_path), "remote": im["file_name"], "spots": spots})
            queue.append((local_path, im["file_name"]))

    def dl(pair):
        dst, rem = pair
        if dst.exists() and dst.stat().st_size > 1000:
            return str(dst), True
        dst.parent.mkdir(parents=True, exist_ok=True)
        try:
            dst.write_bytes(download_bytes(HF_BASE + rem, timeout=60))
            return str(dst), True
        except Exception:
            return str(dst), False

    print(f"[CNRPark-EXT] {len(queue)} görüntü indiriliyor...")
    ok_paths = set()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(dl, p) for p in queue]
        done = 0
        for fut in as_completed(futs):
            p, ok = fut.result()
            done += 1
            if ok:
                ok_paths.add(p)
            if done % 80 == 0 or done == len(queue):
                print(f"  İlerleme: {done}/{len(queue)}")

    valid = [e for e in entries if e["image"] in ok_paths]
    meta_cache.write_text(json.dumps(valid) + "\n", encoding="utf-8")
    return valid


def save_resized_image(src: Path, dst: Path, max_side: int = 1280) -> bool:
    if dst.exists() and dst.stat().st_size > 1000:
        return True
    img = cv2.imread(str(src))
    if img is None:
        return False
    h, w = img.shape[:2]
    if max(h, w) > max_side:
        scale = max_side / max(h, w)
        img = cv2.resize(img, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(dst), img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    return True


def export_yolo_v2(cnr_per_cam: int = 75) -> Path:
    if YOLO_DIR.exists():
        shutil.rmtree(YOLO_DIR)
    for split in ("train", "val"):
        (YOLO_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
        (YOLO_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)

    counts = {"train": 0, "val": 0}
    spots_n = {"train": 0, "val": 0}

    # 1) ACPDS (231 benzersiz otopark -> train, 35 benzersiz otopark -> val; 27 test hariç!)
    acpds_ann = ACPDS_DIR / "annotations.json"
    if acpds_ann.exists():
        j = json.loads(acpds_ann.read_text(encoding="utf-8"))
        for src_sp, dst_sp in (("train", "train"), ("valid", "val")):
            d = j[src_sp]
            for fn, rois, occs in zip(d["file_names"], d["rois_list"], d["occupancy_list"]):
                src_img = ACPDS_DIR / "images" / fn
                if not src_img.exists():
                    continue
                stem = f"acpds_{src_sp}_{Path(fn).stem}"
                dst_img = YOLO_DIR / "images" / dst_sp / f"{stem}.jpg"
                if not save_resized_image(src_img, dst_img, max_side=1280):
                    continue
                lines = []
                for quad, occ in zip(rois, occs):
                    xs = [p[0] for p in quad]
                    ys = [p[1] for p in quad]
                    x1, x2 = max(0.0, min(xs)), min(1.0, max(xs))
                    y1, y2 = max(0.0, min(ys)), min(1.0, max(ys))
                    bw, bh = x2 - x1, y2 - y1
                    if bw < 1e-3 or bh < 1e-3:
                        continue
                    cls_id = 1 if occ else 0
                    lines.append(f"{cls_id} {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} {bw:.6f} {bh:.6f}")
                if lines:
                    (YOLO_DIR / "labels" / dst_sp / f"{stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
                    counts[dst_sp] += 1
                    spots_n[dst_sp] += len(lines)
        print(f"[ACPDS] Eklendi -> train={counts['train']}, val={counts['val']}")
    else:
        print("[Uyarı] ACPDS bulunamadı, sadece CNRPark-EXT kullanılacak.")

    # 2) Genişletilmiş CNRPark-EXT cam1-cam5 -> train
    cnr_entries = prepare_expanded_cnr(per_cam=cnr_per_cam)
    for idx, e in enumerate(cnr_entries):
        src_img = Path(e["image"])
        if not src_img.exists():
            continue
        stem = f"cnr_{idx:04d}_{src_img.stem}"
        dst_img = YOLO_DIR / "images" / "train" / f"{stem}.jpg"
        shutil.copy2(src_img, dst_img)
        lines = []
        for sp in e["spots"]:
            cls_id = 1 if sp["occupied"] else 0
            cx = min(max(sp["cx"], 0.0), 1.0)
            cy = min(max(sp["cy"], 0.0), 1.0)
            bw = min(max(sp["bw"], 1e-4), 1.0)
            bh = min(max(sp["bh"], 1e-4), 1.0)
            lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
        if lines:
            (YOLO_DIR / "labels" / "train" / f"{stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
            counts["train"] += 1
            spots_n["train"] += len(lines)

    # 3) CNRPark-EXT cam6 -> val (eğitimde hiç görülmeyen CCTV doğrulama kamerası)
    manifest_path = MULTICAMERA_DIR / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for entry in manifest["images"]:
            if entry["camera"] != "cnr_cam6":
                continue
            src_img = MULTICAMERA_DIR / entry["image"]
            if not src_img.exists():
                continue
            stem = f"val_{src_img.stem}"
            shutil.copy2(src_img, YOLO_DIR / "images" / "val" / f"{stem}.jpg")
            w, h = float(entry["width"]), float(entry["height"])
            lines = []
            for sp in entry["spots"]:
                cls_id = 1 if sp["occupied"] else 0
                cx = min(max((sp["x"] + sp["width"] / 2.0) / w, 0.0), 1.0)
                cy = min(max((sp["y"] + sp["height"] / 2.0) / h, 0.0), 1.0)
                bw = min(max(sp["width"] / w, 1e-4), 1.0)
                bh = min(max(sp["height"] / h, 1e-4), 1.0)
                lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
            (YOLO_DIR / "labels" / "val" / f"{stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
            counts["val"] += 1
            spots_n["val"] += len(lines)

    yaml_path = YOLO_DIR / "data.yaml"
    yaml_path.write_text(
        f"path: {YOLO_DIR.resolve().as_posix()}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"names:\n"
        f"  0: empty\n"
        f"  1: occupied\n",
        encoding="utf-8",
    )
    print(f"\nYOLO v2 veri seti hazır: train={counts['train']} foto ({spots_n['train']} yer), "
          f"val={counts['val']} foto ({spots_n['val']} yer)")
    return yaml_path


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--cnr-per-cam", type=int, default=75)
    ap.add_argument("--weights", default="yolo11s.pt")
    args = ap.parse_args()

    yaml_path = export_yolo_v2(cnr_per_cam=args.cnr_per_cam)

    import torch
    from ultralytics import YOLO

    device = 0 if torch.cuda.is_available() else "cpu"
    print(f"Eğitim başlıyor: {args.weights}, epochs={args.epochs}, imgsz={args.imgsz}, batch={args.batch}, device={device}")

    model = YOLO(args.weights)
    results = model.train(
        data=str(yaml_path),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        workers=2,
        project=str(KOK / "runs" / "auto_spots_v2"),
        name="yolo11s_acpds_cnr",
        exist_ok=True,
        hsv_h=0.02,
        hsv_s=0.6,
        hsv_v=0.4,
        degrees=12.0,
        scale=0.5,
        fliplr=0.5,
        mosaic=1.0,
        patience=15,
        verbose=True,
    )

    best_pt = Path(results.save_dir) / "weights" / "best.pt"
    if not best_pt.exists():
        best_pt = Path(results.save_dir) / "weights" / "last.pt"

    OUT_MODEL.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_pt, OUT_MODEL)
    print(f"\nSıfır-ROI otomatik park yeri modeli v2 kaydedildi: {OUT_MODEL}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
