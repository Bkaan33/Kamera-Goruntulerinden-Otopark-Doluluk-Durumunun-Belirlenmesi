"""Sıfır-ROI döndürülmüş kutu (OBB) park yeri + doluluk (empty/occupied) YOLO11s-OBB eğitimi.

Hem ACPDS (231 benzersiz otopark) hem CNRPark-EXT (cam1-cam5) verisindeki gerçek
4-köşeli eğik poligonları YOLO-OBB (class x1 y1 x2 y2 x3 y3 x4 y4) formatına
dönüştürür ve yolo11s-obb.pt üzerinden eğiterek models/auto_spot_obb.pt kaydeder.

Böylece çapraz/eğik park yerlerine düz kare yerine çizgiyle aynı açıda,
iç içe geçmeyen döndürülmüş kutular çizilir!
"""

import argparse
import io
import json
import shutil
import sys
import tarfile
import urllib.request
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

KOK = Path(__file__).resolve().parent.parent
MULTICAMERA_DIR = KOK / "dataset" / "multicamera"
ACPDS_DIR = MULTICAMERA_DIR / "acpds"
CNR_EXT_DIR = MULTICAMERA_DIR / "cnr_full_train"
OBB_DIR = MULTICAMERA_DIR / "yolo_spots_obb"
OUT_MODEL = KOK / "models" / "auto_spot_obb.pt"

HF_BASE = "https://huggingface.co/datasets/DSBD-Research/MetaPKLot-Dataset/resolve/main/"
CNR_ARCHIVES = {
    "cnr_cam1": "annotations/original/spots/CNRPark-EXT/cnr-camera-1_spots.tar.xz",
    "cnr_cam2": "annotations/original/spots/CNRPark-EXT/cnr-camera-2_spots.tar.xz",
    "cnr_cam3": "annotations/original/spots/CNRPark-EXT/cnr-camera-3_spots.tar.xz",
    "cnr_cam4": "annotations/original/spots/CNRPark-EXT/cnr-camera-4_spots.tar.xz",
    "cnr_cam5": "annotations/original/spots/CNRPark-EXT/cnr-camera-5_spots.tar.xz",
}


def download_bytes(url: str, timeout: int = 90) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "otopark-doluluk-projesi/2.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def quad_to_obb_corners(pts_norm: list[list[float]]) -> list[float] | None:
    """Herhangi bir 4+ köşeli poligonu en sıkı döndürülmüş dikdörtgen (4 köşe, 0..1) haline getirir."""
    arr = np.array(pts_norm, dtype=np.float32).reshape(-1, 2)
    if len(arr) < 3:
        return None
    rect = cv2.minAreaRect(arr)
    (_, (rw, rh), _) = rect
    if rw < 1e-3 or rh < 1e-3:
        return None
    box = cv2.boxPoints(rect)
    box = np.clip(box, 0.0, 1.0)
    return [float(v) for pt in box for v in pt]


def load_cnr_polygons() -> dict[str, tuple[int, int, list]]:
    """CNRPark-EXT cam1-5 için remote file_name -> (w, h, [(occ, quad_px), ...]) sözlüğü."""
    poly_map = {}
    for cam, arch in CNR_ARCHIVES.items():
        raw = download_bytes(HF_BASE + arch, timeout=120)
        with tarfile.open(fileobj=io.BytesIO(raw), mode="r:xz") as tf:
            m = next(x for x in tf.getmembers() if x.isfile() and x.name.endswith(".json"))
            coco = json.load(tf.extractfile(m))
        per_img = defaultdict(list)
        for a in coco["annotations"]:
            per_img[a["image_id"]].append(a)
        for im in coco["images"]:
            w, h = int(im["width"]), int(im["height"])
            spots = []
            for a in per_img[im["id"]]:
                seg = a.get("segmentation")
                if isinstance(seg, list) and seg and isinstance(seg[0], list) and len(seg[0]) >= 6:
                    flat = seg[0]
                    pts = [[flat[i] / w, flat[i + 1] / h] for i in range(0, len(flat) - 1, 2)]
                else:
                    bx, by, bw, bh = a["bbox"]
                    pts = [[bx / w, by / h], [(bx + bw) / w, by / h],
                           [(bx + bw) / w, (by + bh) / h], [bx / w, (by + bh) / h]]
                spots.append((int(a["category_id"]) == 1, pts))
            poly_map[im["file_name"]] = (w, h, spots)
    return poly_map


def save_resized(src: Path, dst: Path, max_side: int = 1280) -> bool:
    img = cv2.imread(str(src))
    if img is None:
        return False
    h, w = img.shape[:2]
    if max(h, w) > max_side:
        s = max_side / max(h, w)
        img = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(dst), img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    return True


def export_obb_dataset() -> Path:
    if OBB_DIR.exists():
        shutil.rmtree(OBB_DIR)
    for sp in ("train", "val"):
        (OBB_DIR / "images" / sp).mkdir(parents=True, exist_ok=True)
        (OBB_DIR / "labels" / sp).mkdir(parents=True, exist_ok=True)

    counts = {"train": 0, "val": 0}
    spots_n = {"train": 0, "val": 0}

    # 1) ACPDS (train=231, valid=35; test=27 tamamen hariç!)
    acpds_ann = ACPDS_DIR / "annotations.json"
    j = json.loads(acpds_ann.read_text(encoding="utf-8"))
    for src_sp, dst_sp in (("train", "train"), ("valid", "val")):
        d = j[src_sp]
        for fn, rois, occs in zip(d["file_names"], d["rois_list"], d["occupancy_list"]):
            src_img = ACPDS_DIR / "images" / fn
            if not src_img.exists():
                continue
            stem = f"acpds_{src_sp}_{Path(fn).stem}"
            dst_img = OBB_DIR / "images" / dst_sp / f"{stem}.jpg"
            if not save_resized(src_img, dst_img, max_side=1280):
                continue
            lines = []
            for quad, occ in zip(rois, occs):
                coords = quad_to_obb_corners(quad)
                if coords is None:
                    continue
                cls_id = 1 if occ else 0
                lines.append(f"{cls_id} " + " ".join(f"{c:.6f}" for c in coords))
            if lines:
                (OBB_DIR / "labels" / dst_sp / f"{stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
                counts[dst_sp] += 1
                spots_n[dst_sp] += len(lines)
    print(f"[ACPDS-OBB] train={counts['train']}, val={counts['val']}")

    # 2) CNRPark-EXT cam1-5 (zaten yerel diskte indirili) + gerçek 4-köşeli poligonları
    cnr_meta = json.loads((CNR_EXT_DIR / "cnr_expanded_manifest.json").read_text(encoding="utf-8"))
    poly_map = load_cnr_polygons()
    for idx, e in enumerate(cnr_meta):
        src_img = Path(e["image"])
        rem = e["remote"]
        if not src_img.exists() or rem not in poly_map:
            continue
        stem = f"cnr_{idx:04d}_{src_img.stem}"
        shutil.copy2(src_img, OBB_DIR / "images" / "train" / f"{stem}.jpg")
        _, _, spots = poly_map[rem]
        lines = []
        for occ, pts_norm in spots:
            coords = quad_to_obb_corners(pts_norm)
            if coords is None:
                continue
            cls_id = 1 if occ else 0
            lines.append(f"{cls_id} " + " ".join(f"{c:.6f}" for c in coords))
        if lines:
            (OBB_DIR / "labels" / "train" / f"{stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
            counts["train"] += 1
            spots_n["train"] += len(lines)

    # 3) CNRPark-EXT cam6 -> val
    manifest = json.loads((MULTICAMERA_DIR / "manifest.json").read_text(encoding="utf-8"))
    for entry in manifest["images"]:
        if entry["camera"] != "cnr_cam6":
            continue
        src_img = MULTICAMERA_DIR / entry["image"]
        if not src_img.exists():
            continue
        stem = f"val_{src_img.stem}"
        shutil.copy2(src_img, OBB_DIR / "images" / "val" / f"{stem}.jpg")
        w, h = float(entry["width"]), float(entry["height"])
        lines = []
        for sp in entry["spots"]:
            pts_norm = [[p[0] / w, p[1] / h] for p in sp["points"]]
            coords = quad_to_obb_corners(pts_norm)
            if coords is None:
                continue
            cls_id = 1 if sp["occupied"] else 0
            lines.append(f"{cls_id} " + " ".join(f"{c:.6f}" for c in coords))
        if lines:
            (OBB_DIR / "labels" / "val" / f"{stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
            counts["val"] += 1
            spots_n["val"] += len(lines)

    yaml_path = OBB_DIR / "data.yaml"
    yaml_path.write_text(
        f"path: {OBB_DIR.resolve().as_posix()}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"names:\n"
        f"  0: empty\n"
        f"  1: occupied\n",
        encoding="utf-8",
    )
    print(f"YOLO-OBB veri seti hazır: train={counts['train']} foto ({spots_n['train']} eğik yer), "
          f"val={counts['val']} foto ({spots_n['val']} eğik yer)")
    return yaml_path


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--epochs", type=int, default=35)
    ap.add_argument("--imgsz", type=int, default=800)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--weights", default="yolo11s-obb.pt")
    args = ap.parse_args()

    yaml_path = export_obb_dataset()

    import torch
    from ultralytics import YOLO

    device = 0 if torch.cuda.is_available() else "cpu"
    print(f"OBB eğitimi başlıyor: {args.weights}, epochs={args.epochs}, imgsz={args.imgsz}, device={device}")

    model = YOLO(args.weights)
    results = model.train(
        data=str(yaml_path),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        workers=2,
        project=str(KOK / "runs" / "auto_spots_obb"),
        name="yolo11s_obb_acpds_cnr",
        exist_ok=True,
        hsv_h=0.02,
        hsv_s=0.6,
        hsv_v=0.4,
        degrees=15.0,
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
    print(f"\nDöndürülmüş (OBB) park yeri modeli kaydedildi: {OUT_MODEL}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
