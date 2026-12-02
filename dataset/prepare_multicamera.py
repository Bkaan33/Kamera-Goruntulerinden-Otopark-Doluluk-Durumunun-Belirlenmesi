"""Çoklu kamera otopark veri seti ve test videosu hazırlama aracı.

MetaPKLot (PKLot + CNRPark-EXT) üzerinden farklı kamera açıları, ışık ve
hava koşullarından (Güneşli, Bulutlu, Yağmurlu) dengeli bir eğitim ve
"hiç görülmemiş kamera" (cross-camera) test seti indirir.

Eğitim kameraları (8 farklı kamera):
    PKLot: PUCPR, UFPR05
    CNRPark-EXT: camera1, camera2, camera3, camera4, camera5, camera6

Hiç görülmemiş test kameraları (3 yeni kamera + depodaki UFPR04):
    CNRPark-EXT: camera7, camera8, camera9

Ayrıca gerçek zamanlı video testi için örnek otopark videosu (carPark.mp4) indirir.

Kullanım:
    python dataset/prepare_multicamera.py
    python dataset/prepare_multicamera.py --skip-video
"""

import argparse
import io
import json
import math
import pickle
import random
import tarfile
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "multicamera"
VIDEO_DIR = ROOT / "videos"

HF_BASE = "https://huggingface.co/datasets/DSBD-Research/MetaPKLot-Dataset/resolve/main/"
CARPARK_VIDEO_URLS = [
    "https://raw.githubusercontent.com/harshbafnaa/car-parking-detection/main/carPark.mp4",
    "https://raw.githubusercontent.com/8harath/Car-Parking-Detection/main/carPark.mp4",
]
CARPARK_POS_URLS = [
    "https://raw.githubusercontent.com/harshbafnaa/car-parking-detection/main/CarParkPos",
    "https://raw.githubusercontent.com/8harath/Car-Parking-Detection/main/CarParkPos",
]

CAMERA_SPECS = [
    # (camera_name, split, archive_path, per_weather_count)
    ("pklot_pucpr", "train", "annotations/original/spots/PKLot/pucpr_spots.tar.xz", 15),
    ("pklot_ufpr05", "train", "annotations/original/spots/PKLot/ufpr05_spots.tar.xz", 15),
    ("cnr_cam1", "train", "annotations/original/spots/CNRPark-EXT/cnr-camera-1_spots.tar.xz", 10),
    ("cnr_cam2", "train", "annotations/original/spots/CNRPark-EXT/cnr-camera-2_spots.tar.xz", 10),
    ("cnr_cam3", "train", "annotations/original/spots/CNRPark-EXT/cnr-camera-3_spots.tar.xz", 10),
    ("cnr_cam4", "train", "annotations/original/spots/CNRPark-EXT/cnr-camera-4_spots.tar.xz", 10),
    ("cnr_cam5", "train", "annotations/original/spots/CNRPark-EXT/cnr-camera-5_spots.tar.xz", 10),
    ("cnr_cam6", "train", "annotations/original/spots/CNRPark-EXT/cnr-camera-6_spots.tar.xz", 10),
    # Tamamen ayrı, eğitimde hiç görülmeyen test kameraları:
    ("cnr_cam7", "test", "annotations/original/spots/CNRPark-EXT/cnr-camera-7_spots.tar.xz", 6),
    ("cnr_cam8", "test", "annotations/original/spots/CNRPark-EXT/cnr-camera-8_spots.tar.xz", 6),
    ("cnr_cam9", "test", "annotations/original/spots/CNRPark-EXT/cnr-camera-9_spots.tar.xz", 6),
]

CLIMATE_MAP = {0: "Rainy", 1: "Cloudy", 2: "Sunny"}


def download_bytes(url: str, timeout: int = 90) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "otopark-doluluk-projesi/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def weather_from_image(img_meta: dict) -> str:
    fn = img_meta["file_name"].upper()
    if "SUNNY" in fn:
        return "Sunny"
    if "RAIN" in fn:
        return "Rainy"
    if "CLOUD" in fn or "OVERCAST" in fn:
        return "Cloudy"
    return CLIMATE_MAP.get(img_meta.get("climate"), "Unknown")


def parse_polygon(ann: dict, width: int, height: int):
    seg = ann.get("segmentation")
    if isinstance(seg, list) and seg and isinstance(seg[0], list) and len(seg[0]) >= 6:
        flat = seg[0]
        pts = [
            [max(0, min(width - 1, round(flat[i]))), max(0, min(height - 1, round(flat[i + 1])))]
            for i in range(0, len(flat) - 1, 2)
        ]
        return pts
    x, y, w, h = ann["bbox"]
    x1, y1 = max(0, math.floor(x)), max(0, math.floor(y))
    x2, y2 = min(width - 1, math.ceil(x + w)), min(height - 1, math.ceil(y + h))
    return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]


def parse_bbox(ann: dict, width: int, height: int):
    x, y, w, h = ann["bbox"]
    left, top = max(0, math.floor(x)), max(0, math.floor(y))
    right, bottom = min(width, math.ceil(x + w)), min(height, math.ceil(y + h))
    return left, top, max(1, right - left), max(1, bottom - top)


def select_stratified(images: list, ann_counts: dict, per_weather: int, rng: random.Random) -> list:
    """Her hava koşulundan farklı gün ve saatlere dağılmış dengeli örnekler seçer."""
    by_weather = defaultdict(list)
    for im in images:
        if ann_counts.get(im["id"], 0) < 5:
            continue
        by_weather[weather_from_image(im)].append(im)

    selected = []
    for weather in ("Sunny", "Cloudy", "Rainy"):
        pool = by_weather.get(weather, [])
        if not pool:
            continue
        # Zaman ve güne göre sıralayıp eşit aralıklarla seç (sabah/öğle/akşam çeşitliliği)
        pool.sort(key=lambda m: (m.get("date", [0, 0, 0]), m.get("time", [0, 0, 0]), m["file_name"]))
        if len(pool) <= per_weather:
            selected.extend(pool)
        else:
            step = len(pool) / per_weather
            picks = [pool[int(i * step + rng.uniform(0, step * 0.5)) % len(pool)] for i in range(per_weather)]
            seen = set()
            for p in picks:
                if p["id"] not in seen:
                    seen.add(p["id"])
                    selected.append(p)
    return selected


def load_camera_archive(archive_path: str) -> dict:
    raw = download_bytes(HF_BASE + archive_path, timeout=120)
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:xz") as tf:
        member = next(m for m in tf.getmembers() if m.isfile() and m.name.endswith(".json"))
        return json.load(tf.extractfile(member))


def download_image_task(item: dict) -> tuple[str, bool, str]:
    dst = Path(item["local_path"])
    if dst.exists() and dst.stat().st_size > 1000:
        return item["local_rel"], True, "cached"
    dst.parent.mkdir(parents=True, exist_ok=True)
    url = HF_BASE + item["remote_file"]
    try:
        data = download_bytes(url, timeout=60)
        dst.write_bytes(data)
        return item["local_rel"], True, "downloaded"
    except Exception as exc:
        return item["local_rel"], False, str(exc)


def download_test_video():
    VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    target = VIDEO_DIR / "carPark.mp4"
    if not (target.exists() and target.stat().st_size > 100_000):
        for url in CARPARK_VIDEO_URLS:
            try:
                print(f"[Video] İndiriliyor: {url}")
                data = download_bytes(url, timeout=120)
                if len(data) > 100_000:
                    target.write_bytes(data)
                    print(f"[Video] Kaydedildi ({len(data) / 1e6:.1f} MB): {target}")
                    break
            except Exception as exc:
                print(f"[Video] Başarısız ({url}): {exc}")
    else:
        print(f"[Video] Mevcut: {target}")

    roi_target = VIDEO_DIR / "carPark_rois.json"
    if not roi_target.exists():
        for url in CARPARK_POS_URLS:
            try:
                raw = download_bytes(url, timeout=60)
                pos = pickle.loads(raw)
                spots = [{"id": i, "x": int(x), "y": int(y), "width": 107, "height": 48}
                         for i, (x, y) in enumerate(pos)]
                roi_target.write_text(json.dumps(
                    {"image": "carPark.mp4", "image_width": 1100, "image_height": 720, "spots": spots},
                    indent=2,
                ) + "\n", encoding="utf-8")
                print(f"[Video] {len(spots)} park alanı ROI kaydedildi: {roi_target}")
                break
            except Exception as exc:
                print(f"[Video] ROI indirilemedi ({url}): {exc}")
    return target if target.exists() else None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--scale", type=float, default=1.0,
                    help="Örnek sayısını ölçekle (ör. hızlı test için 0.5)")
    ap.add_argument("--skip-video", action="store_true")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    manifest_entries = []
    download_queue = []

    for cam_name, split, archive_path, per_weather in CAMERA_SPECS:
        k = max(2, round(per_weather * args.scale))
        print(f"[{split.upper():<5}] {cam_name:<14} arşivi okunuyor ({archive_path})...")
        coco = load_camera_archive(archive_path)

        per_img_anns = defaultdict(list)
        for ann in coco["annotations"]:
            per_img_anns[ann["image_id"]].append(ann)

        ann_counts = {img_id: len(anns) for img_id, anns in per_img_anns.items()}
        chosen = select_stratified(coco["images"], ann_counts, k, rng)
        print(f"        -> {len(chosen)} fotoğraf seçildi (toplam aday: {len(coco['images'])})")

        for idx, im in enumerate(chosen):
            weather = weather_from_image(im)
            w, h = int(im["width"]), int(im["height"])
            fname = f"{cam_name}_{weather.lower()}_{idx:03d}_{Path(im['file_name']).name}"
            local_rel = f"images/{split}/{cam_name}/{fname}"
            local_path = OUT_DIR / local_rel

            anns = sorted(per_img_anns[im["id"]], key=lambda a: (a["bbox"][1], a["bbox"][0]))
            spots = []
            for s_idx, a in enumerate(anns):
                bx, by, bw, bh = parse_bbox(a, w, h)
                pts = parse_polygon(a, w, h)
                spots.append({
                    "id": s_idx,
                    "x": bx,
                    "y": by,
                    "width": bw,
                    "height": bh,
                    "points": pts,
                    "occupied": int(a["category_id"]) == 1,
                })

            entry = {
                "camera": cam_name,
                "split": split,
                "weather": weather,
                "image": local_rel,
                "remote_file": im["file_name"],
                "width": w,
                "height": h,
                "spots": spots,
            }
            manifest_entries.append(entry)
            download_queue.append({
                "local_rel": local_rel,
                "local_path": str(local_path),
                "remote_file": im["file_name"],
            })

    print(f"\nToplam {len(download_queue)} görüntü indiriliyor ({args.workers} iş parçacığı)...")
    ok_set = set()
    failed = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(download_image_task, item) for item in download_queue]
        done = 0
        for fut in as_completed(futs):
            rel, ok, status = fut.result()
            done += 1
            if ok:
                ok_set.add(rel)
            else:
                failed += 1
                print(f"  Hata ({rel}): {status}")
            if done % 40 == 0 or done == len(download_queue):
                print(f"  İlerleme: {done}/{len(download_queue)} (başarısız: {failed})")

    valid_entries = [e for e in manifest_entries if e["image"] in ok_set]
    train_entries = [e for e in valid_entries if e["split"] == "train"]
    test_entries = [e for e in valid_entries if e["split"] == "test"]
    train_spots = sum(len(e["spots"]) for e in train_entries)
    test_spots = sum(len(e["spots"]) for e in test_entries)

    manifest = {
        "source": "DSBD-Research/MetaPKLot-Dataset (PKLot + CNRPark-EXT)",
        "license": "CC BY 4.0 / Academic Research",
        "train_cameras": sorted({e["camera"] for e in train_entries}),
        "test_cameras": sorted({e["camera"] for e in test_entries}),
        "summary": {
            "train_images": len(train_entries),
            "train_spots": train_spots,
            "test_images": len(test_entries),
            "test_spots": test_spots,
        },
        "images": valid_entries,
    }
    manifest_path = OUT_DIR / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print("\n--- Özet ---")
    print(f"Eğitim ({len(manifest['train_cameras'])} kamera): {len(train_entries)} görüntü, {train_spots} park yeri")
    print(f"Test   ({len(manifest['test_cameras'])} yeni kamera): {len(test_entries)} görüntü, {test_spots} park yeri")
    print(f"Manifest: {manifest_path}")

    if not args.skip_video:
        download_test_video()


if __name__ == "__main__":
    main()
