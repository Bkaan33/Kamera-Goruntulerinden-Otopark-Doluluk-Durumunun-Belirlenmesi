"""Her kamera ve videoda boş referans gerektirmeden çalışan evrensel otopark dedektörleri.

Üç mod sunar (hepsi ParkingDetector ile aynı detect(frame) arayüzünü kullanır):
  1. YOLOParkingDetector:
       Ultralytics YOLO (tespit veya segmentasyon) ile araçları bulur, park alanı
       poligonlarıyla kesişim (IoA / maske kapsama) oranına göre dolu/boş kararı verir.
       ROI verilmezse (--auto) sıfır-ROI modunda tüm araçları canlı sayar.
  2. CNNSpotDetector:
       8 farklı otopark kamerasıyla (MetaPKLot: PKLot + CNRPark-EXT) eğitilmiş
       MobileNetV3-Small modeliyle her park yeri kırpımını tek GPU/CPU batch'inde
       dolu/boş olarak sınıflandırır.
  3. HybridParkingDetector:
       CNNSpotDetector + YOLOParkingDetector puanlarını birleştirerek hem
       kısmi ağaç/gölge engellerine hem de farklı kamera açılarına karşı en yüksek
       genelleme başarısını verir.
"""

from collections import deque
from pathlib import Path

import cv2
import numpy as np

from parking_detector import kose_noktalari

KOK = Path(__file__).resolve().parent.parent
VARSAYILAN_CNN_MODEL = KOK / "models" / "spot_classifier.pt"
VARSAYILAN_AUTO_SPOT_OBB_MODEL = KOK / "models" / "auto_spot_obb.pt"
VARSAYILAN_AUTO_SPOT_MODEL = KOK / "models" / "auto_spot_yolo.pt"
VARSAYILAN_YOLO_AGIRLIK = "yolo11s-seg.pt"
VARSAYILAN_OBB_AGIRLIK = "yolo11s-obb.pt"

# COCO araç sınıfları: car=2, motorcycle=3, bus=5, truck=7
ARAC_SINIFLARI = {2, 3, 5, 7}
# DOTA OBB araç sınıfları: large vehicle=9, small vehicle=10
OBB_ARAC_SINIFLARI = {9, 10}


def _select_device(device=None):
    import torch

    if device:
        return device
    return "cuda:0" if torch.cuda.is_available() else "cpu"


def _crop_spot(frame: np.ndarray, roi: dict, pad_ratio: float = 0.08) -> np.ndarray:
    """Park yeri etrafından hafif bağlam payıyla (pad) kırpım çıkarır."""
    h_img, w_img = frame.shape[:2]
    pts = np.asarray(kose_noktalari(roi), dtype=np.int32)
    x1, y1 = int(pts[:, 0].min()), int(pts[:, 1].min())
    x2, y2 = int(pts[:, 0].max()), int(pts[:, 1].max())
    bw, bh = max(1, x2 - x1), max(1, y2 - y1)
    px, py = int(round(bw * pad_ratio)), int(round(bh * pad_ratio))
    cx1, cy1 = max(0, x1 - px), max(0, y1 - py)
    cx2, cy2 = min(w_img, x2 + px), min(h_img, y2 + py)
    crop = frame[cy1:cy2, cx1:cx2]
    if crop.size == 0:
        return np.zeros((96, 96, 3), dtype=np.uint8)
    return crop


def _build_spot_masks(rois: list, shape: tuple[int, int]) -> list[tuple[dict, np.ndarray, float]]:
    """Her ROI için (roi, lokal bbox + poligon maskesi, alan) ön hesaplaması."""
    h_img, w_img = shape
    prepared = []
    for roi in rois:
        pts = np.asarray(kose_noktalari(roi), dtype=np.int32)
        x1 = max(0, int(pts[:, 0].min()))
        y1 = max(0, int(pts[:, 1].min()))
        x2 = min(w_img, int(pts[:, 0].max()) + 1)
        y2 = min(h_img, int(pts[:, 1].max()) + 1)
        if x2 <= x1 or y2 <= y1:
            prepared.append((roi, None, 0.0))
            continue
        mask = np.zeros((y2 - y1, x2 - x1), dtype=np.uint8)
        cv2.fillPoly(mask, [pts - [x1, y1]], 1)
        area = float(mask.sum())
        prepared.append((roi, (x1, y1, x2, y2, mask), area))
    return prepared


class YOLOParkingDetector:
    """Ultralytics YOLO (tespit / segmentasyon / OBB kuşbakışı) tabanlı evrensel otopark dedektörü.

    auto_aerial=True iken ilk karede standart CCTV modeli çok az araç bulursa
    otomatik olarak kuşbakışı/drone modeli (yolo11s-obb.pt) dener ve daha çok
    araç bulan modele kilitlenir.
    """

    def __init__(
        self,
        rois=None,
        weights: str = VARSAYILAN_YOLO_AGIRLIK,
        obb_weights: str = VARSAYILAN_OBB_AGIRLIK,
        esik: float = 0.25,
        conf: float = 0.20,
        imgsz: int = 960,
        gecmis: int = 1,
        device=None,
        auto_aerial: bool = True,
    ):
        from ultralytics import YOLO

        self.rois = rois or []
        self.esik = 0.25 if esik is None else float(esik)
        self.conf = float(conf)
        self.imgsz = int(imgsz)
        self.device = _select_device(device)
        self.model = YOLO(weights)
        self.weights = weights
        self.obb_weights = obb_weights
        self.is_obb = "obb" in str(weights).lower()
        self.auto_aerial = bool(auto_aerial) and not self.is_obb
        self._perspective_checked = self.is_obb
        self.referansli = False
        self.auto_mode = len(self.rois) == 0
        self._gecmis = {r["id"]: deque(maxlen=max(1, gecmis)) for r in self.rois}
        self._cached_shape = None
        self._spot_masks = []
        self.last_vehicles = []

    def _ensure_masks(self, shape: tuple[int, int]):
        if self._cached_shape != shape:
            self._cached_shape = shape
            self._spot_masks = _build_spot_masks(self.rois, shape)

    def _run_model(self, model, frame: np.ndarray, is_obb: bool) -> tuple[np.ndarray, list[dict]]:
        h_img, w_img = frame.shape[:2]
        classes = sorted(OBB_ARAC_SINIFLARI) if is_obb else sorted(ARAC_SINIFLARI)
        res = model.predict(
            frame,
            conf=self.conf,
            imgsz=self.imgsz,
            classes=classes,
            agnostic_nms=True,
            device=self.device,
            verbose=False,
        )[0]

        vehicle_map = np.zeros((h_img, w_img), dtype=np.float32)
        vehicles = []

        if is_obb:
            obb = res.obb
            if obb is None or len(obb) == 0:
                return vehicle_map, vehicles
            polys = obb.xyxyxyxy.cpu().numpy()
            confs = obb.conf.cpu().numpy()
            clss = obb.cls.cpu().numpy().astype(int)
            for i in range(len(polys)):
                pts = np.round(polys[i]).astype(np.int32)
                pts[:, 0] = np.clip(pts[:, 0], 0, w_img - 1)
                pts[:, 1] = np.clip(pts[:, 1], 0, h_img - 1)
                cv2.fillPoly(vehicle_map, [pts], 1.0)
                x1, y1 = int(pts[:, 0].min()), int(pts[:, 1].min())
                x2, y2 = int(pts[:, 0].max()), int(pts[:, 1].max())
                vehicles.append({
                    "box": (x1, y1, x2, y2),
                    "points": pts,
                    "conf": float(confs[i]),
                    "cls": int(clss[i]),
                })
            return vehicle_map, vehicles

        boxes = res.boxes
        if boxes is None or len(boxes) == 0:
            return vehicle_map, vehicles

        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        clss = boxes.cls.cpu().numpy().astype(int)

        has_masks = res.masks is not None and res.masks.data is not None and len(res.masks.data) == len(xyxy)
        masks_np = res.masks.data.cpu().numpy() if has_masks else None

        for i in range(len(xyxy)):
            x1, y1, x2, y2 = [int(round(v)) for v in xyxy[i]]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w_img, x2), min(h_img, y2)
            c = float(confs[i])
            pts = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.int32)
            vehicles.append({"box": (x1, y1, x2, y2), "points": pts, "conf": c, "cls": int(clss[i])})

            if has_masks:
                m = masks_np[i]
                if m.shape != (h_img, w_img):
                    m = cv2.resize(m, (w_img, h_img), interpolation=cv2.INTER_NEAREST)
                np.maximum(vehicle_map, (m > 0.5).astype(np.float32), out=vehicle_map)
            else:
                bh = max(1, y2 - y1)
                split_y = y1 + int(bh * 0.25)
                vehicle_map[y1:split_y, x1:x2] = np.maximum(vehicle_map[y1:split_y, x1:x2], 0.5)
                vehicle_map[split_y:y2, x1:x2] = 1.0

        return vehicle_map, vehicles

    def _extract_vehicle_map(self, frame: np.ndarray) -> tuple[np.ndarray, list[dict]]:
        """Karedeki tüm araçları tespit eder; ilk karede kuşbakışı açı varsa OBB'ye geçer."""
        vehicle_map, vehicles = self._run_model(self.model, frame, self.is_obb)

        if self.auto_aerial and not self._perspective_checked:
            self._perspective_checked = True
            if len(vehicles) < 3:
                from ultralytics import YOLO
                obb_model = YOLO(self.obb_weights)
                obb_map, obb_vehicles = self._run_model(obb_model, frame, is_obb=True)
                if len(obb_vehicles) > len(vehicles):
                    self.model = obb_model
                    self.weights = self.obb_weights
                    self.is_obb = True
                    print(f"[Otomatik Açı Algılama] Kuşbakışı/drone açısı tespit edildi -> {self.obb_weights} ({len(obb_vehicles)} araç)")
                    return obb_map, obb_vehicles

        return vehicle_map, vehicles

    def score_frame(self, frame: np.ndarray) -> dict[int, float]:
        """Her ROI id için [0, 1] aralığında araç kapsama puanı döndürür."""
        h_img, w_img = frame.shape[:2]
        vehicle_map, vehicles = self._extract_vehicle_map(frame)
        self.last_vehicles = vehicles

        if self.auto_mode:
            return {}

        self._ensure_masks((h_img, w_img))
        scores = {}
        for roi, info, area in self._spot_masks:
            if info is None or area <= 0:
                scores[roi["id"]] = 0.0
                continue
            x1, y1, x2, y2, mask = info
            patch = vehicle_map[y1:y2, x1:x2]
            overlap = float((patch * mask).sum()) / area
            scores[roi["id"]] = min(1.0, max(0.0, overlap))
        return scores

    def detect(self, frame: np.ndarray) -> list[dict]:
        if frame is None or frame.size == 0:
            raise ValueError("Boş kare alındı.")

        if self.auto_mode:
            _, vehicles = self._extract_vehicle_map(frame)
            self.last_vehicles = vehicles
            sonuclar = []
            for idx, v in enumerate(vehicles):
                sonuclar.append({
                    "id": idx,
                    "occupied": True,
                    "ratio": round(v["conf"], 4),
                    "score": round(v["conf"], 4),
                    "points": v["points"],
                })
            return sonuclar

        scores = self.score_frame(frame)
        sonuclar = []
        for roi in self.rois:
            puan = scores[roi["id"]]
            if roi.get("visible", True):
                gecmis = self._gecmis[roi["id"]]
                gecmis.append(puan > self.esik)
                dolu = sum(gecmis) > len(gecmis) / 2
            else:
                dolu = None
            sonuclar.append({
                "id": roi["id"],
                "occupied": dolu,
                "ratio": round(puan, 4),
                "score": round(puan, 4),
                "points": kose_noktalari(roi),
            })
        return sonuclar


def build_mobilenet_spot_model(pretrained: bool = False):
    """Tek çıkışlı (dolu logit) hafif MobileNetV3-Small sınıflandırıcısı kurar."""
    import torch.nn as nn
    from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

    weights = MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
    net = mobilenet_v3_small(weights=weights)
    in_features = net.classifier[-1].in_features
    net.classifier[-1] = nn.Linear(in_features, 1)
    return net


class CNNSpotDetector:
    """Çoklu kamera (MetaPKLot) ile eğitilmiş MobileNetV3-Small park yeri sınıflandırıcısı."""

    MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def __init__(
        self,
        rois: list,
        model_path=VARSAYILAN_CNN_MODEL,
        esik: float = 0.5,
        gecmis: int = 1,
        device=None,
    ):
        import torch

        self.rois = rois
        self.device = torch.device(_select_device(device))
        ckpt = torch.load(str(model_path), map_location=self.device, weights_only=False)
        self.img_size = int(ckpt.get("img_size", 96))
        self.pad_ratio = float(ckpt.get("pad_ratio", 0.08))
        self.esik = float(ckpt.get("threshold", 0.5)) if esik is None else float(esik)
        self.net = build_mobilenet_spot_model(pretrained=False)
        self.net.load_state_dict(ckpt["state_dict"])
        self.net.to(self.device).eval()
        self.referansli = False
        self.auto_mode = False
        self._gecmis = {r["id"]: deque(maxlen=max(1, gecmis)) for r in self.rois}
        self._torch = torch

    def score_frame(self, frame: np.ndarray) -> dict[int, float]:
        if not self.rois:
            return {}
        crops = []
        for roi in self.rois:
            crop = _crop_spot(frame, roi, self.pad_ratio)
            crop = cv2.resize(crop, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR)
            crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            crop = (crop - self.MEAN) / self.STD
            crops.append(crop.transpose(2, 0, 1))

        batch = self._torch.from_numpy(np.stack(crops, axis=0)).to(self.device)
        with self._torch.inference_mode():
            logits = self.net(batch).squeeze(-1)
            probs = self._torch.sigmoid(logits).cpu().numpy()

        return {roi["id"]: float(p) for roi, p in zip(self.rois, probs)}

    def detect(self, frame: np.ndarray) -> list[dict]:
        if frame is None or frame.size == 0:
            raise ValueError("Boş kare alındı.")
        scores = self.score_frame(frame)
        sonuclar = []
        for roi in self.rois:
            puan = scores[roi["id"]]
            if roi.get("visible", True):
                gecmis = self._gecmis[roi["id"]]
                gecmis.append(puan > self.esik)
                dolu = sum(gecmis) > len(gecmis) / 2
            else:
                dolu = None
            sonuclar.append({
                "id": roi["id"],
                "occupied": dolu,
                "ratio": round(puan, 4),
                "score": round(puan, 4),
                "points": kose_noktalari(roi),
            })
        return sonuclar


class HybridParkingDetector:
    """Çoklu kamera CNN + YOLO segmentasyon hibrit dedektörü.

    Her iki modelin avantajını birleştirir:
      - CNN (MobileNetV3-Small): ağaç/gölge/uzak açı/kısmi kapanmalarda yüksek genelleme
      - YOLO11-seg: tamamen farklı açılarda/araç tiplerinde kesin nesne doğrulaması
    """

    def __init__(
        self,
        rois: list,
        cnn_path=VARSAYILAN_CNN_MODEL,
        yolo_weights: str = VARSAYILAN_YOLO_AGIRLIK,
        cnn_weight: float = 0.65,
        esik: float = 0.45,
        gecmis: int = 1,
        device=None,
    ):
        self.rois = rois
        self.cnn = CNNSpotDetector(rois, model_path=cnn_path, esik=0.5, gecmis=1, device=device)
        self.yolo = YOLOParkingDetector(rois, weights=yolo_weights, esik=0.25, gecmis=1, device=device)
        self.cnn_weight = float(cnn_weight)
        self.esik = 0.45 if esik is None else float(esik)
        self.referansli = False
        self.auto_mode = False
        self._gecmis = {r["id"]: deque(maxlen=max(1, gecmis)) for r in self.rois}

    def detect(self, frame: np.ndarray) -> list[dict]:
        if frame is None or frame.size == 0:
            raise ValueError("Boş kare alındı.")
        cnn_scores = self.cnn.score_frame(frame)
        yolo_scores = self.yolo.score_frame(frame)

        sonuclar = []
        for roi in self.rois:
            rid = roi["id"]
            # YOLO kapsama oranı 0..1 arası (0.40 üstü güçlü araç sinyali)
            y_norm = min(1.0, yolo_scores[rid] / 0.40)
            puan = self.cnn_weight * cnn_scores[rid] + (1.0 - self.cnn_weight) * y_norm
            # Park yerinin %55'inden fazlası gerçek bir YOLO araç maskesi/OBB ile kaplıysa kesin dolu say
            if yolo_scores[rid] >= 0.55:
                puan = max(puan, min(1.0, yolo_scores[rid]))
            if roi.get("visible", True):
                gecmis = self._gecmis[rid]
                gecmis.append(puan > self.esik)
                dolu = sum(gecmis) > len(gecmis) / 2
            else:
                dolu = None
            sonuclar.append({
                "id": rid,
                "occupied": dolu,
                "ratio": round(yolo_scores[rid], 4),
                "score": round(puan, 4),
                "points": kose_noktalari(roi),
            })
        return sonuclar


def _infer_aerial_empty_spots(
    cars: list[dict],
    img_w: int,
    img_h: int,
) -> tuple[list[dict], list[dict]]:
    """Kuşbakışı/drone görüntüsünde park sıralarını ayırır, sıra dışı yalnız araçları eler
    ve sıralardaki boş park yeri adaylarını çıkarır.

    Returns:
        (parked_cars, candidate_gap_spots)
    """
    if len(cars) < 4:
        return cars, []

    # Baskın araç yönü: her aracın uzun kenar açısı (0..pi arası, 2*theta ortalama vektörüyle)
    angles = []
    short_sides = []
    long_sides = []
    for c in cars:
        pts = c["points"].astype(np.float32)
        e0 = pts[1] - pts[0]
        e1 = pts[2] - pts[1]
        l0, l1 = float(np.linalg.norm(e0)), float(np.linalg.norm(e1))
        if l0 >= l1:
            long_v, long_l, short_l = e0, l0, l1
        else:
            long_v, long_l, short_l = e1, l1, l0
        if short_l < 8 or long_l < 12:
            continue
        ang = float(np.arctan2(long_v[1], long_v[0])) % np.pi
        angles.append(ang)
        short_sides.append(short_l)
        long_sides.append(long_l)

    if len(angles) < 4:
        return cars, []

    med_short = float(np.median(short_sides))
    med_long = float(np.median(long_sides))
    # Baskın uzun kenar açısı (araçların burun-kuyruk yönü = sıra-arası eksen v)
    mean_2a = float(np.arctan2(np.mean(np.sin(2 * np.array(angles))), np.mean(np.cos(2 * np.array(angles)))))
    v_ang = (0.5 * mean_2a) % np.pi
    u_ang = v_ang + np.pi / 2.0  # Araçların yan yana dizildiği sıra ekseni

    u_dir = np.array([np.cos(u_ang), np.sin(u_ang)], dtype=np.float32)
    v_dir = np.array([np.cos(v_ang), np.sin(v_ang)], dtype=np.float32)

    # Her aracı (u, v) uzayına yansıt
    projected = []
    for c in cars:
        center = c["points"].astype(np.float32).mean(axis=0)
        u = float(np.dot(center, u_dir))
        v = float(np.dot(center, v_dir))
        projected.append((u, v, center, c))

    # v eksenine göre sıralara ayır
    projected.sort(key=lambda t: t[1])
    rows: list[list] = []
    row_v_thresh = med_long * 0.62
    for item in projected:
        if not rows:
            rows.append([item])
            continue
        row_v = float(np.mean([x[1] for x in rows[-1]]))
        if abs(item[1] - row_v) <= row_v_thresh:
            rows[-1].append(item)
        else:
            rows.append([item])

    # Park sırası olmayan tekil/yol araçlarını ele (en az 2 büyük sıra varsa)
    valid_rows = [r for r in rows if len(r) >= 2]
    if len(valid_rows) >= 2 and sum(len(r) for r in valid_rows) >= 8:
        parked_cars = [item[3] for r in valid_rows for item in r]
    else:
        parked_cars = cars

    # Yakın komşu mesafelerinden tipik park yeri adımı (pitch) hesapla
    near_gaps = []
    for row in valid_rows:
        row.sort(key=lambda t: t[0])
        for i in range(len(row) - 1):
            du = row[i + 1][0] - row[i][0]
            if 0.85 * med_short <= du <= 1.65 * med_short:
                near_gaps.append(du)

    pitch = float(np.median(near_gaps)) if len(near_gaps) >= 3 else med_short * 1.18
    pitch = max(med_short * 1.02, min(pitch, med_short * 1.45))

    half_u = (med_short * 0.48) * u_dir
    half_v = (med_long * 0.46) * v_dir

    # Mevcut araçların merkezleri (çakışma kontrolü)
    car_uv = [(t[0], t[1]) for r in valid_rows for t in r]

    def make_candidate(uc: float, vc: float, is_edge: bool = False):
        if any(abs(uc - cu) < med_short * 0.65 and abs(vc - cv) < med_long * 0.55 for cu, cv in car_uv):
            return None
        center = uc * u_dir + vc * v_dir
        if not (0 <= center[0] < img_w and 0 <= center[1] < img_h):
            return None
        corners = np.array([
            center - half_u - half_v,
            center + half_u - half_v,
            center + half_u + half_v,
            center - half_u + half_v,
        ], dtype=np.float32)
        ox1, oy1 = max(0.0, float(corners[:, 0].min())), max(0.0, float(corners[:, 1].min()))
        ox2, oy2 = min(float(img_w), float(corners[:, 0].max())), min(float(img_h), float(corners[:, 1].max()))
        full_area = max(1.0, (float(corners[:, 0].max()) - float(corners[:, 0].min()))
                        * (float(corners[:, 1].max()) - float(corners[:, 1].min())))
        if max(0.0, ox2 - ox1) * max(0.0, oy2 - oy1) / full_area < 0.75:
            return None
        pts = np.round(corners).astype(np.int32)
        pts[:, 0] = np.clip(pts[:, 0], 0, img_w - 1)
        pts[:, 1] = np.clip(pts[:, 1], 0, img_h - 1)
        car_uv.append((uc, vc))
        return {"occupied": False, "score": 0.85, "points": pts, "is_edge": is_edge}

    empty_spots = []

    # 1) Sıra içi boşluklar (ardışık araçlar arası)
    for row in valid_rows:
        row.sort(key=lambda t: t[0])
        for i in range(len(row) - 1):
            u1, v1, _, _ = row[i]
            u2, v2, _, _ = row[i + 1]
            gap = u2 - u1
            if gap < 1.68 * pitch or gap > 5.8 * pitch:
                continue
            n_empty = max(1, int(round(gap / pitch)) - 1)
            step = gap / (n_empty + 1)
            for k in range(1, n_empty + 1):
                uc = u1 + k * step
                vc = v1 + (v2 - v1) * (k / (n_empty + 1))
                cand = make_candidate(uc, vc)
                if cand is not None:
                    empty_spots.append(cand)

    # 2) Sıra başı ve sıra sonu tamamlama
    if len(valid_rows) >= 2:
        row_spans = [(min(t[0] for t in r), max(t[0] for t in r), float(np.mean([t[1] for t in r]))) for r in valid_rows]
        global_u_min = min(s[0] for s in row_spans)
        global_u_max = max(s[1] for s in row_spans)

        for row, (r_min, r_max, r_v) in zip(valid_rows, row_spans):
            u_cur = r_min - pitch
            steps = 0
            while u_cur >= global_u_min - 0.15 * pitch and steps < 3:
                cand = make_candidate(u_cur, r_v, is_edge=True)
                if cand is not None:
                    empty_spots.append(cand)
                u_cur -= pitch
                steps += 1

            u_cur = r_max + pitch
            steps = 0
            while u_cur <= global_u_max + 0.15 * pitch and steps < 3:
                cand = make_candidate(u_cur, r_v, is_edge=True)
                if cand is not None:
                    empty_spots.append(cand)
                u_cur += pitch
                steps += 1

    return parked_cars, empty_spots


class AutoSpotYOLODetector:
    """Sıfır-ROI evrensel otomatik otopark tarayıcısı (hem CCTV hem Kuşbakışı/Drone!).

    İlk karede kamera açısını otomatik algılar:
      - CCTV / eğik açı: 8 kamerayla eğitilmiş YOLO11s (models/auto_spot_yolo.pt)
        ile doğrudan empty (yeşil) + occupied (kırmızı) park yerlerini bulur.
      - Kuşbakışı / 90° drone açısı: YOLO11s-OBB (DOTA) ile tüm araçları döndürülmüş
        kutularla tespit eder ve araç sıraları arasındaki boş park yerlerini geometriyle
        otomatik çıkarır!
    """

    def __init__(
        self,
        model_path=None,
        coco_weights: str = VARSAYILAN_YOLO_AGIRLIK,
        obb_weights: str = VARSAYILAN_OBB_AGIRLIK,
        esik: float = 0.24,
        imgsz: int = 960,
        device=None,
    ):
        from ultralytics import YOLO

        if model_path is None:
            model_path = (
                VARSAYILAN_AUTO_SPOT_OBB_MODEL
                if VARSAYILAN_AUTO_SPOT_OBB_MODEL.exists()
                else VARSAYILAN_AUTO_SPOT_MODEL
            )
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Otomatik park yeri modeli bulunamadı: {self.model_path}. "
                "Önce 'python tests/train_auto_spot_obb.py' veya 'train_auto_spot_yolo.py' çalıştırın."
            )
        self.device = _select_device(device)
        self.coco_model = YOLO(coco_weights)
        self.cctv_model = YOLO(str(self.model_path))
        self.cctv_is_obb = getattr(self.cctv_model, "task", "") == "obb" or "obb" in self.model_path.name.lower()
        self.obb_weights = obb_weights
        self.obb_model = YOLO(self.obb_weights)
        self.cnn_verifier = (
            CNNSpotDetector([], model_path=VARSAYILAN_CNN_MODEL, device=self.device)
            if VARSAYILAN_CNN_MODEL.exists() else None
        )
        self.esik = 0.22 if esik is None else float(esik)
        self.imgsz = int(imgsz)
        self.referansli = False
        self.auto_mode = False  # Boş + Dolu sayacı aktif olsun!
        self.active_perspective = None  # "cctv" | "aerial"

    def _run_cctv(self, frame: np.ndarray) -> list[dict]:
        """CCTV/eğik açı: auto_spot_obb.pt ile hem eğik BOŞ hem eğik DOLU park yerlerini bulur.

        Dışarıdaki caddeden/yoldan geçen araçları park yeri sanmamak için birincil kaynak
        otopark içi eğitimli OBB modelidir; COCO yalnızca otopark sınırları (convex hull)
        içinde kaçırılan araçları tamamlamak için kullanılır.
        """
        h_img, w_img = frame.shape[:2]
        img_area = float(w_img * h_img)
        conf = max(0.10, min(0.90, float(self.esik)))

        # 1) Birincil otopark modeli (auto_spot_obb.pt -> hem empty=0 hem occupied=1 döndürülmüş kutu)
        rs = self.cctv_model.predict(
            frame,
            conf=max(0.24, conf),
            iou=0.45,
            agnostic_nms=True,
            imgsz=self.imgsz,
            device=self.device,
            verbose=False,
        )[0]

        obb_occ = []
        obb_empty = []
        if self.cctv_is_obb and rs.obb is not None and len(rs.obb) > 0:
            polys = rs.obb.xyxyxyxy.cpu().numpy()
            confs = rs.obb.conf.cpu().numpy()
            clss = rs.obb.cls.cpu().numpy().astype(int)
            for i in range(len(polys)):
                pts = np.round(polys[i]).astype(np.int32)
                pts[:, 0] = np.clip(pts[:, 0], 0, w_img - 1)
                pts[:, 1] = np.clip(pts[:, 1], 0, h_img - 1)
                area = float(cv2.contourArea(pts))
                if area > img_area * 0.12 or area < 200:
                    continue
                if int(clss[i]) == 1:
                    obb_occ.append((pts, float(confs[i])))
                else:
                    obb_empty.append((pts, float(confs[i])))
        elif rs.boxes is not None and len(rs.boxes) > 0:
            xyxy = rs.boxes.xyxy.cpu().numpy()
            confs = rs.boxes.conf.cpu().numpy()
            clss = rs.boxes.cls.cpu().numpy().astype(int)
            for i in range(len(xyxy)):
                x1, y1, x2, y2 = [max(0, int(round(v))) for v in xyxy[i]]
                x2, y2 = min(w_img - 1, x2), min(h_img - 1, y2)
                pts = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.int32)
                area = float(cv2.contourArea(pts))
                if area > img_area * 0.12 or area < 200:
                    continue
                if int(clss[i]) == 1:
                    obb_occ.append((pts, float(confs[i])))
                else:
                    obb_empty.append((pts, float(confs[i])))

        # Otopark bölgesi maskesi (OBB tespitlerinin dışbükey zarfı -> dış cadde/yol araçlarını eler!)
        all_lot_pts = [p for p, _ in (obb_occ + obb_empty)]
        lot_hull = None
        if len(all_lot_pts) >= 5:
            stacked = np.vstack(all_lot_pts).astype(np.int32)
            lot_hull = cv2.convexHull(stacked)

        # OBB dolu araçların maskesi
        occ_mask = np.zeros((h_img, w_img), dtype=np.uint8)
        cars = []
        for pts, sc in obb_occ:
            cv2.fillPoly(occ_mask, [pts], 1)
            cars.append({
                "id": len(cars),
                "occupied": True,
                "ratio": round(sc, 4),
                "score": round(sc, 4),
                "points": pts,
            })

        # 2) Yalnızca otopark zarfı (lot_hull) İÇİNDE kalıp OBB'nin kaçırdığı araçları COCO ile tamamla
        rc = self.coco_model.predict(
            frame,
            conf=max(0.28, conf),
            iou=0.45,
            classes=sorted(ARAC_SINIFLARI),
            imgsz=max(self.imgsz, 1280),
            agnostic_nms=True,
            device=self.device,
            verbose=False,
        )[0]
        if rc.boxes is not None and len(rc.boxes) > 0:
            xyxy = rc.boxes.xyxy.cpu().numpy()
            confs = rc.boxes.conf.cpu().numpy()
            has_seg = rc.masks is not None and rc.masks.xy is not None and len(rc.masks.xy) == len(xyxy)
            for i in range(len(xyxy)):
                x1, y1, x2, y2 = [max(0, int(round(v))) for v in xyxy[i]]
                x2, y2 = min(w_img - 1, x2), min(h_img - 1, y2)
                area = max(1, (x2 - x1) * (y2 - y1))
                if area < 250:
                    continue
                cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
                # Otopark zarfı varsa, zarfın dışındaki cadde/yol araçlarını KESİNLİKLE alma!
                if lot_hull is not None and cv2.pointPolygonTest(lot_hull, (cx, cy), False) < 0:
                    continue
                # Zaten OBB dolu kutusuyla örtüşüyorsa ekleme
                ov = float(occ_mask[y1:y2, x1:x2].sum()) / area
                if ov > 0.30:
                    continue
                # Segmentasyon konturundan sıkı 4-köşeli eğik kutu (minAreaRect) üret
                pts = None
                if has_seg and len(rc.masks.xy[i]) >= 5:
                    contour = rc.masks.xy[i].astype(np.float32)
                    rect = cv2.minAreaRect(contour)
                    box4 = np.round(cv2.boxPoints(rect)).astype(np.int32)
                    box4[:, 0] = np.clip(box4[:, 0], 0, w_img - 1)
                    box4[:, 1] = np.clip(box4[:, 1], 0, h_img - 1)
                    if cv2.contourArea(box4) >= 180:
                        pts = box4
                if pts is None:
                    pts = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.int32)
                cv2.fillPoly(occ_mask, [pts], 1)
                c = float(confs[i])
                cars.append({
                    "id": len(cars),
                    "occupied": True,
                    "ratio": round(c, 4),
                    "score": round(c, 4),
                    "points": pts,
                })

        # 3) Boş park yerleri: dolu araç maskesiyle çakışmayan OBB boş kutuları + CNN doğrulaması
        cands = []
        for pts, sc in obb_empty:
            x1, y1 = int(pts[:, 0].min()), int(pts[:, 1].min())
            x2, y2 = int(pts[:, 0].max()) + 1, int(pts[:, 1].max()) + 1
            local_m = np.zeros((max(1, y2 - y1), max(1, x2 - x1)), dtype=np.uint8)
            cv2.fillPoly(local_m, [pts - [x1, y1]], 1)
            m_area = float(local_m.sum())
            if m_area <= 0:
                continue
            if float((local_m * occ_mask[y1:y2, x1:x2]).sum()) / m_area > 0.30:
                continue
            cands.append((pts, x1, y1, max(1, x2 - x1), max(1, y2 - y1), sc))

        empties = []
        if cands:
            if self.cnn_verifier is not None:
                self.cnn_verifier.rois = [
                    {"id": j, "x": c[1], "y": c[2], "width": c[3], "height": c[4], "points": c[0]}
                    for j, c in enumerate(cands)
                ]
                probs = self.cnn_verifier.score_frame(frame)
            else:
                probs = {j: 0.0 for j in range(len(cands))}
            for j, (pts, _x1, _y1, _w, _h, sc) in enumerate(cands):
                if probs[j] < 0.65 or sc >= 0.50:
                    score = round(sc, 4)
                    empties.append({
                        "id": len(cars) + len(empties),
                        "occupied": False,
                        "ratio": score,
                        "score": score,
                        "points": pts,
                    })

        return cars + empties

    def _ensure_obb(self):
        if self.obb_model is None:
            from ultralytics import YOLO
            self.obb_model = YOLO(self.obb_weights)

    def _run_aerial(self, frame: np.ndarray) -> list[dict]:
        self._ensure_obb()
        h_img, w_img = frame.shape[:2]
        res = self.obb_model.predict(
            frame,
            conf=max(0.10, min(0.90, float(self.esik))),
            iou=0.45,
            agnostic_nms=True,
            classes=sorted(OBB_ARAC_SINIFLARI),
            imgsz=max(self.imgsz, 1024),
            device=self.device,
            verbose=False,
        )[0]
        obb = res.obb
        if obb is None or len(obb) == 0:
            return []

        polys = obb.xyxyxyxy.cpu().numpy()
        confs = obb.conf.cpu().numpy()
        raw_cars = []
        areas = []
        for i in range(len(polys)):
            pts = np.round(polys[i]).astype(np.int32)
            pts[:, 0] = np.clip(pts[:, 0], 0, w_img - 1)
            pts[:, 1] = np.clip(pts[:, 1], 0, h_img - 1)
            area = float(cv2.contourArea(pts))
            if area < 120:
                continue
            raw_cars.append({"points": pts, "score": float(confs[i]), "area": area})
            areas.append(area)

        if not raw_cars:
            return []

        # Beton ada / aşırı büyük aykırı tespitleri filtrele (> 2.8 * medyan alan)
        med_area = float(np.median(areas))
        cars = [c for c in raw_cars if 0.25 * med_area <= c["area"] <= 2.8 * med_area]

        # Sıralardaki boşluk adaylarını geometriyle çıkar, sıra dışı yalnız yol araçlarını ele
        cars, gap_spots = _infer_aerial_empty_spots(cars, w_img, h_img)
        if gap_spots and VARSAYILAN_CNN_MODEL.exists():
            if self.cnn_verifier is None:
                self.cnn_verifier = CNNSpotDetector([], model_path=VARSAYILAN_CNN_MODEL, device=self.device)
            cand_rois = []
            for gi, g in enumerate(gap_spots):
                pts = g["points"]
                x1, y1 = int(pts[:, 0].min()), int(pts[:, 1].min())
                x2, y2 = int(pts[:, 0].max()), int(pts[:, 1].max())
                cand_rois.append({"id": gi, "x": x1, "y": y1, "width": max(1, x2 - x1), "height": max(1, y2 - y1), "points": pts})
            self.cnn_verifier.rois = cand_rois
            cnn_probs = self.cnn_verifier.score_frame(frame)
            for gi, g in enumerate(gap_spots):
                p_occ = cnn_probs[gi]
                if p_occ > 0.60:
                    g["occupied"] = True
                    g["score"] = p_occ
                else:
                    g["occupied"] = False
                    g["score"] = 1.0 - p_occ

        # Tüm "boş" adayları asfalt parlaklık/rengiyle doğrula (beyaz kamyonet/taralı yasak alan/beton ada elenir!)
        lab_img = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB).astype(np.float32)

        def patch_stats(pts):
            x1, y1 = max(0, int(pts[:, 0].min())), max(0, int(pts[:, 1].min()))
            x2, y2 = min(w_img, int(pts[:, 0].max())), min(h_img, int(pts[:, 1].max()))
            if x2 <= x1 or y2 <= y1:
                return None, 0.0
            roi_lab = lab_img[y1:y2, x1:x2]
            ml = roi_lab.reshape(-1, 3).mean(axis=0)
            l_std = float(roi_lab[:, :, 0].std())
            return ml, l_std

        empty_labs = [
            ml for g in gap_spots
            if not g["occupied"]
            for ml, _ in [patch_stats(g["points"])] if ml is not None
        ]
        if empty_labs:
            # En karanlık %65'in medyanı saf asfaltı verir (1-2 parlak kamyonet/beton medyanı bozamaz)
            empty_labs_sorted = sorted(empty_labs, key=lambda v: v[0])
            asphalt_pool = empty_labs_sorted[:max(1, int(len(empty_labs_sorted) * 0.65))]
            asphalt_lab = np.median(np.stack(asphalt_pool, axis=0), axis=0)
            filtered_gaps = []
            for g in gap_spots:
                if not g["occupied"]:
                    ml, l_std = patch_stats(g["points"])
                    if ml is not None:
                        dl = float(ml[0] - asphalt_lab[0])
                        dab = float(np.linalg.norm(ml[1:] - asphalt_lab[1:]))
                        # Kenar adayları (beton kaldırım/çim) için sıkı eşik;
                        # iç boşluklar (beyaz kamyonet/taralı yasak bölge) için parlaklık + yüksek kontrast eşiği
                        if g.get("is_edge") and (abs(dl) > 24.0 or dab > 18.0):
                            continue
                        if (not g.get("is_edge")) and (dl > 28.0 or dab > 18.0 or l_std > 42.0):
                            continue
                filtered_gaps.append(g)
            gap_spots = filtered_gaps

        sonuclar = []
        idx = 0
        for c in cars:
            sonuclar.append({
                "id": idx,
                "occupied": True,
                "ratio": round(c["score"], 4),
                "score": round(c["score"], 4),
                "points": c["points"],
            })
            idx += 1
        for g in gap_spots:
            sonuclar.append({
                "id": idx,
                "occupied": g["occupied"],
                "ratio": round(g["score"], 4),
                "score": round(g["score"], 4),
                "points": g["points"],
            })
            idx += 1
        return sonuclar

    def detect(self, frame: np.ndarray) -> list[dict]:
        if frame is None or frame.size == 0:
            raise ValueError("Boş kare alındı.")

        if self.active_perspective == "aerial":
            return self._run_aerial(frame)
        if self.active_perspective == "cctv":
            return self._run_cctv(frame)

        # İlk karede hem CCTV hem Kuşbakışı (OBB) dene -> en doğru açıya kilitlen
        # DOTA OBB (yolo11s-obb.pt) eğik CCTV'de en fazla 0-3 araç bulurken,
        # 90° kuşbakışı/drone görüntülerinde otoparktaki neredeyse tüm araçları yakalar.
        cctv_res = self._run_cctv(frame)
        aerial_res = self._run_aerial(frame)
        aerial_cars = sum(1 for r in aerial_res if r["occupied"])
        cctv_occ = sum(1 for r in cctv_res if r["occupied"])

        if aerial_cars >= 8 and aerial_cars >= cctv_occ * 0.60:
            self.active_perspective = "aerial"
            print(f"[Otomatik Tarama] Kuşbakışı/drone açısı algılandı "
                  f"({aerial_cars} dolu, {len(aerial_res) - aerial_cars} boş)")
            return aerial_res

        self.active_perspective = "cctv"
        return cctv_res


def learn_rois_from_video(
    video_source,
    detector: AutoSpotYOLODetector | None = None,
    n_samples: int = 16,
    min_presence: float = 0.45,
    iou_thresh: float = 0.45,
) -> list[dict]:
    """Bir videodan çoklu kare örnekleyerek kalıcı park alanlarını (ROI) otomatik öğrenir.

    Yoldan geçen hareketli araçlar sadece birkaç karede göründüğü için elenir;
    karelerin en az `min_presence` oranında aynı konumda görülen park yerleri
    (dolu veya boş) ortalama koordinatlarıyla kararlı ROI listesine dönüştürülür.
    """
    src = int(video_source) if str(video_source).isdigit() else str(video_source)
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise ValueError(f"Video açılamadı: {video_source}")

    try:
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        frames = []
        if total_frames > n_samples:
            indices = np.linspace(0, total_frames - 1, n_samples, dtype=int)
            for idx in indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
                ok, f = cap.read()
                if ok and f is not None:
                    frames.append(f)
        else:
            step = max(1, total_frames // max(1, n_samples)) if total_frames > 0 else 5
            i = 0
            while len(frames) < n_samples:
                ok, f = cap.read()
                if not ok or f is None:
                    break
                if i % step == 0:
                    frames.append(f)
                i += 1
    finally:
        cap.release()

    if not frames:
        raise ValueError("Videodan kare okunamadı.")

    if detector is None:
        detector = AutoSpotYOLODetector(esik=0.22)
    else:
        detector.active_perspective = None

    def box_iou(a, b):
        ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
        ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
        if ix2 <= ix1 or iy2 <= iy1:
            return 0.0
        inter = (ix2 - ix1) * (iy2 - iy1)
        ua = max(1, (a[2] - a[0]) * (a[3] - a[1])) + max(1, (b[2] - b[0]) * (b[3] - b[1])) - inter
        return inter / max(1, ua)

    # Kümeler: her küme {"boxes": [...], "polys": [...], "seen_frames": set()}
    clusters = []
    for fi, frame in enumerate(frames):
        dets = detector.detect(frame)
        for d in dets:
            pts = np.asarray(d["points"], dtype=np.float32)
            box = (float(pts[:, 0].min()), float(pts[:, 1].min()),
                   float(pts[:, 0].max()), float(pts[:, 1].max()))
            best_c = None
            best_iou = iou_thresh
            for cl in clusters:
                if fi in cl["seen_frames"]:
                    continue
                ov = box_iou(box, cl["mean_box"])
                if ov >= best_iou:
                    best_iou = ov
                    best_c = cl
            if best_c is None:
                clusters.append({
                    "boxes": [box],
                    "polys": [pts] if len(pts) == 4 else [],
                    "mean_box": box,
                    "seen_frames": {fi},
                })
            else:
                best_c["boxes"].append(box)
                if len(pts) == 4:
                    best_c["polys"].append(pts)
                best_c["seen_frames"].add(fi)
                arr = np.array(best_c["boxes"], dtype=np.float32)
                best_c["mean_box"] = tuple(arr.mean(axis=0).tolist())

    min_hits = max(2, int(round(len(frames) * min_presence)))
    stable = [cl for cl in clusters if len(cl["seen_frames"]) >= min_hits]
    stable.sort(key=lambda cl: (round(cl["mean_box"][1] / 40.0), cl["mean_box"][0]))

    rois = []
    for idx, cl in enumerate(stable):
        x1, y1, x2, y2 = [int(round(v)) for v in cl["mean_box"]]
        if x2 - x1 < 8 or y2 - y1 < 8:
            continue
        roi = {"id": idx, "x": x1, "y": y1, "width": x2 - x1, "height": y2 - y1, "visible": True}
        if cl["polys"]:
            # 4 köşeli poligonları ilk poligonun köşe sırasına göre hizalayıp ortala
            ref_p = cl["polys"][0]
            aligned = []
            for p in cl["polys"]:
                dists = np.linalg.norm(p[:, None, :] - ref_p[None, :, :], axis=-1)
                perm = dists.argmin(axis=0)
                if len(set(perm.tolist())) == 4:
                    aligned.append(p[perm])
            if aligned:
                avg_pts = np.round(np.mean(aligned, axis=0)).astype(np.int32)
                roi["points"] = avg_pts
                roi["x"] = int(avg_pts[:, 0].min())
                roi["y"] = int(avg_pts[:, 1].min())
                roi["width"] = max(1, int(avg_pts[:, 0].max()) - roi["x"])
                roi["height"] = max(1, int(avg_pts[:, 1].max()) - roi["y"])
        rois.append(roi)
    return rois



