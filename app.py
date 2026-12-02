"""Otopark Doluluk Analizi — Modern Masaüstü Arayüzü (GUI).

Özellikler:
  - Fotoğraf, Video (.mp4/.avi/.mov), Canlı Webcam (0/1) ve IP/RTSP kamera desteği
  - Sıfır-ROI Otomatik Tarama (ROI çizmeden BOŞ + DOLU tespiti)
  - Otomatik Açı Algılamalı Hibrit (CNN + YOLO seg/OBB), Hızlı CNN (~50 FPS), YOLO ve OpenCV modları
  - Doğrudan arayüz üzerinde Dikdörtgen ve 4-Köşe Poligon ROI çizimi, kaydetme/yükleme
  - "Otomatikten ROI Üret": Otomatik taranan park alanlarını tek tıkla düzenlenebilir ROI'ye çevirme
  - Canlı BOŞ / DOLU / DOLULUK % / FPS gösterge paneli ve anlık görüntü / video kaydı

Çalıştırma:
    .venv\\Scripts\\python.exe app.py
"""

import json
import sys
import threading
import time
import tkinter as tk
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, messagebox

import customtkinter as ctk
import cv2
import numpy as np
from PIL import Image, ImageTk

KOK = Path(__file__).resolve().parent
sys.path.insert(0, str(KOK / "detector"))

from parking_detector import (  # noqa: E402
    ParkingDetector,
    ROIHatasi,
    bos_sayisi,
    izlenen_sayisi,
    kose_noktalari,
    load_rois,
)
from universal_detector import (  # noqa: E402
    VARSAYILAN_AUTO_SPOT_MODEL,
    VARSAYILAN_CNN_MODEL,
    VARSAYILAN_YOLO_AGIRLIK,
    AutoSpotYOLODetector,
    CNNSpotDetector,
    HybridParkingDetector,
    YOLOParkingDetector,
    learn_rois_from_video,
)

GORUNTU_UZANTILARI = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SONUCLAR_DIR = KOK / "sonuclar"

MODLAR = [
    ("Akıllı AI (Önerilen)", "smart", False, 0.45),
    ("Hızlı AI (~50 FPS)", "fast", False, 0.50),
]
MOD_BY_LABEL = {m[0]: m for m in MODLAR}


def read_image_unicode(path: Path) -> np.ndarray | None:
    try:
        return cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    except OSError:
        return None


def draw_overlay(
    frame: np.ndarray,
    results: list[dict],
    auto_cars: bool = False,
    show_scores: bool = True,
    rois_draft: list[dict] | None = None,
    poly_draft: list[list[int]] | None = None,
    rect_draft: tuple | None = None,
) -> np.ndarray:
    out = frame.copy()

    # Tespit sonuçlarını çiz
    for s in results:
        pts = np.asarray(s["points"], dtype=np.int32)
        if auto_cars:
            color = (0, 175, 255)
            alpha_fill = 0.14
        elif s["occupied"] is None:
            color = (160, 160, 160)
            alpha_fill = 0.08
        elif s["occupied"]:
            color = (60, 60, 235)
            alpha_fill = 0.22
        else:
            color = (60, 210, 75)
            alpha_fill = 0.20

        overlay = out.copy()
        cv2.fillPoly(overlay, [pts], color)
        cv2.addWeighted(overlay, alpha_fill, out, 1.0 - alpha_fill, 0, out)
        cv2.polylines(out, [pts], True, color, 2, cv2.LINE_AA)

        if show_scores:
            x, y = int(pts[:, 0].min()), int(pts[:, 1].min())
            lbl = f"{s['score']:.2f}"
            cv2.putText(out, lbl, (x + 3, max(14, y + 14)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(out, lbl, (x + 3, max(14, y + 14)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1, cv2.LINE_AA)

    # ROI çizim modunda taslak/kayıtlı ROI'leri belirgin göster
    if rois_draft:
        for r in rois_draft:
            pts = np.asarray(kose_noktalari(r), dtype=np.int32)
            cv2.polylines(out, [pts], True, (255, 220, 40), 2, cv2.LINE_AA)
            x, y = int(pts[:, 0].min()), int(pts[:, 1].min())
            cv2.putText(out, f"#{r['id']}", (x + 3, max(14, y + 14)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 220, 40), 1, cv2.LINE_AA)

    if rect_draft is not None:
        (x1, y1), (x2, y2) = rect_draft
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 255), 2)

    if poly_draft:
        for p in poly_draft:
            cv2.circle(out, (p[0], p[1]), 5, (0, 255, 255), -1)
        if len(poly_draft) >= 2:
            cv2.polylines(out, [np.array(poly_draft, dtype=np.int32)], False, (0, 255, 255), 2)

    return out


class OtoparkApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")

        self.title("Otopark Doluluk Analiz Sistemi — Evrensel AI")
        self.geometry("1380x840")
        self.minsize(1100, 700)

        # Uygulama durumu
        self.source_path: str | None = None
        self.is_image: bool = True
        self.cap: cv2.VideoCapture | None = None
        self.writer: cv2.VideoWriter | None = None
        self.recording: bool = False
        self.playing: bool = False
        self.current_frame: np.ndarray | None = None
        self.last_rendered: np.ndarray | None = None
        self.last_results: list[dict] = []
        self.rois: list[dict] = []
        self.roi_path: Path | None = None

        # Dedektör önbelleği (ağır modelleri tekrar yüklememek için)
        self.detector = None
        self.detector_key = None
        self._loading_model = False
        self._load_token = 0
        self._fps_ema = 0.0

        # Canvas dönüşüm & ROI çizim durumu
        self._canvas_img_ref = None
        self._disp_scale = 1.0
        self._disp_offset = (0, 0)
        self.draw_mode: str = "none"  # "none" | "rect" | "poly"
        self._drag_start = None
        self._drag_end = None
        self._poly_pts: list[list[int]] = []

        self._gpu_label = self._detect_gpu_label()
        self._build_ui()
        self.protocol("WM_DELETE_WINDOW", self._on_close)

        # Başlangıçta örnek bir görüntü yükle (kullanıcı boş ekran görmesin)
        self.after(200, self._load_default_sample)

    @staticmethod
    def _detect_gpu_label() -> str:
        try:
            import torch
            if torch.cuda.is_available():
                return f"GPU: {torch.cuda.get_device_name(0)}"
        except Exception:
            pass
        return "Cihaz: CPU"

    # ------------------------------------------------------------------ UI
    def _build_ui(self):
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        # Sol kontrol paneli
        sidebar = ctk.CTkScrollableFrame(self, width=320, corner_radius=0)
        sidebar.grid(row=0, column=0, sticky="nsew")
        sidebar.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            sidebar,
            text="Otopark Doluluk AI",
            font=ctk.CTkFont(size=22, weight="bold"),
        ).grid(row=0, column=0, padx=16, pady=(16, 2), sticky="w")

        ctk.CTkLabel(
            sidebar,
            text=self._gpu_label,
            font=ctk.CTkFont(size=12),
            text_color="#4ADE80" if "GPU" in self._gpu_label else "#FBBF24",
        ).grid(row=1, column=0, padx=16, pady=(0, 12), sticky="w")

        # --- Bölüm 1: Kaynak Seçimi ---
        self._section_title(sidebar, "1. Görüntü / Video / Kamera", 2)
        src_row = ctk.CTkFrame(sidebar, fg_color="transparent")
        src_row.grid(row=3, column=0, padx=12, pady=4, sticky="ew")
        src_row.grid_columnconfigure((0, 1), weight=1)

        ctk.CTkButton(src_row, text="Fotoğraf Aç", command=self._open_image, height=34).grid(
            row=0, column=0, padx=(0, 4), sticky="ew"
        )
        ctk.CTkButton(src_row, text="Video Aç", command=self._open_video, height=34).grid(
            row=0, column=1, padx=(4, 0), sticky="ew"
        )

        cam_row = ctk.CTkFrame(sidebar, fg_color="transparent")
        cam_row.grid(row=4, column=0, padx=12, pady=4, sticky="ew")
        cam_row.grid_columnconfigure(0, weight=1)
        self.cam_entry = ctk.CTkEntry(cam_row, placeholder_text="0 (Webcam) veya rtsp://...")
        self.cam_entry.insert(0, "0")
        self.cam_entry.grid(row=0, column=0, padx=(0, 6), sticky="ew")
        ctk.CTkButton(cam_row, text="Bağlan", width=78, command=self._open_camera, height=32).grid(
            row=0, column=1
        )

        sample_row = ctk.CTkFrame(sidebar, fg_color="transparent")
        sample_row.grid(row=5, column=0, padx=12, pady=(4, 8), sticky="ew")
        sample_row.grid_columnconfigure((0, 1), weight=1)
        ctk.CTkButton(
            sample_row, text="Örnek Video", fg_color="#334155", hover_color="#475569",
            command=self._load_sample_video, height=30,
        ).grid(row=0, column=0, padx=(0, 4), sticky="ew")
        ctk.CTkButton(
            sample_row, text="Örnek Foto", fg_color="#334155", hover_color="#475569",
            command=self._load_default_sample, height=30,
        ).grid(row=0, column=1, padx=(4, 0), sticky="ew")

        # --- Bölüm 2: Tespit Modu ---
        self._section_title(sidebar, "2. Tespit Modu", 6)
        self.mode_var = ctk.StringVar(value=MODLAR[0][0])
        self.mode_menu = ctk.CTkOptionMenu(
            sidebar,
            values=[m[0] for m in MODLAR],
            variable=self.mode_var,
            command=self._on_mode_change,
            height=34,
        )
        self.mode_menu.grid(row=7, column=0, padx=12, pady=4, sticky="ew")

        self.mode_hint = ctk.CTkLabel(
            sidebar,
            text="ROI yoksa otomatik tarar; ROI çizer/yüklersen senin alanlarını kullanır.",
            font=ctk.CTkFont(size=11),
            text_color="#94A3B8",
            wraplength=280,
            justify="left",
        )
        self.mode_hint.grid(row=8, column=0, padx=14, pady=(2, 8), sticky="w")

        # --- Bölüm 3: Eşik & Görünüm ---
        self._section_title(sidebar, "3. Hassasiyet & Ayarlar", 9)
        thresh_hdr = ctk.CTkFrame(sidebar, fg_color="transparent")
        thresh_hdr.grid(row=10, column=0, padx=14, pady=(2, 0), sticky="ew")
        ctk.CTkLabel(thresh_hdr, text="Eşik / Güven:", font=ctk.CTkFont(size=12)).pack(side="left")
        self.thresh_lbl = ctk.CTkLabel(thresh_hdr, text="0.45", font=ctk.CTkFont(size=12, weight="bold"))
        self.thresh_lbl.pack(side="right")

        self.thresh_slider = ctk.CTkSlider(
            sidebar, from_=0.05, to=0.90, number_of_steps=85, command=self._on_thresh_change
        )
        self.thresh_slider.set(0.45)
        self.thresh_slider.grid(row=11, column=0, padx=14, pady=(2, 8), sticky="ew")

        sw_row = ctk.CTkFrame(sidebar, fg_color="transparent")
        sw_row.grid(row=12, column=0, padx=14, pady=2, sticky="ew")
        self.loop_var = ctk.BooleanVar(value=True)
        ctk.CTkSwitch(sw_row, text="Video Döngü", variable=self.loop_var).pack(side="left")
        self.scores_var = ctk.BooleanVar(value=True)
        ctk.CTkSwitch(sw_row, text="Puanlar", variable=self.scores_var, command=self._refresh_static).pack(side="right")

        # --- Bölüm 4: Park Alanı (ROI) Editörü ---
        self._section_title(sidebar, "4. Park Alanı (ROI) Editörü", 13)
        roi_draw_row = ctk.CTkFrame(sidebar, fg_color="transparent")
        roi_draw_row.grid(row=14, column=0, padx=12, pady=4, sticky="ew")
        roi_draw_row.grid_columnconfigure((0, 1), weight=1)

        self.btn_rect = ctk.CTkButton(
            roi_draw_row, text="Dikdörtgen Çiz", fg_color="#1E293B", hover_color="#334155",
            command=lambda: self._toggle_draw_mode("rect"), height=32,
        )
        self.btn_rect.grid(row=0, column=0, padx=(0, 4), sticky="ew")
        self.btn_poly = ctk.CTkButton(
            roi_draw_row, text="4-Köşe Poligon", fg_color="#1E293B", hover_color="#334155",
            command=lambda: self._toggle_draw_mode("poly"), height=32,
        )
        self.btn_poly.grid(row=0, column=1, padx=(4, 0), sticky="ew")

        ctk.CTkButton(
            sidebar,
            text="Otomatikten ROI Üret (Tek Kare)",
            fg_color="#0F766E",
            hover_color="#115E59",
            command=self._convert_auto_to_rois,
            height=30,
        ).grid(row=15, column=0, padx=12, pady=(4, 2), sticky="ew")

        ctk.CTkButton(
            sidebar,
            text="Videodan Otomatik ROI Öğren",
            fg_color="#0369A1",
            hover_color="#075985",
            command=self._learn_video_rois,
            height=30,
        ).grid(row=16, column=0, padx=12, pady=(2, 4), sticky="ew")

        roi_io_row = ctk.CTkFrame(sidebar, fg_color="transparent")
        roi_io_row.grid(row=17, column=0, padx=12, pady=4, sticky="ew")
        roi_io_row.grid_columnconfigure((0, 1, 2), weight=1)
        ctk.CTkButton(roi_io_row, text="Yükle", fg_color="#334155", hover_color="#475569",
                      command=self._load_roi_dialog, height=30).grid(row=0, column=0, padx=(0, 3), sticky="ew")
        ctk.CTkButton(roi_io_row, text="Kaydet", fg_color="#334155", hover_color="#475569",
                      command=self._save_roi_dialog, height=30).grid(row=0, column=1, padx=3, sticky="ew")
        ctk.CTkButton(roi_io_row, text="Temizle", fg_color="#7F1D1D", hover_color="#991B1B",
                      command=self._clear_rois, height=30).grid(row=0, column=2, padx=(3, 0), sticky="ew")

        self.roi_count_lbl = ctk.CTkLabel(
            sidebar, text="Tanımlı ROI: 0 alan (sağ tık: sil)",
            font=ctk.CTkFont(size=11), text_color="#94A3B8",
        )
        self.roi_count_lbl.grid(row=18, column=0, padx=14, pady=(0, 8), sticky="w")

        # --- Bölüm 5: Oynatma & Kayıt ---
        self._section_title(sidebar, "5. Oynatma & Çıktı", 19)
        ctrl_row = ctk.CTkFrame(sidebar, fg_color="transparent")
        ctrl_row.grid(row=20, column=0, padx=12, pady=4, sticky="ew")
        ctrl_row.grid_columnconfigure((0, 1), weight=1)

        self.btn_play = ctk.CTkButton(
            ctrl_row, text="▶ Başlat", fg_color="#16A34A", hover_color="#15803D",
            command=self._toggle_play, height=36,
        )
        self.btn_play.grid(row=0, column=0, padx=(0, 4), sticky="ew")
        ctk.CTkButton(
            ctrl_row, text="⏹ Durdur", fg_color="#475569", hover_color="#64748B",
            command=self._stop_stream, height=36,
        ).grid(row=0, column=1, padx=(4, 0), sticky="ew")

        save_row = ctk.CTkFrame(sidebar, fg_color="transparent")
        save_row.grid(row=21, column=0, padx=12, pady=(4, 16), sticky="ew")
        save_row.grid_columnconfigure((0, 1), weight=1)
        ctk.CTkButton(
            save_row, text="Fotoğraf Kaydet", fg_color="#1D4ED8", hover_color="#1E40AF",
            command=self._save_snapshot, height=32,
        ).grid(row=0, column=0, padx=(0, 4), sticky="ew")
        self.btn_rec = ctk.CTkButton(
            save_row, text="● Video Kaydet", fg_color="#991B1B", hover_color="#B91C1C",
            command=self._toggle_recording, height=32,
        )
        self.btn_rec.grid(row=0, column=1, padx=(4, 0), sticky="ew")

        # ==================== SAĞ ANA ALAN ====================
        main = ctk.CTkFrame(self, fg_color="transparent")
        main.grid(row=0, column=1, sticky="nsew", padx=12, pady=12)
        main.grid_columnconfigure(0, weight=1)
        main.grid_rowconfigure(1, weight=1)

        # Üst KPI kartları
        kpi = ctk.CTkFrame(main, fg_color="transparent")
        kpi.grid(row=0, column=0, sticky="ew", pady=(0, 10))
        kpi.grid_columnconfigure((0, 1, 2, 3), weight=1)

        self.kpi_empty = self._kpi_card(kpi, 0, "BOŞ PARK YERİ", "—", "#22C55E")
        self.kpi_occ = self._kpi_card(kpi, 1, "DOLU PARK YERİ", "—", "#EF4444")

        occ_card = ctk.CTkFrame(kpi, corner_radius=12)
        occ_card.grid(row=0, column=2, padx=6, sticky="nsew")
        ctk.CTkLabel(occ_card, text="DOLULUK ORANI", font=ctk.CTkFont(size=11, weight="bold"),
                     text_color="#94A3B8").pack(pady=(10, 0))
        self.kpi_rate = ctk.CTkLabel(occ_card, text="—", font=ctk.CTkFont(size=26, weight="bold"))
        self.kpi_rate.pack()
        self.occ_progress = ctk.CTkProgressBar(occ_card, height=8)
        self.occ_progress.set(0)
        self.occ_progress.pack(fill="x", padx=16, pady=(4, 10))

        self.kpi_perf = self._kpi_card(kpi, 3, "HIZ / PERFORMANS", "—", "#38BDF8")

        # Görüntü / Video Canvas
        canvas_frame = ctk.CTkFrame(main, corner_radius=12)
        canvas_frame.grid(row=1, column=0, sticky="nsew")
        canvas_frame.grid_rowconfigure(0, weight=1)
        canvas_frame.grid_columnconfigure(0, weight=1)

        self.canvas = tk.Canvas(canvas_frame, bg="#0F172A", highlightthickness=0, cursor="crosshair")
        self.canvas.grid(row=0, column=0, sticky="nsew", padx=6, pady=6)
        self.canvas.bind("<Configure>", lambda _e: self._redraw_canvas())
        self.canvas.bind("<ButtonPress-1>", self._on_canvas_down)
        self.canvas.bind("<B1-Motion>", self._on_canvas_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_canvas_up)
        self.canvas.bind("<ButtonPress-3>", self._on_canvas_right_click)

        # Alt durum çubuğu
        self.status_lbl = ctk.CTkLabel(
            main,
            text="Hazır. Fotoğraf, video veya canlı kamera seçerek analize başlayabilirsin.",
            font=ctk.CTkFont(size=12),
            text_color="#CBD5E1",
            anchor="w",
        )
        self.status_lbl.grid(row=2, column=0, sticky="ew", pady=(8, 0), padx=4)

    @staticmethod
    def _section_title(parent, text: str, row: int):
        ctk.CTkLabel(
            parent, text=text, font=ctk.CTkFont(size=13, weight="bold"), text_color="#E2E8F0"
        ).grid(row=row, column=0, padx=14, pady=(10, 2), sticky="w")

    @staticmethod
    def _kpi_card(parent, col: int, title: str, initial: str, color: str):
        card = ctk.CTkFrame(parent, corner_radius=12)
        card.grid(row=0, column=col, padx=6, sticky="nsew")
        ctk.CTkLabel(card, text=title, font=ctk.CTkFont(size=11, weight="bold"),
                     text_color="#94A3B8").pack(pady=(10, 0))
        val = ctk.CTkLabel(card, text=initial, font=ctk.CTkFont(size=28, weight="bold"), text_color=color)
        val.pack(pady=(2, 12))
        return val

    def _set_status(self, msg: str):
        self.status_lbl.configure(text=msg)

    # ------------------------------------------------------------------ KAYNAK
    def _try_autoload_sidecar_roi(self, media_path: Path) -> bool:
        """Görüntü/videonun yanında kaydedilmiş <dosya>_rois.json varsa otomatik yükler."""
        sidecar = media_path.with_name(media_path.stem + "_rois.json")
        if sidecar.exists():
            self._load_rois_from_path(sidecar)
            return True
        self.rois = []
        self.roi_path = None
        self.roi_count_lbl.configure(text="Tanımlı ROI: 0 alan (otomatik tarama aktif)")
        return False

    def _load_default_sample(self):
        img = KOK / "dataset" / "images" / "2012-12-11_17_06_09.jpg"
        roi = KOK / "dataset" / "rois_poligon.json"
        if img.exists():
            self._stop_stream()
            if roi.exists():
                self._load_rois_from_path(roi)
            self.mode_var.set(MODLAR[1][0] if self.rois else MODLAR[0][0])
            self._on_mode_change(self.mode_var.get(), run_now=False)
            self._load_image_file(img)

    def _load_sample_video(self):
        vid = KOK / "dataset" / "videos" / "carPark.mp4"
        roi = KOK / "dataset" / "videos" / "carPark_rois.json"
        if not vid.exists():
            messagebox.showinfo("Bilgi", "Örnek video yok. Önce 'python dataset/prepare_multicamera.py' çalıştırın.")
            return
        self._stop_stream()
        if roi.exists():
            self._load_rois_from_path(roi)
        self.mode_var.set(MODLAR[0][0])  # Akıllı AI -> ROI yüklü olduğu için Hibrit çalışır
        self._on_mode_change(self.mode_var.get(), run_now=False)
        self._open_video_source(str(vid), auto_play=True)

    def _open_image(self):
        path = filedialog.askopenfilename(
            title="Otopark Fotoğrafı Seç",
            filetypes=[("Görüntü Dosyaları", "*.jpg *.jpeg *.png *.bmp *.webp"), ("Tüm Dosyalar", "*.*")],
        )
        if path:
            self._stop_stream()
            p = Path(path)
            loaded = self._try_autoload_sidecar_roi(p)
            self.mode_var.set(MODLAR[0][0])
            self._on_mode_change(MODLAR[0][0], run_now=False)
            self._load_image_file(p)
            if loaded:
                self._set_status(f"Kayıtlı ROI otomatik yüklendi ({len(self.rois)} alan): {p.stem}_rois.json")

    def _reset_detector_perspective(self):
        if self.detector is None:
            return
        if hasattr(self.detector, "active_perspective"):
            self.detector.active_perspective = None
        if hasattr(self.detector, "_perspective_checked"):
            self.detector._perspective_checked = False
        if hasattr(self.detector, "yolo") and hasattr(self.detector.yolo, "_perspective_checked"):
            self.detector.yolo._perspective_checked = False

    def _load_image_file(self, path: Path):
        frame = read_image_unicode(path)
        if frame is None:
            messagebox.showerror("Hata", f"Fotoğraf okunamadı:\n{path}")
            return
        self.source_path = str(path)
        self.is_image = True
        self.current_frame = frame
        self.last_results = []
        self._reset_detector_perspective()
        h, w = frame.shape[:2]
        self._set_status(f"Fotoğraf yüklendi: {path.name} ({w}x{h})")
        self._run_single_frame()

    def _open_video(self):
        path = filedialog.askopenfilename(
            title="Otopark Videosu Seç",
            filetypes=[("Video Dosyaları", "*.mp4 *.avi *.mov *.mkv *.wmv"), ("Tüm Dosyalar", "*.*")],
        )
        if path:
            self._stop_stream()
            p = Path(path)
            loaded = self._try_autoload_sidecar_roi(p)
            self.mode_var.set(MODLAR[0][0])
            self._on_mode_change(MODLAR[0][0], run_now=False)
            self._open_video_source(path, auto_play=True)
            if loaded:
                self._set_status(f"Kayıtlı ROI otomatik yüklendi ({len(self.rois)} alan): {p.stem}_rois.json")

    def _open_camera(self):
        raw = self.cam_entry.get().strip()
        if not raw:
            messagebox.showwarning("Uyarı", "Kamera numarası (0) veya RTSP adresi girin.")
            return
        self._stop_stream()
        self.rois = []
        self.roi_path = None
        self.roi_count_lbl.configure(text="Tanımlı ROI: 0 alan (otomatik tarama aktif)")
        self.mode_var.set(MODLAR[0][0])
        self._on_mode_change(MODLAR[0][0], run_now=False)
        self._open_video_source(raw, auto_play=True)

    def _open_video_source(self, src_str: str, auto_play: bool = True):
        src = int(src_str) if src_str.isdigit() else src_str
        cap = cv2.VideoCapture(src)
        if not cap.isOpened():
            messagebox.showerror("Hata", f"Kaynak açılamadı:\n{src_str}")
            return
        ok, frame = cap.read()
        if not ok or frame is None:
            cap.release()
            messagebox.showerror("Hata", f"Kaynaktan ilk kare okunamadı:\n{src_str}")
            return
        self.cap = cap
        self.source_path = src_str
        self.is_image = False
        self.current_frame = frame
        self.last_results = []
        self._reset_detector_perspective()
        self._fps_ema = 0.0
        h, w = frame.shape[:2]
        self._set_status(f"Video/Kamera açıldı: {Path(src_str).name if not str(src_str).isdigit() else 'Kamera ' + src_str} ({w}x{h})")
        self._redraw_canvas()
        if auto_play:
            self.playing = True
            self.btn_play.configure(text="⏸ Duraklat", fg_color="#D97706", hover_color="#B45309")
            self._ensure_detector_async(then=self._video_tick)

    # ------------------------------------------------------------------ DEDEKTÖR
    def _current_mode_spec(self):
        return MOD_BY_LABEL[self.mode_var.get()]

    def _effective_code(self) -> tuple[str, float]:
        """Seçili moda ve ROI varlığına göre gerçek motoru belirler.

        - ROI yoksa: her iki modda da Otomatik Tarama (OBB / Kuşbakışı) çalışır.
        - ROI varsa: Akıllı AI -> Hibrit (CNN+YOLO), Hızlı AI -> CNN (~50 FPS).
        """
        _, code, _, _ = self._current_mode_spec()
        if not self.rois:
            return "auto_spots", 0.24
        if code == "fast":
            return "cnn", 0.50
        return "hybrid", 0.45

    def _on_mode_change(self, label: str, run_now: bool = True):
        eff_code, default_t = self._effective_code()
        self.thresh_slider.set(default_t)
        self.thresh_lbl.configure(text=f"{default_t:.2f}")

        if not self.rois:
            hint = "ROI tanımlı değil -> Otomatik Tarama aktif. Düzenlersen senin ROI'lerin kullanılır."
        elif eff_code == "cnn":
            hint = f"Hızlı AI (~50 FPS): Tanımlı {len(self.rois)} ROI alanı MobileNetV3 ile taranıyor."
        else:
            hint = f"Akıllı AI (En Doğru): Tanımlı {len(self.rois)} ROI alanı Hibrit (CNN+YOLO) ile taranıyor."
        self.mode_hint.configure(text=hint)
        self.detector = None
        self.detector_key = None

        if run_now and self.current_frame is not None:
            if self.is_image or not self.playing:
                self._run_single_frame()
            else:
                self._ensure_detector_async(then=self._video_tick)

    def _on_thresh_change(self, val: float):
        v = round(float(val), 2)
        self.thresh_lbl.configure(text=f"{v:.2f}")
        if self.detector is not None:
            self.detector.esik = v
        if self.is_image and self.current_frame is not None and not self._loading_model:
            self._run_single_frame()

    def _build_detector(self, code: str, esik: float, gecmis: int):
        if code == "auto_spots":
            return AutoSpotYOLODetector(esik=esik)
        if code == "hybrid":
            return HybridParkingDetector(self.rois, cnn_path=VARSAYILAN_CNN_MODEL,
                                         yolo_weights=VARSAYILAN_YOLO_AGIRLIK, esik=esik, gecmis=gecmis)
        if code == "cnn":
            return CNNSpotDetector(self.rois, model_path=VARSAYILAN_CNN_MODEL, esik=esik, gecmis=gecmis)
        return ParkingDetector(self.rois, esik=esik, gecmis=gecmis, referans=None)

    def _ensure_detector_async(self, then=None):
        code, _ = self._effective_code()
        gecmis = 1 if self.is_image else 4
        key = (code, len(self.rois), id(self.rois), gecmis)
        if self.detector is not None and self.detector_key == key:
            self.detector.esik = round(float(self.thresh_slider.get()), 2)
            if then:
                then()
            return

        self._load_token += 1
        my_token = self._load_token
        self._loading_model = True
        esik = round(float(self.thresh_slider.get()), 2)
        self._set_status(f"Model yükleniyor ({code})...")

        def worker():
            try:
                det = self._build_detector(code, esik, gecmis)
                err = None
            except Exception as exc:
                det = None
                err = str(exc)

            def done():
                if my_token != self._load_token:
                    return  # Kullanıcı bu arada başka moda geçti, eski yüklemeyi at
                self._loading_model = False
                if err:
                    self._set_status(f"Model hatası: {err}")
                    messagebox.showerror("Model Hatası", err)
                    self.playing = False
                    self.btn_play.configure(text="▶ Başlat", fg_color="#16A34A", hover_color="#15803D")
                    return
                self.detector = det
                self.detector_key = key
                self._set_status(f"Model hazır: {self.mode_var.get()}")
                if then:
                    then()

            self.after(0, done)

        threading.Thread(target=worker, daemon=True).start()

    def _run_single_frame(self):
        if self.current_frame is None:
            return

        def infer():
            if self.detector is None or self.current_frame is None:
                return
            t0 = time.perf_counter()
            res = self.detector.detect(self.current_frame)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            self.last_results = res
            auto_cars = getattr(self.detector, "auto_mode", False)
            self._update_kpis(res, dt_ms, auto_cars=auto_cars)
            self._redraw_canvas()

        self._ensure_detector_async(then=infer)

    def _video_tick(self):
        if not self.playing or self.cap is None:
            return
        if self._loading_model or self.detector is None:
            self.after(50, self._video_tick)
            return

        ok, frame = self.cap.read()
        if not ok or frame is None:
            if self.loop_var.get() and self.source_path and not str(self.source_path).isdigit():
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                self.after(10, self._video_tick)
                return
            self._toggle_play()
            self._set_status("Video tamamlandı.")
            return

        self.current_frame = frame
        t0 = time.perf_counter()
        res = self.detector.detect(frame)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        inst_fps = 1000.0 / max(dt_ms, 0.1)
        self._fps_ema = 0.85 * self._fps_ema + 0.15 * inst_fps if self._fps_ema else inst_fps
        self.last_results = res

        auto_cars = getattr(self.detector, "auto_mode", False)
        self._update_kpis(res, dt_ms, auto_cars=auto_cars, fps_override=self._fps_ema)
        rendered = self._redraw_canvas()

        if self.recording and rendered is not None:
            if self.writer is None:
                SONUCLAR_DIR.mkdir(parents=True, exist_ok=True)
                ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                out_path = SONUCLAR_DIR / f"gui_kayit_{ts}.mp4"
                h, w = rendered.shape[:2]
                fps = self.cap.get(cv2.CAP_PROP_FPS) or 25.0
                self.writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
                self._rec_path = out_path
            self.writer.write(rendered)

        self.after(1, self._video_tick)

    def _toggle_play(self):
        if self.is_image:
            self._run_single_frame()
            return
        if self.cap is None:
            self._set_status("Önce bir video veya kamera açın.")
            return
        self.playing = not self.playing
        if self.playing:
            self.btn_play.configure(text="⏸ Duraklat", fg_color="#D97706", hover_color="#B45309")
            self._ensure_detector_async(then=self._video_tick)
        else:
            self.btn_play.configure(text="▶ Devam Et", fg_color="#16A34A", hover_color="#15803D")

    def _stop_stream(self):
        self.playing = False
        self.btn_play.configure(text="▶ Başlat", fg_color="#16A34A", hover_color="#15803D")
        if self.recording:
            self._toggle_recording()
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    def _update_kpis(self, results: list[dict], dt_ms: float, auto_cars: bool = False, fps_override=None):
        fps = fps_override if fps_override else (1000.0 / max(dt_ms, 0.1) if dt_ms > 0 else 0.0)
        if auto_cars:
            self.kpi_empty.configure(text="—")
            self.kpi_occ.configure(text=str(len(results)))
            self.kpi_rate.configure(text="Araç Sayımı")
            self.occ_progress.set(0)
        else:
            bos = bos_sayisi(results)
            toplam = izlenen_sayisi(results)
            dolu = toplam - bos
            self.kpi_empty.configure(text=str(bos) if toplam else "0")
            self.kpi_occ.configure(text=str(dolu) if toplam else "0")
            oran = (dolu / toplam) if toplam else 0.0
            self.kpi_rate.configure(text=f"%{oran * 100:.0f}" if toplam else "—")
            self.occ_progress.set(oran)
        self.kpi_perf.configure(text=f"{fps:.0f} FPS ({dt_ms:.0f} ms)" if dt_ms > 0 else "—")

    # ------------------------------------------------------------------ CANVAS & ROI ÇİZİMİ
    def _refresh_static(self):
        self._redraw_canvas()

    def _redraw_canvas(self) -> np.ndarray | None:
        if self.current_frame is None:
            return None
        auto_cars = getattr(self.detector, "auto_mode", False) if self.detector else False
        rect_draft = (self._drag_start, self._drag_end) if (self._drag_start and self._drag_end) else None
        show_draft = self.rois if self.draw_mode != "none" else None

        rendered = draw_overlay(
            self.current_frame,
            self.last_results,
            auto_cars=auto_cars,
            show_scores=self.scores_var.get(),
            rois_draft=show_draft,
            poly_draft=self._poly_pts if self.draw_mode == "poly" else None,
            rect_draft=rect_draft,
        )
        self.last_rendered = rendered

        cw = max(100, self.canvas.winfo_width())
        ch = max(100, self.canvas.winfo_height())
        ih, iw = rendered.shape[:2]
        scale = min(cw / iw, ch / ih)
        nw, nh = max(1, int(iw * scale)), max(1, int(ih * scale))
        ox, oy = (cw - nw) // 2, (ch - nh) // 2
        self._disp_scale = scale
        self._disp_offset = (ox, oy)

        rgb = cv2.cvtColor(rendered, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb).resize((nw, nh), Image.Resampling.BILINEAR)
        tk_img = ImageTk.PhotoImage(pil_img)
        self._canvas_img_ref = tk_img
        self.canvas.delete("all")
        self.canvas.create_image(ox, oy, anchor="nw", image=tk_img)
        return rendered

    def _canvas_to_img(self, cx: int, cy: int) -> tuple[int, int] | None:
        if self.current_frame is None:
            return None
        ox, oy = self._disp_offset
        ih, iw = self.current_frame.shape[:2]
        ix = int(round((cx - ox) / max(self._disp_scale, 1e-6)))
        iy = int(round((cy - oy) / max(self._disp_scale, 1e-6)))
        return max(0, min(iw - 1, ix)), max(0, min(ih - 1, iy))

    def _toggle_draw_mode(self, mode: str):
        self.draw_mode = "none" if self.draw_mode == mode else mode
        self._drag_start = self._drag_end = None
        self._poly_pts = []
        self.btn_rect.configure(fg_color="#2563EB" if self.draw_mode == "rect" else "#1E293B")
        self.btn_poly.configure(fg_color="#2563EB" if self.draw_mode == "poly" else "#1E293B")
        if self.draw_mode == "rect":
            self._set_status("Dikdörtgen çizim modu: sol tuşla sürükle-bırak, sağ tıkla sil.")
        elif self.draw_mode == "poly":
            self._set_status("4-Köşe Poligon modu: her park yeri için 4 köşeye tıkla, sağ tık geri alır/siler.")
        else:
            self._set_status("Çizim modu kapatıldı.")
        self._redraw_canvas()

    def _ensure_roi_edit_mode(self):
        """ROI yokken kullanıcı kutu ekler/silerse mevcut otomatik kutuları ROI listesine aktarır."""
        if not self.rois and self.last_results:
            self.rois = self._results_to_rois(self.last_results)

    @staticmethod
    def _results_to_rois(results: list[dict]) -> list[dict]:
        new_rois = []
        for idx, s in enumerate(results):
            pts = np.asarray(s["points"], dtype=np.int32)
            x1, y1 = int(pts[:, 0].min()), int(pts[:, 1].min())
            x2, y2 = int(pts[:, 0].max()), int(pts[:, 1].max())
            if x2 - x1 < 6 or y2 - y1 < 6:
                continue
            new_rois.append({
                "id": idx, "x": x1, "y": y1, "width": x2 - x1, "height": y2 - y1,
                "points": pts, "visible": True,
            })
        return new_rois

    def _on_canvas_down(self, event):
        if self.draw_mode == "none" or self.current_frame is None:
            return
        pt = self._canvas_to_img(event.x, event.y)
        if pt is None:
            return
        if self.draw_mode == "rect":
            self._drag_start = self._drag_end = pt
        elif self.draw_mode == "poly":
            self._poly_pts.append([pt[0], pt[1]])
            if len(self._poly_pts) == 4:
                xs = [p[0] for p in self._poly_pts]
                ys = [p[1] for p in self._poly_pts]
                x1, x2, y1, y2 = min(xs), max(xs), min(ys), max(ys)
                if x2 - x1 >= 6 and y2 - y1 >= 6:
                    self._ensure_roi_edit_mode()
                    nid = max((r["id"] for r in self.rois), default=-1) + 1
                    self.rois.append({
                        "id": nid, "x": x1, "y": y1, "width": x2 - x1, "height": y2 - y1,
                        "points": np.array(self._poly_pts, dtype=np.int32), "visible": True,
                    })
                    self._on_rois_updated()
                self._poly_pts = []
            self._redraw_canvas()

    def _on_canvas_drag(self, event):
        if self.draw_mode == "rect" and self._drag_start is not None:
            self._drag_end = self._canvas_to_img(event.x, event.y)
            self._redraw_canvas()

    def _on_canvas_up(self, event):
        if self.draw_mode == "rect" and self._drag_start is not None:
            end = self._canvas_to_img(event.x, event.y)
            if end is not None:
                x1, x2 = sorted((self._drag_start[0], end[0]))
                y1, y2 = sorted((self._drag_start[1], end[1]))
                if x2 - x1 >= 6 and y2 - y1 >= 6:
                    self._ensure_roi_edit_mode()
                    nid = max((r["id"] for r in self.rois), default=-1) + 1
                    self.rois.append({
                        "id": nid, "x": x1, "y": y1, "width": x2 - x1, "height": y2 - y1,
                        "visible": True,
                    })
                    self._on_rois_updated()
            self._drag_start = self._drag_end = None
            self._redraw_canvas()

    def _on_canvas_right_click(self, event):
        if self.current_frame is None:
            return
        if self.draw_mode == "poly" and self._poly_pts:
            self._poly_pts.pop()
            self._redraw_canvas()
            return
        pt = self._canvas_to_img(event.x, event.y)
        if pt is None:
            return
        # Otomatik taramadaki kutuya sağ tıklandıysa önce kutuları ROI listesine aktar
        if not self.rois and self.last_results:
            self._ensure_roi_edit_mode()
        for r in reversed(self.rois):
            pts = np.asarray(kose_noktalari(r), dtype=np.int32)
            if cv2.pointPolygonTest(pts, (float(pt[0]), float(pt[1])), False) >= 0:
                self.rois.remove(r)
                self._on_rois_updated()
                self._set_status(f"Park alanı silindi (kalan: {len(self.rois)} alan).")
                break

    def _on_rois_updated(self):
        self.rois = list(self.rois)  # id(self.rois) yenilensin
        self.detector = None
        self.detector_key = None
        if self.rois:
            self.roi_count_lbl.configure(text=f"Tanımlı ROI: {len(self.rois)} alan (sağ tık: sil)")
        else:
            self.roi_count_lbl.configure(text="Tanımlı ROI: 0 alan (otomatik tarama aktif)")
        # Eşik ve açıklama metnini ROI varlığına göre güncelle
        _, default_t = self._effective_code()
        self.thresh_slider.set(default_t)
        self.thresh_lbl.configure(text=f"{default_t:.2f}")
        self._on_mode_change(self.mode_var.get(), run_now=True)

    def _convert_auto_to_rois(self):
        """Mevcut karedeki otomatik tespitleri tek tıkla düzenlenebilir ROI listesine dönüştürür."""
        if self.current_frame is None:
            return
        if not self.last_results:
            self.rois = []
            self._on_rois_updated()
            self._set_status("Otomatik tarama çalıştırıldı — sonuç gelince tekrar tıklayın.")
            return
        self.rois = self._results_to_rois(self.last_results)
        self._on_rois_updated()
        self._set_status(f"{len(self.rois)} park alanı ROI'ye aktarıldı — artık sağ tıkla silebilir, sol sürükleyip ekleyebilirsin.")

    def _learn_video_rois(self):
        """Açık videodan çoklu kare örnekleyip sabit park yerlerini otomatik öğrenir."""
        if self.is_image or not self.source_path:
            messagebox.showinfo("Bilgi", "Bu özellik video veya canlı kamera açıkken çalışır. Önce bir video açın.")
            return
        was_playing = self.playing
        self.playing = False
        self.btn_play.configure(text="▶ Devam Et", fg_color="#16A34A", hover_color="#15803D")
        src = self.source_path
        self._set_status("Videodan kalıcı park alanları öğreniliyor (hareketli araçlar eleniyor)...")

        def worker():
            try:
                learned = learn_rois_from_video(src, n_samples=16, min_presence=0.45)
                err = None
            except Exception as exc:
                learned = []
                err = str(exc)

            def done():
                if err:
                    self._set_status(f"ROI öğrenme hatası: {err}")
                    messagebox.showerror("Hata", err)
                    return
                if not learned:
                    self._set_status("Videoda kalıcı park alanı bulunamadı.")
                    return
                self.rois = learned
                self.mode_var.set(MODLAR[0][0])  # Akıllı AI -> ROI yüklü olduğu için Hibrit çalışır
                self._on_rois_updated()
                self._set_status(f"Videodan {len(learned)} kalıcı park alanı öğrenildi ve Akıllı AI (ROI) aktif edildi!")
                if was_playing:
                    self._toggle_play()

            self.after(0, done)

        threading.Thread(target=worker, daemon=True).start()

    def _load_rois_from_path(self, path: Path):
        try:
            self.rois = load_rois(path)
            self.roi_path = path
            self.roi_count_lbl.configure(text=f"Tanımlı ROI: {len(self.rois)} alan ({path.name})")
            self.detector = None
            self.detector_key = None
        except ROIHatasi as exc:
            messagebox.showerror("ROI Hatası", str(exc))

    def _load_roi_dialog(self):
        path = filedialog.askopenfilename(
            title="ROI JSON Dosyası Seç",
            initialdir=str(KOK / "dataset"),
            filetypes=[("JSON", "*.json"), ("Tüm Dosyalar", "*.*")],
        )
        if path:
            self._load_rois_from_path(Path(path))
            if self.current_frame is not None and (self.is_image or not self.playing):
                self._run_single_frame()

    def _save_roi_dialog(self):
        if not self.rois or self.current_frame is None:
            messagebox.showwarning("Uyarı", "Kaydedilecek ROI yok.")
            return
        if self.source_path and not str(self.source_path).isdigit():
            src_p = Path(self.source_path)
            init_dir = str(src_p.parent)
            init_file = f"{src_p.stem}_rois.json"
        else:
            init_dir = str(KOK / "dataset")
            init_file = "kamera_rois.json"
        path = filedialog.asksaveasfilename(
            title="ROI Dosyasını Kaydet",
            initialdir=init_dir,
            initialfile=init_file,
            defaultextension=".json",
            filetypes=[("JSON", "*.json")],
        )
        if not path:
            return
        h, w = self.current_frame.shape[:2]
        spots_json = []
        for r in self.rois:
            item = {
                "id": int(r["id"]),
                "x": int(r["x"]),
                "y": int(r["y"]),
                "width": int(r["width"]),
                "height": int(r["height"]),
            }
            if "points" in r:
                item["points"] = np.asarray(r["points"], dtype=int).tolist()
            if not r.get("visible", True):
                item["visible"] = False
            spots_json.append(item)
        data = {
            "image": Path(self.source_path).name if self.source_path else "camera",
            "image_width": w,
            "image_height": h,
            "spots": spots_json,
        }
        Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        self._set_status(f"{len(spots_json)} ROI kaydedildi: {Path(path).name}")

    def _clear_rois(self):
        self.rois = []
        self._poly_pts = []
        self._on_rois_updated()
        self._set_status("Tüm ROI alanları temizlendi.")

    # ------------------------------------------------------------------ KAYIT
    def _save_snapshot(self):
        if self.last_rendered is None:
            messagebox.showinfo("Bilgi", "Kaydedilecek görüntü yok.")
            return
        SONUCLAR_DIR.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = SONUCLAR_DIR / f"gui_snapshot_{ts}.jpg"
        cv2.imwrite(str(out_path), self.last_rendered)
        self._set_status(f"Fotoğraf kaydedildi: {out_path}")

    def _toggle_recording(self):
        if self.is_image:
            messagebox.showinfo("Bilgi", "Video kaydı yalnızca video veya canlı kamera modunda aktiftir.")
            return
        self.recording = not self.recording
        if self.recording:
            self.writer = None
            self.btn_rec.configure(text="■ Kaydı Durdur", fg_color="#DC2626")
            self._set_status("Video kaydı başladı...")
        else:
            if self.writer is not None:
                self.writer.release()
                self.writer = None
                self._set_status(f"Video kaydedildi: {getattr(self, '_rec_path', '')}")
            self.btn_rec.configure(text="● Video Kaydet", fg_color="#991B1B")

    def _on_close(self):
        self._stop_stream()
        self.destroy()


def main():
    app = OtoparkApp()
    app.mainloop()


if __name__ == "__main__":
    main()
