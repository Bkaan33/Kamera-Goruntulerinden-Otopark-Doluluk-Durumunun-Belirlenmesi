"""Otopark doluluk sistemi - çalıştırma dosyası.

Örnekler:
    # Evrensel hibrit mod (HER otopark kamerası/videosu için önerilen, boş referans gerekmez)
    python detector/main.py --source dataset/images/2012-12-11_17_06_09.jpg --hybrid

    # Evrensel YOLO modu (araç segmentasyonu + ROI poligonu)
    python detector/main.py --source otopark.mp4 --rois dataset/kendi_rois.json --yolo

    # Sıfır-ROI otomatik mod (hiç ROI dosyası olmadan doğrudan video/kameradaki araçları tespit eder)
    python detector/main.py --source dataset/videos/carPark.mp4 --auto

    # Çoklu-kamera CNN modu (çok hızlı, boş referans gerekmez)
    python detector/main.py --source dataset/images/2012-12-11_17_06_09.jpg --cnn

    # Klasik OpenCV (varsayılan, mevcut testlerle tam uyumlu)
    python detector/main.py --source dataset/images/2012-12-11_17_06_09.jpg

Pencerede: q veya ESC = çıkış, + / - = eşiği değiştir, boşluk = duraklat (video).
"""

import argparse
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))
from parking_detector import (  # noqa: E402
    VARSAYILAN_MEDYAN,
    VARSAYILAN_MODEL_DOSYASI,
    VARSAYILAN_ROI_DOSYASI,
    ParkingDetector,
    ROIHatasi,
    bos_sayisi,
    izlenen_sayisi,
    load_rois,
    model_oku,
    referans_oku,
    referans_yolu,
    save_predictions,
)

YESIL = (0, 200, 0)
KIRMIZI = (0, 0, 220)
GRI = (160, 160, 160)
TURUNCU = (0, 165, 255)
GORUNTU_UZANTILARI = {".jpg", ".jpeg", ".png", ".bmp"}


def ciz(frame, sonuclar, esik, fps=None, yontem="oran", auto_mode=False):
    """Alanları yeşil/kırmızı çizer, sayacı ve bilgileri ekrana yazar."""
    cikti = frame.copy()
    for s in sonuclar:
        if auto_mode:
            renk = TURUNCU
        else:
            renk = GRI if s["occupied"] is None else (KIRMIZI if s["occupied"] else YESIL)
        cv2.polylines(cikti, [s["points"]], True, renk, 2)
        x, y = s["points"].min(axis=0)
        etiket = f"Arac {s['score']:.2f}" if auto_mode else f"{s['score']:.2f}"
        cv2.putText(cikti, etiket, (int(x) + 3, max(14, int(y) + 14)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, renk, 1, cv2.LINE_AA)

    if auto_mode:
        metin = f"Tespit Edilen Arac: {len(sonuclar)}"
        baslik_renk = TURUNCU
    else:
        bos, toplam = bos_sayisi(sonuclar), izlenen_sayisi(sonuclar)
        # OpenCV Türkçe karakter (ş, ı) çizemediği için "Bos" yazılıyor
        metin = f"Bos: {bos} / {toplam}"
        baslik_renk = YESIL if bos else KIRMIZI

    bilgi = f"{yontem} esik={esik:.2f}" + (f"  fps={fps:.0f}" if fps else "")
    (tw, th), _ = cv2.getTextSize(metin, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
    (bw, _), _ = cv2.getTextSize(bilgi, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
    kutu_w = max(tw, bw, 160)
    cv2.rectangle(cikti, (10, 10), (30 + kutu_w, 48 + th), (35, 35, 35), -1)
    cv2.putText(cikti, metin, (20, 20 + th), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                baslik_renk, 2, cv2.LINE_AA)
    cv2.putText(cikti, bilgi, (20, 40 + th), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                (255, 255, 255), 1, cv2.LINE_AA)
    return cikti


def yontem_adi(detector):
    sinif = type(detector).__name__
    if sinif == "AutoSpotYOLODetector":
        return "otomatik (ROI'siz)"
    if sinif == "HybridParkingDetector":
        return "hibrit (CNN+YOLO)"
    if sinif == "CNNSpotDetector":
        return "CNN (MobileNetV3)"
    if sinif == "YOLOParkingDetector":
        return "YOLO (auto)" if getattr(detector, "auto_mode", False) else "YOLO"
    return "model" if getattr(detector, "model", None) else ("referans" if detector.referansli else "oran")


def tus_isle(tus, detector):
    """Klavye kısayolları. Çıkılacaksa False döndürür."""
    if tus in (ord("q"), 27):
        return False
    if tus in (ord("+"), ord("=")):
        detector.esik = min(detector.esik + 0.02, 1.0)
    elif tus == ord("-"):
        detector.esik = max(detector.esik - 0.02, -1.0)
    return True


def fotograf_isle(args, detector):
    frame = cv2.imread(args.source)
    if frame is None:
        print(f"Hata: '{args.source}' okunamadı. Dosya yolu ve formatı doğru mu?")
        return 1

    auto_mode = getattr(detector, "auto_mode", False)
    while True:
        baslangic = time.perf_counter()
        sonuclar = detector.detect(frame)
        sure = (time.perf_counter() - baslangic) * 1000
        cikti = ciz(frame, sonuclar, detector.esik, yontem=yontem_adi(detector), auto_mode=auto_mode)

        if args.show:
            cv2.imshow("Otopark Doluluk", cikti)
            if tus_isle(cv2.waitKey(0) & 0xFF, detector):
                continue
        break

    if auto_mode:
        print(f"Tespit edilen araç: {len(sonuclar)}  ({sure:.1f} ms)")
    else:
        print(f"Boş: {bos_sayisi(sonuclar)} / {izlenen_sayisi(sonuclar)}  ({sure:.1f} ms)"
              + (f", {len(sonuclar) - izlenen_sayisi(sonuclar)} yer izlenmiyor"
                 if izlenen_sayisi(sonuclar) < len(sonuclar) else ""))
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(args.output, cikti)
        print(f"Çıktı görüntüsü kaydedildi: {args.output}")
    if args.save_json and not auto_mode:
        save_predictions(sonuclar, Path(args.source).name, args.save_json, args.scenario)
        print(f"Tahminler kaydedildi: {args.save_json}")
    return 0


def video_isle(args, detector):
    kaynak = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(kaynak)
    if not cap.isOpened():
        print(f"Hata: '{args.source}' açılamadı. "
              + ("Kamera bağlı mı?" if isinstance(kaynak, int) else "Dosya yolu doğru mu?"))
        return 1

    auto_mode = getattr(detector, "auto_mode", False)
    yazici, duraklat, fps, sonuclar, frame = None, False, 0.0, [], None
    kare_sayisi = 0
    try:
        while True:
            if not duraklat or frame is None:
                ok, frame = cap.read()
                if not ok or frame is None:
                    if args.loop and not isinstance(kaynak, int):
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        continue
                    break
                kare_sayisi += 1

            baslangic = time.perf_counter()
            sonuclar = detector.detect(frame)
            gecen = max(time.perf_counter() - baslangic, 1e-6)
            fps = 0.9 * fps + 0.1 * (1 / gecen) if fps else 1 / gecen
            cikti = ciz(frame, sonuclar, detector.esik, fps, yontem_adi(detector), auto_mode=auto_mode)

            if args.output:
                if yazici is None:
                    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
                    h, w = cikti.shape[:2]
                    yazici = cv2.VideoWriter(args.output, cv2.VideoWriter_fourcc(*"mp4v"),
                                             cap.get(cv2.CAP_PROP_FPS) or 25, (w, h))
                yazici.write(cikti)

            if args.show:
                cv2.imshow("Otopark Doluluk", cikti)
                tus = cv2.waitKey(1) & 0xFF
                if tus == ord(" "):
                    duraklat = not duraklat
                elif not tus_isle(tus, detector):
                    break

            if args.max_frames and kare_sayisi >= args.max_frames:
                break
    finally:
        cap.release()
        if yazici:
            yazici.release()

    if sonuclar:
        if auto_mode:
            print(f"Son kare ({kare_sayisi} kare) - Tespit edilen araç: {len(sonuclar)}, ~{fps:.1f} FPS")
        else:
            print(f"Son kare ({kare_sayisi} kare) - Boş: {bos_sayisi(sonuclar)} / {izlenen_sayisi(sonuclar)}, ~{fps:.1f} FPS")
    return 0


def main():
    ap = argparse.ArgumentParser(description="Kamera görüntülerinden otopark doluluk tespiti")
    ap.add_argument("--source", required=True, help="Fotoğraf, video yolu, RTSP adresi veya kamera numarası (0)")
    ap.add_argument("--rois", default=str(VARSAYILAN_ROI_DOSYASI),
                    help="ROI dosyası (varsayılan: dataset/rois_poligon.json)")
    ap.add_argument("--threshold", type=float,
                    help="Doluluk eşiği (verilmezse seçilen yöntemin varsayılanı kullanılır)")

    # Evrensel derin öğrenme modları (her kamera/video için)
    ap.add_argument("--yolo", action="store_true",
                    help="Evrensel YOLO araç segmentasyonu + ROI kesişimi (boş referans gerekmez)")
    ap.add_argument("--cnn", action="store_true",
                    help="Çoklu-kamera MobileNetV3-Small sınıflandırıcısı (boş referans gerekmez)")
    ap.add_argument("--hybrid", action="store_true",
                    help="Evrensel hibrit mod: CNN + YOLO birleşimi (en yüksek genelleme)")
    ap.add_argument("--auto", action="store_true",
                    help="Sıfır-ROI otomatik araç sayımı (CCTV + kuşbakışı otomatik algılar)")
    ap.add_argument("--auto-spots", action="store_true",
                    help="Sıfır-ROI otomatik BOŞ+DOLU park yeri taraması (ROI dosyası gerekmez)")
    ap.add_argument("--weights", default="yolo11s-seg.pt",
                    help="YOLO ağırlık dosyası (varsayılan: yolo11s-seg.pt)")
    ap.add_argument("--cnn-model", help="Eğitilmiş CNN model yolu (varsayılan: models/spot_classifier.pt)")
    ap.add_argument("--device", help="Hesaplama cihazı: cuda:0 veya cpu (varsayılan: otomatik)")

    # Klasik OpenCV seçenekleri
    ap.add_argument("--reference", help="Aynı kameradan boş otopark fotoğrafı "
                    "(varsayılan: ROI dosyasındaki reference_image)")
    ap.add_argument("--no-reference", action="store_true",
                    help="Boş referansı kullanma, sadece kenar oranına bak")
    ap.add_argument("--model", nargs="?", const=str(VARSAYILAN_MODEL_DOSYASI),
                    help="Lojistik regresyon modelini kullan (varsayılan dosya: dataset/model.json)")
    ap.add_argument("--median", type=int, default=VARSAYILAN_MEDYAN,
                    help="Eşikleme sonrası medyan filtre (0 = kapalı)")
    ap.add_argument("--history", type=int, default=5, help="Video için çoğunluk oyu kare sayısı")
    ap.add_argument("--output", help="Çıktıyı kaydet (fotoğraf veya .mp4)")
    ap.add_argument("--save-json", help="Tahminleri evaluate.py formatında kaydet (sadece fotoğraf)")
    ap.add_argument("--scenario", help="Test senaryosu etiketi (S1, S2...)")
    ap.add_argument("--loop", action="store_true", help="Video bitince başa sar")
    ap.add_argument("--max-frames", type=int, default=0, help="Video için işlenecek en fazla kare (0 = sınırsız)")
    ap.add_argument("--no-show", dest="show", action="store_false", help="Pencere açma")
    args = ap.parse_args()

    fotograf = Path(args.source).suffix.lower() in GORUNTU_UZANTILARI
    gecmis = 1 if fotograf else max(args.history, 1)

    if args.auto_spots:
        from universal_detector import AutoSpotYOLODetector
        try:
            detector = AutoSpotYOLODetector(esik=args.threshold, device=args.device)
        except FileNotFoundError as e:
            print(f"Hata: {e}")
            return 1
        print(f"Sıfır-ROI otomatik park yeri tarama modu ({detector.model_path.name}, cihaz: {detector.device})")
    elif args.auto:
        from universal_detector import YOLOParkingDetector
        detector = YOLOParkingDetector(rois=None, weights=args.weights, esik=args.threshold,
                                       gecmis=1, device=args.device)
        print(f"Sıfır-ROI otomatik YOLO modu ({args.weights}, cihaz: {detector.device})")
    else:
        try:
            rois = load_rois(args.rois)
        except ROIHatasi as e:
            print(f"Hata: {e}")
            return 1
        print(f"{len(rois)} park alanı yüklendi.")

        if args.hybrid or args.cnn or args.yolo:
            from universal_detector import (
                VARSAYILAN_CNN_MODEL,
                CNNSpotDetector,
                HybridParkingDetector,
                YOLOParkingDetector,
            )
            cnn_path = args.cnn_model or str(VARSAYILAN_CNN_MODEL)
            if args.hybrid:
                if not Path(cnn_path).exists():
                    print(f"Hata: CNN modeli bulunamadı: {cnn_path}. Önce 'python tests/train_spot_classifier.py' çalıştırın.")
                    return 1
                detector = HybridParkingDetector(rois, cnn_path=cnn_path, yolo_weights=args.weights,
                                                 esik=args.threshold, gecmis=gecmis, device=args.device)
                print(f"Evrensel hibrit mod (CNN + {args.weights})")
            elif args.cnn:
                if not Path(cnn_path).exists():
                    print(f"Hata: CNN modeli bulunamadı: {cnn_path}. Önce 'python tests/train_spot_classifier.py' çalıştırın.")
                    return 1
                detector = CNNSpotDetector(rois, model_path=cnn_path, esik=args.threshold,
                                           gecmis=gecmis, device=args.device)
                print(f"Çoklu-kamera CNN modu ({Path(cnn_path).name}, cihaz: {detector.device})")
            else:
                detector = YOLOParkingDetector(rois, weights=args.weights, esik=args.threshold,
                                               gecmis=gecmis, device=args.device)
                print(f"Evrensel YOLO modu ({args.weights}, cihaz: {detector.device})")
        else:
            referans = None
            if not args.no_reference:
                ref_yolu = args.reference or referans_yolu(args.rois)
                if ref_yolu:
                    try:
                        referans = referans_oku(ref_yolu)
                    except ROIHatasi as e:
                        print(f"Hata: {e}")
                        return 1
                    print(f"Boş referans: {Path(ref_yolu).name}")

            model = None
            if args.model:
                if referans is None:
                    print("Hata: --model boş referans gerektirir (ROI dosyasında reference_image "
                          "veya --reference).")
                    return 1
                try:
                    model = model_oku(args.model)
                except ROIHatasi as e:
                    print(f"Hata: {e}")
                    return 1
                print(f"Model: {Path(args.model).name}")

            detector = ParkingDetector(rois, esik=args.threshold, gecmis=gecmis,
                                       medyan=args.median, referans=referans, model=model)

    try:
        return fotograf_isle(args, detector) if fotograf else video_isle(args, detector)
    finally:
        if args.show:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    sys.exit(main())
