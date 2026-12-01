"""rois.json'daki 37 park alanına kaynak annotasyonlardaki eğik çokgenleri ekler.

PKLot'ta park yerleri eğiktir. rois.json bunların eksenlere paralel sınır
kutularını tutar; kutular komşu zemini ve araçları da içine alır. Bu script
aynı id'lere kaynak annotasyonun 4 köşeli "segmentation" çokgenini "points"
olarak ekleyip dataset/rois_poligon.json dosyasını yazar. rois.json değişmez.

Kullanım (ağ erişimi gerektirir):
    python dataset/make_polygon_rois.py

Arşiv zaten indirildiyse:
    python dataset/make_polygon_rois.py --archive ufpr04_spots.tar.xz

Kaynak arşiv, manifest.json'daki annotation_archive_url ve SHA-256 ile doğrulanır.
Yalnızca Python standart kütüphanesini kullanır.
"""

import argparse
import hashlib
import io
import json
import tarfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# Aynı kameradan tamamen boş otopark fotoğrafı (ayar setinden, 0/37 dolu).
REFERANS = "images/2012-12-08_19_00_15.jpg"

# Kameradan görünmeyen park yerleri: büyük ağacın tepesi altında kalır, boş
# referansta alanın yaklaşık %48'i yaprakla kaplıdır (dataset/yaprak_orani.py).
GORUNMEYEN = {18}


def arsivi_oku(yol, manifest):
    if yol:
        veri = Path(yol).read_bytes()
    else:
        with urllib.request.urlopen(manifest["annotation_archive_url"], timeout=60) as r:
            veri = r.read()
    if hashlib.sha256(veri).hexdigest() != manifest["annotation_archive_sha256"]:
        raise ValueError("Arşivin SHA-256 değeri manifest.json ile uyuşmuyor.")
    with tarfile.open(fileobj=io.BytesIO(veri), mode="r:xz") as arsiv:
        uye = next(m for m in arsiv.getmembers() if m.isfile() and m.name.endswith(".json"))
        return json.load(arsiv.extractfile(uye))


def cokgen(annotation):
    seg = annotation["segmentation"]
    if isinstance(seg, str):
        seg = json.loads(seg)
    duz = seg[0]
    return [[int(round(duz[i])), int(round(duz[i + 1]))] for i in range(0, len(duz), 2)]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--archive", help="Önceden indirilmiş ufpr04_spots.tar.xz")
    ap.add_argument("--output", default=str(ROOT / "rois_poligon.json"))
    args = ap.parse_args()

    manifest = json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))
    rois = json.loads((ROOT / "rois.json").read_text(encoding="utf-8"))
    kaynak = {a["id"]: a for a in arsivi_oku(args.archive, manifest)["annotations"]}

    referans = None
    for goruntu in manifest["images"]:
        cokgenler = [cokgen(kaynak[i]) for i in goruntu["annotation_ids"]]
        if referans is None:
            referans = cokgenler
        elif cokgenler != referans:
            raise ValueError(f"{goruntu['image']} için park yeri geometrisi farklı.")

    if len(referans) != len(rois["spots"]):
        raise ValueError("Çokgen sayısı rois.json ile uyuşmuyor.")
    for alan, noktalar in zip(rois["spots"], referans):
        xs, ys = [p[0] for p in noktalar], [p[1] for p in noktalar]
        if abs(max(min(xs), 0) - alan["x"]) > 2 or abs(max(min(ys), 0) - alan["y"]) > 2:
            raise ValueError(f"{alan['id']} numaralı alanın çokgeni dikdörtgenle eşleşmiyor.")
        w, h = rois["image_width"], rois["image_height"]
        alan["points"] = [[min(max(x, 0), w - 1), min(max(y, 0), h - 1)] for x, y in noktalar]
        if alan["id"] in GORUNMEYEN:
            alan["visible"] = False

    rois["reference_image"] = REFERANS
    rois["note"] = ("rois.json ile aynı id'ler; 'points' kaynak annotasyonun eğik çokgenidir "
                    "(dataset/make_polygon_rois.py). 'reference_image' aynı kameradan tamamen boş "
                    "otopark fotoğrafıdır (ayar setinden, 0/37 dolu); detector her park yerini "
                    "bununla karşılaştırır. 18 numaralı yer 'visible': false: büyük ağacın tepesi "
                    "altında kalır, boş referansta alanının yaklaşık %48'i yaprakla kaplıdır "
                    "(dataset/yaprak_orani.py); izlenmez.")
    Path(args.output).write_text(json.dumps(rois, ensure_ascii=False, indent=2) + "\n",
                                 encoding="utf-8")
    print(f"{len(rois['spots'])} park alanı yazıldı: {args.output}")


if __name__ == "__main__":
    main()
