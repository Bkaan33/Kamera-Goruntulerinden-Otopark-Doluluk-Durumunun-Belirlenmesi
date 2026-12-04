"""Çoklu kamera (MetaPKLot: PKLot + CNRPark-EXT) evrensel park yeri sınıflandırıcı eğitimi.

8 farklı kameradan alınan ~17.500 park yeri kırpımıyla MobileNetV3-Small eğitir.
Doğrulama için ayrı bir kamera (cnr_cam6) dışarıda bırakılır (camera-level split);
böylece seçilen model en iyi "hiç görülmemiş kamera" genellemesine sahip olur.

Kullanım:
    .venv/Scripts/python.exe tests/train_spot_classifier.py
    .venv/Scripts/python.exe tests/train_spot_classifier.py --epochs 12 --batch-size 128
"""

import argparse
import json
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

KOK = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(KOK / "detector"))
from universal_detector import VARSAYILAN_CNN_MODEL, _crop_spot, build_mobilenet_spot_model  # noqa: E402

MULTICAMERA_DIR = KOK / "dataset" / "multicamera"


def extract_crops_in_memory(entries: list, img_size: int = 96, pad_ratio: float = 0.08):
    """Manifest kayıtlarındaki her park yerini kırpıp (RGB uint8 array, label, camera) listesi üretir."""
    samples = []
    for entry in entries:
        img_path = MULTICAMERA_DIR / entry["image"]
        frame = cv2.imread(str(img_path))
        if frame is None:
            continue
        cam = entry["camera"]
        for spot in entry["spots"]:
            crop = _crop_spot(frame, spot, pad_ratio=pad_ratio)
            crop = cv2.resize(crop, (img_size, img_size), interpolation=cv2.INTER_LINEAR)
            crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            samples.append((crop, 1.0 if spot["occupied"] else 0.0, cam))
    return samples


class SpotPatchDataset(Dataset):
    def __init__(self, samples: list, transform=None):
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        arr, label, _ = self.samples[idx]
        img = Image.fromarray(arr)
        if self.transform:
            img = self.transform(img)
        return img, torch.tensor(label, dtype=torch.float32)


def evaluate(net, loader, device):
    net.eval()
    correct = total = fp = fn = 0
    loss_sum = 0.0
    criterion = nn.BCEWithLogitsLoss()
    with torch.inference_mode():
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            logits = net(x).squeeze(-1)
            loss_sum += float(criterion(logits, y).item()) * len(y)
            preds = (torch.sigmoid(logits) > 0.5).float()
            correct += int((preds == y).sum().item())
            fp += int(((preds == 1) & (y == 0)).sum().item())
            fn += int(((preds == 0) & (y == 1)).sum().item())
            total += len(y)
    return {
        "loss": loss_sum / max(1, total),
        "acc": correct / max(1, total),
        "fp": fp,
        "fn": fn,
        "total": total,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--img-size", type=int, default=96)
    ap.add_argument("--pad-ratio", type=float, default=0.08)
    ap.add_argument("--val-camera", default="cnr_cam6",
                    help="Eğitim setinden kamera-düzeyinde doğrulama için ayrılacak kamera")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=str(VARSAYILAN_CNN_MODEL))
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    manifest_path = MULTICAMERA_DIR / "manifest.json"
    if not manifest_path.exists():
        print("Hata: Çoklu kamera veri seti yok. Önce 'python dataset/prepare_multicamera.py' çalıştırın.")
        return 1

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    train_entries = [e for e in manifest["images"] if e["split"] == "train" and e["camera"] != args.val_camera]
    val_entries = [e for e in manifest["images"] if e["split"] == "train" and e["camera"] == args.val_camera]

    print(f"Kırpımlar belleğe hazırlanıyor (img_size={args.img_size}, pad={args.pad_ratio})...")
    t0 = time.perf_counter()
    train_samples = extract_crops_in_memory(train_entries, args.img_size, args.pad_ratio)
    val_samples = extract_crops_in_memory(val_entries, args.img_size, args.pad_ratio)
    print(f"  Eğitim: {len(train_samples)} park yeri ({len(train_entries)} görüntü, {len({e['camera'] for e in train_entries})} kamera)")
    print(f"  Doğrulama ({args.val_camera}): {len(val_samples)} park yeri ({len(val_entries)} görüntü)  [{time.perf_counter() - t0:.1f}s]")

    train_tf = transforms.Compose([
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.2),
        transforms.RandomRotation(degrees=18),
        transforms.ColorJitter(brightness=0.35, contrast=0.35, saturation=0.30, hue=0.06),
        transforms.RandomGrayscale(p=0.10),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        transforms.RandomErasing(p=0.25, scale=(0.04, 0.22), ratio=(0.3, 3.3)),
    ])
    val_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    train_loader = DataLoader(
        SpotPatchDataset(train_samples, train_tf),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        SpotPatchDataset(val_samples, val_tf),
        batch_size=args.batch_size * 2,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Cihaz: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    net = build_mobilenet_spot_model(pretrained=True).to(device)

    pos = sum(1 for _, y, _ in train_samples if y == 1.0)
    neg = len(train_samples) - pos
    pos_weight = torch.tensor([neg / max(1, pos)], dtype=torch.float32, device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=2e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_acc = -1.0
    best_state = None
    best_epoch = 0

    print(f"\n{'Epoch':>5}  {'TrainLoss':>9}  {'ValLoss':>8}  {'ValAcc':>7}  {'Y.Boş':>5}  {'Y.Dolu':>6}  {'Süre':>6}")
    print("-" * 58)
    for epoch in range(1, args.epochs + 1):
        ep_t0 = time.perf_counter()
        net.train()
        running_loss = 0.0
        seen = 0
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = net(x).squeeze(-1)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * len(y)
            seen += len(y)
        scheduler.step()

        train_loss = running_loss / max(1, seen)
        val_m = evaluate(net, val_loader, device)
        dt = time.perf_counter() - ep_t0
        mark = ""
        if val_m["acc"] >= best_acc:
            best_acc = val_m["acc"]
            best_epoch = epoch
            best_state = {k: v.detach().cpu() for k, v in net.state_dict().items()}
            mark = " *"
        print(f"{epoch:>5}  {train_loss:>9.4f}  {val_m['loss']:>8.4f}  {val_m['acc']:>6.2%}  "
              f"{val_m['fn']:>5}  {val_m['fp']:>6}  {dt:>5.1f}s{mark}")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "arch": "mobilenet_v3_small",
        "img_size": args.img_size,
        "pad_ratio": args.pad_ratio,
        "threshold": 0.5,
        "val_camera": args.val_camera,
        "best_epoch": best_epoch,
        "best_val_acc": round(best_acc, 4),
        "train_cameras": sorted({e["camera"] for e in train_entries}),
        "state_dict": best_state,
    }, str(out_path))
    print(f"\nEn iyi model (epoch {best_epoch}, {args.val_camera} doğruluk={best_acc:.2%}) kaydedildi: {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
