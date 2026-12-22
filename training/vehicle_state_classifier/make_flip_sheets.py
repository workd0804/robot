"""(11-24) 1단계: 버린(drop) AirSynDrone 크롭이 나온 원본 사진을 축소판 모음 그림으로 만든다.
Claude가 그림을 보고 '사진 전체가 뒤집힌' 사진 번호를 고른다 → 2단계(flip_fix.py)에서 똑바로 세움.

    python make_flip_sheets.py

결과: crops/flip_sheets/sheet_00.jpg ... (한 장에 48장, 번호 표시)
      crops/flip_sheets/index.csv (no, image, n_crops)
장난감 구간(사진 번호 00326~00925)은 뺀다.
"""
from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

SRC = "AirSynDrone_v10i_yolov8"


def read_labels(path: Path):
    lab = {}
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["label"]:
                lab[r["crop"]] = r["label"]
            else:
                lab.pop(r["crop"], None)
    return lab


def main():
    root = Path("crops")
    out = root / "flip_sheets"
    out.mkdir(exist_ok=True)
    lab = read_labels(root / "labels.csv")
    with open(root / "manifest.csv", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["src"] == SRC]
    by_img = defaultdict(list)
    for r in rows:
        by_img[r["image"]].append(r)
    picked = []
    for img, rs in sorted(by_img.items()):
        i = int(rs[0]["crop"].split("__")[1][:5])
        if 326 <= i <= 925:
            continue
        labels = [lab.get(r["crop"]) for r in rs]
        if "drop" in labels and not any(l in ("normal", "damaged", "overturned") for l in labels):
            picked.append((img, len(rs)))   # 크롭이 전부 버림(또는 미분류)인 사진만
    print(f"후보 사진 {len(picked)}장 (크롭이 모두 버림인 AirSynDrone 사진, 장난감 구간 제외)")

    with open(out / "index.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["no", "image", "n_crops"])
        for k, (img, n) in enumerate(picked):
            w.writerow([k, img, n])

    S, C, R = 200, 8, 6
    for s in range(0, len(picked), C * R):
        canvas = np.full((R * (S + 18), C * S, 3), 255, np.uint8)
        for k, (img, _) in enumerate(picked[s:s + C * R]):
            data = np.fromfile(img, dtype=np.uint8)
            im = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
            x, y = (k % C) * S, (k // C) * (S + 18)
            if im is not None:
                h, w_ = im.shape[:2]
                sc = S / max(h, w_)
                im = cv2.resize(im, (max(1, int(w_ * sc)), max(1, int(h * sc))), interpolation=cv2.INTER_AREA)
                canvas[y + 18:y + 18 + im.shape[0], x:x + im.shape[1]] = im
            cv2.putText(canvas, str(s + k), (x + 3, y + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 200), 1)
        cv2.imencode(".jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tofile(str(out / f"sheet_{s // (C * R):02d}.jpg"))
    print(f"그림 {(len(picked) + C * R - 1) // (C * R)}장 → {out}")


if __name__ == "__main__":
    main()
