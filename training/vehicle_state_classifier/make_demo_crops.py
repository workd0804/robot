"""시연 카메라 영상·사진 → 2번 학습용 차량 크롭.

폴더 구조 (영상 하나에 모형 하나, 상태 하나만 찍기):
    <src>/normal/*.mp4|jpg        바로 선 모형
    <src>/overturned/*.mp4|jpg    옆으로 누운(90도)·뒤집힌(180도) 모형
    <src>/damaged/...             (있으면)

    python make_demo_crops.py --src ..\\demo_raw\\1219 --out data\\demo_crops\\1219

- 1번 모델로 차를 찾고, 화면 가장자리에 닿지 않은 박스를 **전부**(--mode all, 기본) 또는 가장 큰 것 하나만 자른다
  (화면 끝의 신발·의자 오탐 제외). 그래도 섞일 수 있으니 sheet_*.jpg로 꼭 확인.
- 영상은 --fps 장/초로만 뽑고, 직전에 저장한 프레임과 거의 같으면 버린다 (연속 프레임 과적합 방지).
- 자르기는 common.crop_square (정사각형, 여백 0.15) — 기존 2번 학습 크롭·vision.py와 똑같이.
- 결과: <out>/<label>/<영상이름>__f<프레임>.jpg, <out>/manifest.csv, <out>/sheet_<label>.jpg (Claude 확인용 모음)
- 영상 이름이 곧 '촬영 단위'다. 학습/평가 나누기는 build_demo_dataset.py에서 영상 단위로 한다.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from common import DEFAULT_PAD, crop_square  # 2번 학습·vision.py와 같은 자르기(정사각형, 여백 0.15)

VID = {".mp4", ".mov", ".avi", ".mkv", ".m4v"}
IMG = {".jpg", ".jpeg", ".png", ".bmp"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--weights", default="../share_vision/models/1_vehicle/best_ov_v1.pt")
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--conf", type=float, default=0.4)
    ap.add_argument("--fps", type=float, default=2.0, help="영상에서 초당 뽑을 장수")
    ap.add_argument("--pad", type=float, default=DEFAULT_PAD)
    ap.add_argument("--min-diff", type=float, default=6.0, help="직전 크롭과 평균 밝기 차(0~255)가 이보다 작으면 버림")
    ap.add_argument("--min-side", type=int, default=40, help="박스 긴 변이 이보다 작으면 버림(px)")
    ap.add_argument("--edge", type=float, default=0.01, help="화면 가장자리에 닿은 박스(신발·의자 등)는 버림. 0이면 끔")
    ap.add_argument("--mode", choices=["all", "largest"], default="all",
                    help="all: 가장자리 아닌 박스 전부 (영상 속 모형이 모두 같은 상태일 때) / largest: 가장 큰 박스 하나")
    ap.add_argument("--device", default=None)
    a = ap.parse_args()

    src, out = Path(a.src), Path(a.out)
    model = YOLO(a.weights)
    rows, keep = [], {}

    def frames(p: Path):
        if p.suffix.lower() in IMG:
            im = cv2.imread(str(p))
            if im is not None:
                yield 0, im
            return
        cap = cv2.VideoCapture(str(p))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        step = max(1, round(fps / a.fps))
        k = 0
        while True:
            ok = cap.grab()
            if not ok:
                break
            if k % step == 0:
                ok, im = cap.retrieve()
                if ok:
                    yield k, im
            k += 1

    for ldir in sorted(d for d in src.iterdir() if d.is_dir()):
        label = ldir.name
        (out / label).mkdir(parents=True, exist_ok=True)
        for f in sorted(p for p in ldir.iterdir() if p.suffix.lower() in VID | IMG):
            prev, nk, nf = None, 0, 0
            for k, im in frames(f):
                nf += 1
                r = model.predict(im, conf=a.conf, imgsz=a.imgsz, device=a.device, verbose=False)[0]
                if not len(r.boxes):
                    continue
                b = r.boxes.xyxy.cpu().numpy(); c = r.boxes.conf.cpu().numpy()
                H, W = im.shape[:2]
                if a.edge > 0:
                    e = a.edge * max(H, W)
                    ok = (b[:, 0] > e) & (b[:, 1] > e) & (b[:, 2] < W - e) & (b[:, 3] < H - e)
                    b, c = b[ok], c[ok]
                    if not len(b):
                        continue
                area = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
                order = [int(area.argmax())] if a.mode == "largest" else list(np.argsort(-area))
                order = [j for j in order if max(b[j, 2] - b[j, 0], b[j, 3] - b[j, 1]) >= a.min_side]
                if not order:
                    continue
                # 중복 판단은 프레임 전체로 (직전에 저장한 프레임과 거의 같으면 이 프레임의 박스 전부 버림)
                small = cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32)
                if prev is not None and np.abs(small - prev).mean() < a.min_diff:
                    continue
                prev = small
                for n_, j in enumerate(order):
                    x1, y1, x2, y2 = b[j]
                    crop = crop_square(im, (x1, y1, x2, y2), a.pad)
                    name = f"{f.stem}__f{k:05d}_{n_}.jpg"
                    cv2.imwrite(str(out / label / name), crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
                    rows.append(dict(crop=name, label=label, video=f.stem, frame=k, conf=f"{c[j]:.3f}",
                                     x1=int(x1), y1=int(y1), x2=int(x2), y2=int(y2)))
                    keep.setdefault(label, []).append(crop); nk += 1
            print(f"{label:10s} {f.name}: 프레임 {nf} → 크롭 {nk}", flush=True)

    with open(out / "manifest.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["crop", "label", "video", "frame", "conf", "x1", "y1", "x2", "y2"])
        w.writeheader(); w.writerows(rows)
    for label, crops in keep.items():  # 확인용 모음 (최대 64장, 고르게)
        idx = np.linspace(0, len(crops) - 1, min(64, len(crops))).astype(int)
        T = 140; tiles = []
        for i in idx:
            c = crops[i]; s = T / max(c.shape[:2]); c = cv2.resize(c, (max(1, int(c.shape[1] * s)), max(1, int(c.shape[0] * s))))
            t = np.full((T, T, 3), 255, np.uint8); t[:c.shape[0], :c.shape[1]] = c; tiles.append(t)
        while len(tiles) % 8:
            tiles.append(np.full((T, T, 3), 255, np.uint8))
        cv2.imwrite(str(out / f"sheet_{label}.jpg"), np.vstack([np.hstack(tiles[i:i + 8]) for i in range(0, len(tiles), 8)]))
    print(f"\n총 {len(rows)}장 → {out}")
    for label, crops in keep.items():
        print(f"  {label}: {len(crops)}장")


if __name__ == "__main__":
    main()
