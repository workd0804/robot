"""1번 모델 오탐(차가 아닌데 차로 잡음) 비교. 같은 확신도 기준에서 정밀도·사진당 오탐 수를 모델별로 잰다.

    python eval_fp.py --weights runs\\vehicle\\visdrone_v1-2\\weights\\best.pt runs\\vehicle\\visdrone_ov_v1\\weights\\best.pt
                      --images data\\vehicle_visdrone\\images\\val --device 0

- 정답 라벨: images → labels 같은 이름 .txt (YOLO 형식). 라벨 없는 사진은 '차 없음'으로 침.
- 오탐 = 어떤 정답 박스와도 IoU < --iou 인 예측 박스.
- **마지막 모델에만 있는 오탐** (앞 모델들은 같은 자리에 아무것도 안 낸 것) 중 확신도 높은 순으로 잘라
  --out/new_fp_sheet.jpg 에 모음 → 새 모델이 새로 만든 오탐이 무엇인지 눈으로 확인.
주의: VisDrone은 정답에서 빠진 차(무시 영역, 가려진 차)가 있어 '오탐' 일부는 실제 차일 수 있음. 비교용 숫자로만 볼 것.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO


def iou_mat(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (aa[:, None] + ab[None, :] - inter + 1e-9)


def load_gt(img: Path, w: int, h: int) -> np.ndarray:
    lab = Path(str(img.parent).replace("images", "labels")) / (img.stem + ".txt")
    out = []
    if lab.exists():
        for line in lab.read_text().split("\n"):
            p = line.split()
            if len(p) >= 5:
                cx, cy, bw, bh = (float(v) for v in p[1:5])
                out.append([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h])
    return np.array(out).reshape(-1, 4)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", nargs="+", required=True)
    ap.add_argument("--images", default="data/vehicle_visdrone/images/val")
    ap.add_argument("--conf", type=float, default=0.25, help="vision.py 1번 기본과 같게")
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default="runs/fp_check")
    ap.add_argument("--sheet", type=int, default=48, help="새 오탐 그림에 넣을 개수")
    a = ap.parse_args()

    imgs = sorted(p for p in Path(a.images).iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    print(f"사진 {len(imgs)}장, conf {a.conf}, IoU {a.iou}")
    preds = []  # 모델별: {img: (boxes, confs)}
    for w in a.weights:
        m = YOLO(w); d = {}
        for i in range(0, len(imgs), 16):
            for p, r in zip(imgs[i:i + 16], m.predict([str(x) for x in imgs[i:i + 16]], conf=a.conf, imgsz=a.imgsz,
                                                     device=a.device, verbose=False)):
                d[p] = (r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy())
        preds.append(d)

    hw = {p: cv2.imread(str(p)).shape[:2] for p in imgs}
    new_fp = []
    for k, w in enumerate(a.weights):
        tp = fp = ngt = hit = 0; fp_conf = []
        for p in imgs:
            hh, ww = hw[p]
            gt = load_gt(p, ww, hh); ngt += len(gt)
            b, c = preds[k][p]
            M = iou_mat(b, gt)
            ok = M.max(1) >= a.iou if len(gt) else np.zeros(len(b), bool)
            tp += int(ok.sum()); fp += int((~ok).sum()); fp_conf += list(c[~ok])
            if len(gt):
                hit += int((M.max(0) >= a.iou).sum()) if len(b) else 0
            if k == len(a.weights) - 1:
                for j in np.where(~ok)[0]:
                    prev = [preds[q][p][0] for q in range(k)]
                    if all(len(pb) == 0 or iou_mat(b[j:j + 1], pb).max() < 0.3 for pb in prev):
                        new_fp.append((float(c[j]), p, b[j]))
        fc = np.array(fp_conf)
        print(f"\n[{w}]\n  정밀도 {tp / max(1, tp + fp):.3f} | Recall {hit / max(1, ngt):.3f} | 오탐 {fp}개 (사진당 {fp / len(imgs):.2f})"
              f" | 확신도 0.5 이상 오탐 {int((fc >= 0.5).sum())}개")

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    new_fp.sort(key=lambda x: -x[0])
    print(f"\n마지막 모델에만 있는 오탐: {len(new_fp)}개 (확신도 0.5 이상 {sum(1 for x in new_fp if x[0] >= 0.5)}개)")
    T = 160; tiles = []
    for c, p, b in new_fp[:a.sheet]:
        im = cv2.imread(str(p)); x1, y1, x2, y2 = b.astype(int); m = max(20, int(0.8 * max(x2 - x1, y2 - y1)))
        X1, Y1 = max(0, x1 - m), max(0, y1 - m)
        crop = im[Y1:y2 + m, X1:x2 + m].copy()
        cv2.rectangle(crop, (x1 - X1, y1 - Y1), (x2 - X1, y2 - Y1), (0, 0, 255), 1)
        s = T / max(crop.shape[:2]); crop = cv2.resize(crop, (max(1, int(crop.shape[1] * s)), max(1, int(crop.shape[0] * s))))
        t = np.full((T + 18, T, 3), 255, np.uint8); t[:crop.shape[0], :crop.shape[1]] = crop
        cv2.putText(t, f"{c:.2f} {p.stem[:14]}", (2, T + 13), 0, 0.33, (0, 0, 255), 1); tiles.append(t)
    if tiles:
        while len(tiles) % 8:
            tiles.append(np.full_like(tiles[0], 255))
        cv2.imwrite(str(out / "new_fp_sheet.jpg"), np.vstack([np.hstack(tiles[i:i + 8]) for i in range(0, len(tiles), 8)]))
        with open(out / "new_fp.csv", "w", encoding="utf-8") as f:
            f.write("conf,image,x1,y1,x2,y2\n")
            for c, p, b in new_fp:
                f.write(f"{c:.3f},{p.name}," + ",".join(f"{v:.0f}" for v in b) + "\n")
        print(f"저장: {out / 'new_fp_sheet.jpg'}, {out / 'new_fp.csv'}")


if __name__ == "__main__":
    main()
