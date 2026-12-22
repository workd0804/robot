"""1번 모델이 뒤집힌 차를 '차'로 찾는지 잰다 (전복 박스 단위 Recall). 지금 모델과 새 모델을 같은 사진으로 비교.

    python eval_ov_recall.py --weights runs\\vehicle\\visdrone_v1-2\\weights\\best.pt runs\\vehicle\\visdrone_ov_v1\\weights\\best.pt --split val
    # 모델을 고른 뒤 한 번만:
    python eval_ov_recall.py --weights <고른 best.pt> --split test

- 정답: ..\\vehicle_state_classifier\\label_work\\ov_det_1216\\overturned_boxes.csv (2번 데이터의 전복 크롭 박스)
- 맞음: 확신도 --conf 이상, IoU --iou 이상인 박스가 있을 때
- origin=area 박스는 "사고 영역" 박스라 느슨해서 IoU가 낮게 나올 수 있다 → area 제외 값도 같이 출력
- 모든 차 Recall(검수한 라벨 기준)도 같이 출력해 일반 차량 성능이 떨어지지 않았는지 본다
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from ultralytics import YOLO


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy; u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0.0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", nargs="+", required=True)
    ap.add_argument("--data", default="data/vehicle_ov")
    ap.add_argument("--boxes", default="../vehicle_state_classifier/label_work/ov_det_1216/overturned_boxes.csv")
    ap.add_argument("--split", default="val", choices=["train", "val", "test"])
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()

    img_dir = Path(a.data) / "images" / a.split
    lbl_dir = Path(a.data) / "labels" / a.split
    ov = [r for r in csv.DictReader(open(a.boxes, encoding="utf-8")) if r["split"] == a.split]
    imgs = sorted(img_dir.glob("*.jpg"))
    print(f"{a.split}: 사진 {len(imgs)}장, 전복 박스 {len(ov)}개 (area {sum(r['origin'] == 'area' for r in ov)}개)")

    for w in a.weights:
        m = YOLO(w)
        det = {}
        for p in imgs:
            r = m.predict(str(p), imgsz=a.imgsz, conf=a.conf, device=a.device, verbose=False)[0]
            h, wd = r.orig_shape
            det[p.stem] = [[x1 / wd, y1 / h, x2 / wd, y2 / h] for x1, y1, x2, y2 in r.boxes.xyxy.tolist()]
        hit = [any(iou([float(r[k]) for k in ("x1", "y1", "x2", "y2")], d) >= a.iou for d in det.get(r["name"], [])) for r in ov]
        na = [h for h, r in zip(hit, ov) if r["origin"] != "area"]
        allv = alln = 0
        for p in imgs:
            lf = lbl_dir / f"{p.stem}.txt"
            for l in (lf.read_text().splitlines() if lf.exists() else []):
                if not l.strip(): continue
                _, x, y, bw, bh = map(float, l.split())
                g = [x - bw / 2, y - bh / 2, x + bw / 2, y + bh / 2]
                alln += 1; allv += any(iou(g, d) >= a.iou for d in det[p.stem])
        print(f"\n[{w}]")
        print(f"  전복 Recall        {sum(hit)}/{len(hit)} = {sum(hit) / max(1, len(hit)):.3f}")
        print(f"  전복 Recall (area 제외) {sum(na)}/{len(na)} = {sum(na) / max(1, len(na)):.3f}")
        print(f"  모든 차 Recall     {allv}/{alln} = {allv / max(1, alln):.3f}")
    print("\n주의: 전복 박스가 수십 개라 몇 개 차이는 우연일 수 있음. VisDrone val mAP가 떨어지지 않았는지도 학습 결과(results.csv)에서 같이 볼 것.")


if __name__ == "__main__":
    main()
