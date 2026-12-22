"""1번(차량 탐지) + 2번(상태 분류)을 이어서 돌린다.

    python pipeline.py --det ..\\vehicle_detector\\runs\\vehicle\\visdrone_v1-2\\weights\\best.pt ^
                       --cls runs\\state\\state_v1\\weights\\best.pt --source 사고영상.mp4

출력 (runs/pipeline/<이름>/):
    결과가 그려진 이미지/영상
    detections.jsonl   프레임마다 {frame, vehicles:[{box, det_conf, probs, state}]}
                       → 사고 후보·형태 판정 규칙(구현 계획)이 이 파일/구조를 입력으로 쓴다.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
from ultralytics import YOLO

from common import DEFAULT_CONF, DEFAULT_MARGIN, DEFAULT_PAD, UNCERTAIN, crop_square, decide, pick_device, probs_by_name

COLORS = {"normal": (80, 200, 80), "damaged": (0, 160, 255), "overturned": (0, 0, 255), UNCERTAIN: (200, 200, 200)}
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def classify_frame(frame, det, cls, a, device):
    r = det.predict(frame, imgsz=a.det_imgsz, conf=a.det_conf, device=device, verbose=False)[0]
    boxes = r.boxes.xyxy.cpu().numpy() if r.boxes is not None else []
    confs = r.boxes.conf.cpu().numpy() if r.boxes is not None else []
    vehicles = []
    crops, keep = [], []
    for b, c in zip(boxes, confs):
        if max(b[2] - b[0], b[3] - b[1]) < a.min_size:
            vehicles.append(dict(box=[round(float(v), 1) for v in b], det_conf=round(float(c), 3),
                                 probs=None, state=UNCERTAIN, note="too_small"))
            continue
        crops.append(crop_square(frame, b, a.pad))
        keep.append((b, c))
    if crops:
        res = cls.predict(crops, imgsz=a.cls_imgsz, device=device, verbose=False)
        for (b, c), rr in zip(keep, res):
            p = probs_by_name(rr.probs, rr.names)
            vehicles.append(dict(box=[round(float(v), 1) for v in b], det_conf=round(float(c), 3),
                                 probs={k: round(v, 3) for k, v in p.items()},
                                 state=decide(p, a.conf, a.margin)))
    return vehicles


def draw(frame, vehicles):
    out = frame.copy()
    for v in vehicles:
        x1, y1, x2, y2 = map(int, v["box"])
        col = COLORS[v["state"]]
        cv2.rectangle(out, (x1, y1), (x2, y2), col, 2)
        txt = v["state"] if v["probs"] is None else f"{v['state']} {max(v['probs'].values()):.2f}"
        cv2.putText(out, txt, (x1, max(y1 - 4, 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--det", required=True, help="1번 모델 best.pt")
    ap.add_argument("--cls", required=True, help="2번 모델 best.pt")
    ap.add_argument("--source", required=True, help="이미지, 이미지 폴더, 또는 영상")
    ap.add_argument("--det-imgsz", type=int, default=960)
    ap.add_argument("--det-conf", type=float, default=0.25)
    ap.add_argument("--cls-imgsz", type=int, default=224)
    ap.add_argument("--pad", type=float, default=DEFAULT_PAD, help="make_crops.py와 같은 값이어야 함")
    ap.add_argument("--min-size", type=int, default=24, help="make_crops.py와 같은 값")
    ap.add_argument("--conf", type=float, default=DEFAULT_CONF)
    ap.add_argument("--margin", type=float, default=DEFAULT_MARGIN)
    ap.add_argument("--name", default="run")
    ap.add_argument("--device", default=None)
    a = ap.parse_args()

    device = a.device or pick_device()
    det, cls = YOLO(a.det), YOLO(a.cls)
    out = Path("runs/pipeline") / a.name
    out.mkdir(parents=True, exist_ok=True)
    src = Path(a.source)
    log = open(out / "detections.jsonl", "w", encoding="utf-8")

    if src.is_dir() or src.suffix.lower() in IMG_EXT:
        files = sorted(p for p in src.glob("*") if p.suffix.lower() in IMG_EXT) if src.is_dir() else [src]
        for i, p in enumerate(files):
            frame = cv2.imread(str(p))
            vs = classify_frame(frame, det, cls, a, device)
            log.write(json.dumps(dict(frame=i, file=p.name, vehicles=vs), ensure_ascii=False) + "\n")
            cv2.imwrite(str(out / p.name), draw(frame, vs))
    else:
        cap = cv2.VideoCapture(str(src))
        if not cap.isOpened():
            raise SystemExit(f"열 수 없음: {src}")
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        wr = None
        i = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            vs = classify_frame(frame, det, cls, a, device)
            log.write(json.dumps(dict(frame=i, vehicles=vs), ensure_ascii=False) + "\n")
            if wr is None:
                h, w = frame.shape[:2]
                wr = cv2.VideoWriter(str(out / (src.stem + "_result.mp4")), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
            wr.write(draw(frame, vs))
            i += 1
        cap.release()
        if wr:
            wr.release()
    log.close()
    print(f"저장: {out.resolve()}")


if __name__ == "__main__":
    main()
