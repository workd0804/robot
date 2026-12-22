"""3번 모델 평가 (문서 3.5).

    # 1) test 성능 (발표용 숫자. 한 번만 측정)
    python evaluate.py --weights runs/fire/dfire_v1/weights/best.pt
    # 2) 위에서 본 도로 장면(화재 없음)에서의 오탐률
    python evaluate.py --weights runs/fire/dfire_v1/weights/best.pt --negatives data/fire/aerial_negatives
    # 3) 이미지·영상에 결과 그리기
    python evaluate.py --weights runs/fire/dfire_v1/weights/best.pt --source <이미지 폴더 또는 영상>

2) 지표: 화재가 없는 이미지 중 fire/smoke가 하나라도 잡힌 이미지 비율 (확신도 기준값별).
   잡힌 이미지는 runs/fire_eval/<이름>/false_alarms_conf<값>/ 에 그려서 저장한다 → 빨간 차·흰 차·먼지 중 무엇인지 눈으로 확인.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from ultralytics import YOLO

from common import IMG_EXT, NAMES, pick_device


def eval_test(model, a, out: Path):
    r = model.val(data=a.data, split="test", imgsz=a.imgsz, batch=a.batch, device=a.device,
                  project=str(out.resolve()), name="test", exist_ok=True, plots=True, verbose=False)
    print("\n=== test (D-Fire) ===")
    print(f"{'class':8s}{'P':>8s}{'R':>8s}{'mAP50':>8s}{'mAP50-95':>10s}")
    rows = []
    for i, cls in enumerate(r.box.ap_class_index):
        p, rc, ap50, ap = r.box.class_result(i)
        rows.append([NAMES[int(cls)], p, rc, ap50, ap])
        print(f"{NAMES[int(cls)]:8s}{p:8.3f}{rc:8.3f}{ap50:8.3f}{ap:10.3f}")
    mp, mr, m50, m = r.box.mean_results()
    rows.append(["all", mp, mr, m50, m])
    print(f"{'all':8s}{mp:8.3f}{mr:8.3f}{m50:8.3f}{m:10.3f}")
    with open(out / "test_metrics.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([["class", "P", "R", "mAP50", "mAP50-95"], *rows])
    print("Recall이 가장 중요 (문서 0.5). 혼동 행렬·PR 곡선:", out / "test")


def eval_negatives(model, a, out: Path):
    files = sorted(p for p in Path(a.negatives).rglob("*") if p.suffix.lower() in IMG_EXT)
    if not files:
        raise SystemExit(f"{a.negatives} 에 이미지가 없음")
    confs = sorted(a.confs)
    hits = {c: {"any": [], "fire": 0, "smoke": 0} for c in confs}
    lo = confs[0]
    for i in range(0, len(files), a.batch):
        chunk = files[i:i + a.batch]
        for p, res in zip(chunk, model.predict([str(x) for x in chunk], imgsz=a.imgsz, conf=lo,
                                                  device=a.device, verbose=False)):
            cls = res.boxes.cls.cpu().numpy().astype(int)
            cf = res.boxes.conf.cpu().numpy()
            for c in confs:
                keep = cls[cf >= c]
                if len(keep):
                    hits[c]["any"].append((p, res))
                    hits[c]["fire"] += int((keep == 0).any())
                    hits[c]["smoke"] += int((keep == 1).any())
    n = len(files)
    print(f"\n=== 화재 없음 이미지 {n}장에서 오탐 ===")
    print(f"{'conf':>6s}{'오탐 이미지':>12s}{'비율':>8s}{'fire':>7s}{'smoke':>7s}")
    rows = []
    for c in confs:
        h = hits[c]
        rows.append([c, len(h["any"]), len(h["any"]) / n, h["fire"], h["smoke"]])
        print(f"{c:6.2f}{len(h['any']):12d}{len(h['any']) / n:8.3f}{h['fire']:7d}{h['smoke']:7d}")
        d = out / f"false_alarms_conf{c:.2f}"
        d.mkdir(parents=True, exist_ok=True)
        for p, res in h["any"][:a.max_save]:
            kept = res.new()
            kept.update(boxes=res.boxes.data[res.boxes.conf >= c])
            kept.save(filename=str(d / f"{p.stem}.jpg"))
    with open(out / "negatives_false_alarms.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([["conf", "false_alarm_images", "rate", "images_with_fire", "images_with_smoke"], *rows])
    print("오탐 그림:", out)


def draw(model, a, out: Path):
    model.predict(a.source, imgsz=a.imgsz, conf=a.conf, device=a.device, save=True,
                  project=str(out.resolve()), name="pred", exist_ok=True, verbose=False, stream=False)
    print("결과 그림:", out / "pred")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", default="data/fire/fire.yaml")
    ap.add_argument("--negatives", default=None, help="화재 없음 이미지 폴더 → 오탐률 측정")
    ap.add_argument("--source", default=None, help="그릴 이미지 폴더·영상")
    ap.add_argument("--confs", type=float, nargs="+", default=[0.25, 0.4, 0.5], help="오탐률을 볼 확신도 기준값들")
    ap.add_argument("--conf", type=float, default=0.25, help="--source 그릴 때 기준값")
    ap.add_argument("--max-save", type=int, default=100, help="기준값마다 저장할 오탐 그림 최대 장수")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    a.device = a.device or pick_device()

    w = Path(a.weights)
    run = w.parent.parent.name if w.parent.name == "weights" else w.stem
    out = Path("runs/fire_eval") / run
    out.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(w))

    if a.source:
        draw(model, a, out)
    elif a.negatives:
        eval_negatives(model, a, out)
    else:
        eval_test(model, a, out)


if __name__ == "__main__":
    main()
