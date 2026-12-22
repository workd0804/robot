"""2번 모델 해상도 시험: 크롭을 '차 긴 변 L픽셀'로 줄였다가 원래 크기로 되돌려 판정이 어떻게 바뀌는지 본다.

    python eval_lowres.py --weights ..\\share_vision\\models\\2_state\\state_v3_notoy_s2.pt --data data\\vehicle_state_v3_notoy --splits val test

- 원래 차 크기(S)는 crops\\manifest.csv의 박스 긴 변. S가 L보다 작은 크롭은 그 L에서 제외 (짝 비교)
- risk = 파손 + 전복 확률. auto_normal ≤ 0.06, auto_danger ≥ 0.78 (vision_config의 state 기준값)
- 12-16 Claude 작업 공간에서 처음 실행 (결과는 claude/모델별_문제점_정리_1216.md)
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", default="data/vehicle_state_v3_notoy")
    ap.add_argument("--manifest", default="crops/manifest.csv")
    ap.add_argument("--splits", nargs="+", default=["val"])
    ap.add_argument("--classes", nargs="+", default=["overturned", "damaged"])
    ap.add_argument("--sizes", nargs="+", type=int, default=[160, 128, 96, 64, 48, 32])
    ap.add_argument("--normal-max", type=float, default=0.06)
    ap.add_argument("--danger-min", type=float, default=0.78)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()

    man = {r["crop"]: r for r in csv.DictReader(open(a.manifest, encoding="utf-8"))}
    m = YOLO(a.weights)
    names = m.names

    def probs(img):
        p = m.predict(img, verbose=False, device=a.device)[0].probs.data.tolist()
        return {names[i]: p[i] for i in range(len(p))}

    for cls in a.classes:
        files = [f for sp in a.splits for f in sorted((Path(a.data) / sp / cls).glob("*.jpg"))]
        data = []
        for f in files:
            r = man.get(f.name)
            if not r:
                continue
            S = max(float(r["x2"]) - float(r["x1"]), float(r["y2"]) - float(r["y1"]))
            im = cv2.imread(str(f)); h, w = im.shape[:2]
            res = {None: probs(im)}
            for L in a.sizes:
                if L >= S:
                    continue
                s = L / S
                small = cv2.resize(im, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
                res[L] = probs(cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR))
            data.append(res)
        print(f"\n== {cls} ({len(data)}개, {'/'.join(a.splits)})")
        print("   L    n | 정답 확률 (원본→축소) | auto_normal % | auto_danger % | 1등 정답 %")
        for L in a.sizes:
            d = [x for x in data if L in x]
            if not d:
                continue
            t0 = np.array([x[None][cls] for x in d]); t1 = np.array([x[L][cls] for x in d])
            r0 = np.array([x[None]["damaged"] + x[None]["overturned"] for x in d])
            r1 = np.array([x[L]["damaged"] + x[L]["overturned"] for x in d])
            c0 = np.mean([max(x[None], key=x[None].get) == cls for x in d]) * 100
            c1 = np.mean([max(x[L], key=x[L].get) == cls for x in d]) * 100
            print(f"{L:4d} {len(d):4d} | {t0.mean():.2f} → {t1.mean():.2f} | "
                  f"{(r0 <= a.normal_max).mean()*100:3.0f} → {(r1 <= a.normal_max).mean()*100:3.0f} | "
                  f"{(r0 >= a.danger_min).mean()*100:3.0f} → {(r1 >= a.danger_min).mean()*100:3.0f} | {c0:3.0f} → {c1:3.0f}")


if __name__ == "__main__":
    main()
