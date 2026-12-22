"""(11-22) AirSynDrone 원본 사진 중 '다른 사진을 뒤집은 사본' 짝을 찾는다.

Roboflow 내보내기에 증강(위아래 뒤집기·180도 회전·좌우 뒤집기) 사본이 섞여 있는지 확인용.
각 사진을 32x32 흑백으로 줄인 뒤, 다른 사진의 뒤집은 모습과 픽셀 차이를 비교한다.

    python find_flipped.py
    python find_flipped.py --thr 12        # 기준을 느슨하게 (기본 8)

결과: crops/flip_pairs.csv
    image_a, image_b, how(vflip/rot180/hflip), diff, same_diff(그냥 비교한 차이)
    → diff가 작고 same_diff가 크면 "b는 a를 뒤집은 사본".
마지막에 짝을 찾은 사진 수와, 짝 없이 뒤집혀 보이는 사진은 따로 확인할 수 없다는 점을 출력한다.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np


def load_small(p: Path, size: int = 32):
    data = np.fromfile(str(p), dtype=np.uint8)
    im = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE) if data.size else None
    if im is None:
        return None
    im = cv2.resize(im, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32)
    return (im - im.mean()) / (im.std() + 1e-6) * 32  # 밝기·대비 차이 무시


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="crops/manifest.csv")
    ap.add_argument("--src", default="AirSynDrone_v10i_yolov8")
    ap.add_argument("--thr", type=float, default=8.0, help="평균 픽셀 차이 기준 (작을수록 엄격)")
    ap.add_argument("--out", default="crops/flip_pairs.csv")
    a = ap.parse_args()

    with open(a.manifest, encoding="utf-8") as f:
        images = sorted({r["image"] for r in csv.DictReader(f) if r["src"] == a.src})
    print(f"사진 {len(images)}장 읽는 중...")
    names, arr = [], []
    for p in images:
        s = load_small(Path(p))
        if s is not None:
            names.append(p)
            arr.append(s)
    X = np.stack(arr)                      # (N, 32, 32)
    flat = X.reshape(len(X), -1)
    ops = {"vflip": lambda x: x[:, ::-1, :], "rot180": lambda x: x[:, ::-1, ::-1], "hflip": lambda x: x[:, :, ::-1]}

    rows = []
    for how, op in ops.items():
        F = op(X).reshape(len(X), -1)
        for i in range(len(X)):
            d = np.abs(flat - F[i]).mean(axis=1)   # 사진 i를 뒤집은 것 vs 모든 사진
            d[i] = np.inf
            j = int(d.argmin())
            if d[j] < a.thr and i < j:
                same = float(np.abs(flat[i] - flat[j]).mean())
                rows.append([names[i], names[j], how, round(float(d[j]), 2), round(same, 2)])
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["image_a", "image_b", "how", "diff", "same_diff"])
        w.writerows(rows)
    paired = {r[0] for r in rows} | {r[1] for r in rows}
    print(f"뒤집힌 짝 {len(rows)}쌍 (사진 {len(paired)}장) → {a.out}")
    print(f"  종류별: " + ", ".join(f"{h} {sum(r[2] == h for r in rows)}" for h in ops))
    print("참고: 짝이 없는 뒤집힌 사진(원본이 데이터에 없는 것)은 이 방법으로 찾을 수 없음.")


if __name__ == "__main__":
    main()
