"""(11-24) 버린(drop) 크롭 다시 보기 1단계: 겹치는 것을 걸러 낸 뒤 크롭 모음 그림을 만든다.

대상: crops/todo_fill.csv(11-22~24 분류 목록) 중 지금 라벨이 drop인 크롭.
걸러 내기 (크롭 32x32 상관, 8가지 모습 = 0/90/180/270도 × 좌우 뒤집기):
  1. 이미 정상/파손/전복 라벨이 있는 크롭과 --thr 이상 → '이미 있음'으로 뺌
  2. 남은 drop 크롭끼리 --thr 이상 → 한 묶음, 대표 1개만 그림에 (회전 사본·연속 프레임)
Claude가 그림을 보고 쓸 만한 후보와 회전 방향을 고른다 → 2단계에서 재검수 폴더를 만든다.

    python drop_sheets.py
결과: crops/drop_review/index.csv (no, crop, members, n)   no = 그림에 적힌 번호
      crops/drop_review/sheet_00.jpg ... (한 장 60개)
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

CLASSES = ("normal", "damaged", "overturned")


def read_labels(path: Path):
    lab = {}
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["label"]:
                lab[r["crop"]] = r["label"]
            else:
                lab.pop(r["crop"], None)
    return lab


def load(p, flag=cv2.IMREAD_GRAYSCALE):
    data = np.fromfile(str(p), dtype=np.uint8)
    return cv2.imdecode(data, flag) if data.size else None


def vec(im):
    t = cv2.resize(np.ascontiguousarray(im), (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    t = ((t - t.mean()) / (t.std() + 1e-6)).flatten()
    return t / (np.linalg.norm(t) + 1e-6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--thr", type=float, default=0.85)
    ap.add_argument("--list", default="crops/todo_fill.csv")
    a = ap.parse_args()
    root = Path("crops")
    out = root / "drop_review"
    out.mkdir(exist_ok=True)
    lab = read_labels(root / "labels.csv")
    with open(a.list, encoding="utf-8-sig") as f:
        todo = [r["crop"] for r in csv.DictReader(f)]
    drops = [c for c in todo if lab.get(c) == "drop"]
    kept = sorted(c for c, l in lab.items() if l in CLASSES)
    print(f"다시 볼 drop 크롭 {len(drops)}개, 비교할 라벨 크롭 {len(kept)}개 읽는 중...")

    D, dn = [], []
    for c in drops:
        im = load(root / "images" / c)
        if im is None:
            continue
        vs = []
        for k in range(4):
            r = np.rot90(im, k)
            vs += [vec(r), vec(r[:, ::-1])]
        D.append(vs)
        dn.append(c)
    D = np.array(D, dtype=np.float32)            # (N, 8, 1024)
    K = []
    for c in kept:
        im = load(root / "images" / c)
        if im is not None:
            K.append(vec(im))
    K = np.array(K, dtype=np.float32)

    known = np.zeros(len(dn))
    for s in range(0, len(K), 2000):
        known = np.maximum(known, np.max(np.stack([K[s:s + 2000] @ D[:, t, :].T for t in range(8)]), axis=(0, 1)))
    alive = [i for i in range(len(dn)) if known[i] < a.thr]
    print(f"이미 라벨 있는 크롭과 같은 것 {len(dn) - len(alive)}개 뺌")

    A = D[alive]
    best = np.max(np.stack([A[:, 0, :] @ A[:, t, :].T for t in range(8)]), axis=0)
    np.fill_diagonal(best, -1)
    parent = list(range(len(alive)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for i, j in zip(*np.nonzero(best >= a.thr)):
        ri, rj = find(int(i)), find(int(j))
        if ri != rj:
            parent[rj] = ri
    groups = defaultdict(list)
    for i in range(len(alive)):
        groups[find(i)].append(dn[alive[i]])
    reps = sorted((sorted(m)[0], sorted(m)) for m in groups.values())
    with open(out / "index.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["no", "crop", "members", "n"])
        for k, (rep, mem) in enumerate(reps):
            w.writerow([k, rep, ";".join(mem), len(mem)])
    print(f"묶음 {len(reps)}개 → 대표만 그림으로")

    S, Cn, Rn = 160, 10, 6
    for s in range(0, len(reps), Cn * Rn):
        canvas = np.full((Rn * (S + 16), Cn * S, 3), 255, np.uint8)
        for k, (rep, mem) in enumerate(reps[s:s + Cn * Rn]):
            im = load(root / "images" / rep, cv2.IMREAD_COLOR)
            x, y = (k % Cn) * S, (k // Cn) * (S + 16)
            if im is not None:
                h, w_ = im.shape[:2]
                sc = S / max(h, w_)
                im = cv2.resize(im, (max(1, int(w_ * sc)), max(1, int(h * sc))),
                                interpolation=cv2.INTER_AREA if sc < 1 else cv2.INTER_LINEAR)
                canvas[y + 16:y + 16 + im.shape[0], x:x + im.shape[1]] = im
            tag = f"{s + k}" + (f" x{len(mem)}" if len(mem) > 1 else "")
            cv2.putText(canvas, tag, (x + 3, y + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 200), 1)
        cv2.imencode(".jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, 82])[1].tofile(str(out / f"sheet_{s // (Cn * Rn):02d}.jpg"))
    print(f"그림 {(len(reps) + Cn * Rn - 1) // (Cn * Rn)}장 → {out}")


if __name__ == "__main__":
    main()
