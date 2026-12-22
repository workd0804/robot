"""(11-24) 2단계 전: 후보 사진(flip_sheets/index.csv)을 '같은 장면'끼리 묶어 대표 사진만 보여 준다.

11-24 확인: AirSynDrone의 회전 사본은 180도뿐 아니라 90도 회전도 많고, 같은 장면이 여러 각도로 들어 있다.
그래서 사진을 32x32로 줄여 8가지 모습(0/90/180/270도 × 좌우 뒤집기)으로 비교한다.

- 후보끼리 상관이 --thr 이상이면 같은 묶음 (회전 사본·연속 프레임).
- 묶음 안의 사진이 이미 정상/파손/전복 라벨이 있는 사진(다른 출처 포함)과 같으면 그 묶음은 '이미 있음' → 건너뜀.
- 남은 묶음의 대표 사진만 그림으로 → Claude가 각 대표의 회전 방향(0/90/180/270)이나 '제외'를 정함.

    python flip_groups.py
결과: crops/flip_sheets/groups.csv (group, rep_no, members(no;no;...), n, known)
      crops/flip_sheets/rep_00.jpg ... (대표만, 번호 = index.csv의 no, 괄호 = 묶음 크기)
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


def load_gray(p):
    data = np.fromfile(str(p), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_GRAYSCALE) if data.size else None


def vec(im):
    t = cv2.resize(np.ascontiguousarray(im), (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    t = ((t - t.mean()) / (t.std() + 1e-6)).flatten()
    return t / (np.linalg.norm(t) + 1e-6)


def dihedral(im):
    out = []
    for k in range(4):
        r = np.rot90(im, k)
        out += [vec(r), vec(r[:, ::-1])]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--thr", type=float, default=0.85)
    a = ap.parse_args()
    root = Path("crops")
    fs = root / "flip_sheets"
    with open(fs / "index.csv", encoding="utf-8") as f:
        cand = [(int(r["no"]), r["image"]) for r in csv.DictReader(f)]
    lab = read_labels(root / "labels.csv")
    with open(root / "manifest.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    known_imgs = sorted({r["image"] for r in rows if lab.get(r["crop"]) in CLASSES})
    print(f"후보 {len(cand)}장, 이미 라벨 있는 사진 {len(known_imgs)}장 읽는 중...")

    C, ok = [], []
    for no, p in cand:
        im = load_gray(p)
        if im is not None:
            C.append(dihedral(im))
            ok.append((no, p))
    C = np.array(C, dtype=np.float32)           # (N, 8, 1024)
    K = []
    for p in known_imgs:
        im = load_gray(p)
        if im is not None:
            K.append(vec(im))
    K = np.array(K, dtype=np.float32)            # (M, 1024)

    base = C[:, 0, :]
    best = np.max(np.stack([base @ C[:, t, :].T for t in range(8)]), axis=0)
    np.fill_diagonal(best, -1)
    parent = list(range(len(ok)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for i, j in zip(*np.nonzero(best >= a.thr)):
        ri, rj = find(int(i)), find(int(j))
        if ri != rj:
            parent[rj] = ri
    known = np.max(np.stack([K @ C[:, t, :].T for t in range(8)]), axis=(0, 1)) if len(K) else np.zeros(len(ok))
    groups = defaultdict(list)
    for i in range(len(ok)):
        groups[find(i)].append(i)

    out_rows, reps = [], []
    for g, mem in sorted(groups.items(), key=lambda x: ok[min(x[1])][0]):
        is_known = bool(any(known[i] >= a.thr for i in mem))
        rep = min(mem, key=lambda i: ok[i][0])
        out_rows.append([len(out_rows), ok[rep][0], ";".join(str(ok[i][0]) for i in mem), len(mem), int(is_known)])
        if not is_known:
            reps.append((ok[rep][0], ok[rep][1], len(mem)))
    with open(fs / "groups.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["group", "rep_no", "members", "n", "known"])
        w.writerows(out_rows)
    n_known = sum(r[4] for r in out_rows)
    print(f"묶음 {len(out_rows)}개 (이미 데이터에 있는 장면 {n_known}개) → 대표 {len(reps)}장만 그림으로")

    S, Cn, Rn = 200, 8, 6
    for s in range(0, len(reps), Cn * Rn):
        canvas = np.full((Rn * (S + 18), Cn * S, 3), 255, np.uint8)
        for k, (no, p, n) in enumerate(reps[s:s + Cn * Rn]):
            data = np.fromfile(p, dtype=np.uint8)
            im = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
            x, y = (k % Cn) * S, (k // Cn) * (S + 18)
            if im is not None:
                h, w_ = im.shape[:2]
                sc = S / max(h, w_)
                im = cv2.resize(im, (max(1, int(w_ * sc)), max(1, int(h * sc))), interpolation=cv2.INTER_AREA)
                canvas[y + 18:y + 18 + im.shape[0], x:x + im.shape[1]] = im
            cv2.putText(canvas, f"{no} ({n})", (x + 3, y + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 200), 1)
        cv2.imencode(".jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tofile(str(fs / f"rep_{s // (Cn * Rn):02d}.jpg"))
    print(f"그림 {(len(reps) + Cn * Rn - 1) // (Cn * Rn)}장 → {fs}\\rep_*.jpg")


if __name__ == "__main__":
    main()
