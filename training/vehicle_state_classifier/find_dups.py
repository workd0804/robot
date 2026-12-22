"""(11-24) 데이터셋 안에서 '거의 같은 크롭'을 찾는다 (출처가 달라도, 뒤집혀 있어도).

AIDER 사진이 AirSynDrone에도 들어 있는 것을 11-24에 확인함 (예: AIDER 00041_00 = AirSynDrone 01614_00).
이런 크롭이 train과 val/test로 갈라져 있으면 누수, 같은 장면인데 라벨이 다르면 라벨 충돌.

방법: 크롭을 32x32 흑백으로 줄이고 평균 0·표준편차 1로 맞춘 뒤 상관계수 비교.
      원본·위아래·180도·좌우 뒤집기 중 가장 높은 값을 씀.
      (11-24 보정: 알려진 중복 쌍 0.89·0.99, 서로 다른 크롭 99.9%가 0.94 미만 → 기본 기준 0.85, 그림으로 확인 필요)

    python find_dups.py                                   # data/vehicle_state_v3_toy, v3_notoy
    python find_dups.py --data data/vehicle_state_v3_toy --thr 0.8

결과
    crops/dup_pairs.csv : crop_a, split_a, label_a, crop_b, split_b, label_b, corr, how, kind
        kind = leak(분할이 다름) / conflict(같은 분할, 라벨 다름) / same(같은 분할·같은 라벨)
    crops/dup_pairs.jpg : leak·conflict 쌍을 나란히 붙인 그림 (상위 60쌍) → Claude에게 보여 줄 것
    crops/dup_exclude.csv : 누수 쌍마다 뺄 크롭 1개 (train 쪽, val-test 사이면 test 쪽) — (11-24) 기존 목록에 합침
                            → build_dataset.py --exclude-crops 로 사용
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

SPLITS = ("train", "val", "test")


def feat(im):
    s = cv2.resize(im, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    v = ((s - s.mean()) / (s.std() + 1e-6)).flatten()
    return v / (np.linalg.norm(v) + 1e-6)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", nargs="+", default=["data/vehicle_state_v3_toy", "data/vehicle_state_v3_notoy"])
    ap.add_argument("--thr", type=float, default=0.85)
    ap.add_argument("--out", default="crops/dup_pairs.csv")
    a = ap.parse_args()

    items = {}  # crop name -> (path, split, label)
    for d in a.data:
        for s in SPLITS:
            for p in sorted((Path(d) / s).glob("*/*.jpg")):
                if p.name in items and items[p.name][1] != s:
                    print(f"[주의] {p.name}: 데이터셋마다 분할이 다름 ({items[p.name][1]} / {s})")
                items.setdefault(p.name, (p, s, p.parent.name))
    names = sorted(items)
    print(f"크롭 {len(names)}개 읽는 중...")
    F, ok = [], []
    for n in names:
        data = np.fromfile(str(items[n][0]), dtype=np.uint8)
        im = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE) if data.size else None
        if im is None:
            continue
        F.append([feat(im), feat(im[::-1, :]), feat(im[::-1, ::-1]), feat(im[:, ::-1])])
        ok.append(n)
    F = np.array(F, dtype=np.float32)          # (N, 4, 1024)
    base = F[:, 0, :]
    best = np.full((len(ok), len(ok)), -1.0, dtype=np.float32)
    how = np.zeros((len(ok), len(ok)), dtype=np.int8)
    for k in range(4):
        c = base @ F[:, k, :].T                # c[i, j] = 원본 i vs 변형 j
        upd = c > best
        best[upd] = c[upd]
        how[upd] = k
    hows = ["orig", "vflip", "rot180", "hflip"]
    iu = np.triu_indices(len(ok), 1)
    sel = best[iu] >= a.thr
    rows = []
    for i, j in zip(iu[0][sel], iu[1][sel]):
        na, nb = ok[i], ok[j]
        if na.rsplit("_", 1)[0] == nb.rsplit("_", 1)[0]:
            continue  # 같은 원본 사진의 다른 크롭은 이미 같은 분할 (겹친 박스) → 제외
        _, sa, la = items[na]
        _, sb, lb = items[nb]
        kind = "leak" if sa != sb else ("conflict" if la != lb else "same")
        rows.append([na, sa, la, nb, sb, lb, round(float(best[i, j]), 3), hows[how[i, j]], kind])
    rows.sort(key=lambda r: ({"leak": 0, "conflict": 1, "same": 2}[r[8]], -r[6]))
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["crop_a", "split_a", "label_a", "crop_b", "split_b", "label_b", "corr", "how", "kind"])
        w.writerows(rows)
    order = {"train": 0, "test": 1, "val": 2}  # 먼저 나오는 쪽을 뺌
    ex = sorted({(r[0] if order[r[1]] < order[r[4]] else r[3]) for r in rows if r[8] == "leak"})
    ex_path = Path(a.out).with_name("dup_exclude.csv")
    # (11-24) 덮어쓰지 않고 기존 목록에 합침 — 이미 뺀 크롭은 폴더에 없어서 다시 안 잡히므로
    old = []
    if ex_path.exists():
        with open(ex_path, encoding="utf-8-sig") as f:
            old = [r["crop"] for r in csv.DictReader(f)]
    added = [c for c in ex if c not in set(old)]
    with open(ex_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["crop"])
        w.writerows([[c] for c in old + added])
    print(f"누수로 뺄 크롭: 새로 {len(added)}개 추가 (기존 {len(old)}개 + 새 {len(added)}개 = {len(old) + len(added)}개) → {ex_path}")
    if added:
        print("  → 새로 추가된 게 있으니 build_dataset.py를 다시 실행할 것")
    from collections import Counter
    print(f"기준 {a.thr} 이상 쌍 {len(rows)}개: {dict(Counter(r[8] for r in rows))} → {a.out}")

    show = [r for r in rows if r[8] != "same"][:60]
    if show:
        S = 160
        tiles = []
        for r in show:
            pair = []
            for n in (r[0], r[3]):
                data = np.fromfile(str(items[n][0]), dtype=np.uint8)
                im = cv2.imdecode(data, cv2.IMREAD_COLOR)
                h, w_ = im.shape[:2]
                s = S / max(h, w_)
                im = cv2.resize(im, (max(1, int(w_ * s)), max(1, int(h * s))))
                t = np.full((S, S, 3), 60, np.uint8)
                t[:im.shape[0], :im.shape[1]] = im
                pair.append(t)
            bar = np.full((34, 2 * S, 3), 255, np.uint8)
            cv2.putText(bar, f"{r[0][:24]} {r[1]}/{r[2][:4]}", (2, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 0), 1)
            cv2.putText(bar, f"{r[3][:24]} {r[4]}/{r[5][:4]} {r[6]} {r[7]} {r[8]}", (2, 29),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 200), 1)
            tiles.append(np.vstack([bar, np.hstack(pair)]))
        cols = 4
        while len(tiles) % cols:
            tiles.append(np.full_like(tiles[0], 255))
        grid = np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])
        out_img = Path(a.out).with_suffix(".jpg")
        cv2.imencode(".jpg", grid)[1].tofile(str(out_img))
        print(f"그림: {out_img} (leak·conflict 상위 {len(show)}쌍)")


if __name__ == "__main__":
    main()
