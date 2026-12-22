"""(11-24) v3 분할 파일 만들기: v2 분할은 그대로, 새로 분류한 사진만 장면 단위로 나눈다.

규칙
1. v2 데이터셋(data/vehicle_state)에 크롭이 들어 있던 사진은 v2 때 분할 그대로.
2. 새 사진은 v2 사진과 함께 "장면"으로 묶는다. 그림 지문(dHash)이 가까우면 같은 장면.
   원본뿐 아니라 위아래 뒤집기·180도 회전·좌우 뒤집기 사본도 같은 장면으로 본다 (증강 사본 누수 방지).
   - 같은 장면에 v2 사진이 있으면 그 분할을 따른다 (v2 분할이 둘 이상 섞인 장면의 새 사진은 뺌).
   - v2 사진이 없는 새 장면 중 사람 라벨이 있는 장면만 train/val/test로 나눈다 (클래스별 비율 맞춤).
     자동 정상만 있는 장면은 train으로 (검수 안 된 라벨이 평가 세트에 들어가지 않게).
3. 장난감 (AirSynDrone 사진 번호 00326~00925):
   - split_v3_toy.csv  : 그대로 둠
   - split_v3_notoy.csv: train의 장난감 사진만 excluded (val/test는 두 파일이 같음 → 같은 기준으로 평가)
4. --check-dir 폴더(예: tad30) 사진과 지문이 가까운 사진이 있으면 알려준다 (시험 사진과 겹치는지 확인).

    python make_split_v3.py
    python make_split_v3.py --check-dir ..\\accident_zone\\test_images\\tad30

결과: crops/split_v3_toy.csv, crops/split_v3_notoy.csv (image,split) → build_dataset.py --split-file 로 사용

(11-24 v2) 추가
- --keep crops/split_v3_toy.csv : 이 파일에 이미 분할이 정해진 사진은 그대로 둔다 (중간 점검 때 val/test 유지).
  새로 분류한 사진만 나눈다. 결과 파일을 덮어쓰기 전에 --keep 파일을 복사해 두는 것을 권장.
- --crop-thr 0.85 : 크롭끼리 32x32 상관(원본+뒤집기 3종)이 이 값 이상이면 두 사진을 같은 장면으로 묶는다
  (AIDER 연속 프레임·출처가 다른 같은 사진은 사진 전체 dHash로 안 묶이는 경우가 있었음). 0이면 끔.
    python make_split_v3.py --keep crops/split_v3_keep_1124.csv --check-dir ..\\accident_zone\\test_images\\tad30
"""
from __future__ import annotations

import argparse
import csv
import random
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

SPLITS = ("train", "val", "test")
CLASSES = ("normal", "damaged", "overturned")
TOY_SRC = "AirSynDrone_v10i_yolov8"
TOY_RANGE = (326, 925)


def read_labels(path: Path):
    lab = {}
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["label"]:
                lab[r["crop"]] = (r["label"], r["by"])
            else:
                lab.pop(r["crop"], None)
    return lab


def is_toy(row) -> bool:
    if row["src"] != TOY_SRC:
        return False
    i = int(row["crop"].split("__")[1][:5])
    return TOY_RANGE[0] <= i <= TOY_RANGE[1]


def dhash_variants(p: Path):
    """원본·위아래·180도·좌우 뒤집기의 64비트 dHash. 못 읽으면 None."""
    data = np.fromfile(str(p), dtype=np.uint8)
    im = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE) if data.size else None
    if im is None:
        return None
    out = []
    for v in (im, im[::-1, :], im[::-1, ::-1], im[:, ::-1]):
        s = cv2.resize(np.ascontiguousarray(v), (9, 8), interpolation=cv2.INTER_AREA)
        bits = (s[:, 1:] > s[:, :-1]).flatten()
        out.append(int(np.packbits(bits).view(">u8")[0]))
    return out


def hamming(a: np.ndarray, b: int) -> np.ndarray:
    x = np.bitwise_xor(a, np.uint64(b))
    return np.unpackbits(x.view(np.uint8).reshape(-1, 8), axis=1).sum(1)


def split_groups(group_counts, ratios, seed):
    """build_dataset.py의 split_groups와 같은 방식 (희귀 클래스 장면부터, 클래스별 부족분)."""
    rng = random.Random(seed)
    groups = list(group_counts)
    rng.shuffle(groups)
    rarity = {c: i for i, c in enumerate(("overturned", "damaged", "normal"))}
    groups.sort(key=lambda g: (min((rarity[c] for c, n in group_counts[g].items() if n > 0), default=9),
                               -sum(group_counts[g].values())))
    tot = Counter()
    for g in groups:
        tot.update(group_counts[g])
    have = {s: Counter() for s in SPLITS}
    assign = {}
    for g in groups:
        gc = group_counts[g]

        def deficit(s):
            r = ratios[SPLITS.index(s)]
            return sum(n * (r - have[s][c] / tot[c]) / max(r, 1e-9) for c, n in gc.items() if tot[c])
        s = max(SPLITS, key=deficit)
        assign[g] = s
        have[s].update(gc)
    return assign


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="crops")
    ap.add_argument("--v2-data", default="data/vehicle_state")
    ap.add_argument("--sim-dist", type=int, default=10)
    ap.add_argument("--ratios", default="0.8,0.1,0.1")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--check-dir", default=None, help="겹치는지 볼 시험 사진 폴더 (예: tad30)")
    ap.add_argument("--keep", default=None, help="(v2) 이미 정한 분할 파일 (image,split). 여기 있는 사진은 분할 유지")
    ap.add_argument("--crop-thr", type=float, default=0.85, help="(v2) 크롭 상관 기준으로 장면 묶기 (0=끔)")
    a = ap.parse_args()
    root = Path(a.root)
    ratios = [float(t) for t in a.ratios.split(",")]

    with open(root / "manifest.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    by_crop = {r["crop"]: r for r in rows}
    labels = read_labels(root / "labels.csv")

    # 1. v2 분할 (data/vehicle_state 폴더에 든 크롭 → 사진)
    v2 = {}
    conflict_v2 = set()
    for s in SPLITS:
        for p in (Path(a.v2_data) / s).rglob("*.jpg"):
            r = by_crop.get(p.name)
            if r is None:
                continue
            img = r["image"]
            if img in v2 and v2[img] != s:
                conflict_v2.add(img)
            v2[img] = s
    print(f"v2 분할에서 읽은 사진 {len(v2)}장" + (f" (분할이 섞인 사진 {len(conflict_v2)}장)" if conflict_v2 else ""))
    if a.keep:
        with open(a.keep, encoding="utf-8") as f:
            kept = {r["image"]: r["split"] for r in csv.DictReader(f) if r["split"] in SPLITS}
        diff = sum(1 for p, s_ in kept.items() if p in v2 and v2[p] != s_)
        for p, s_ in kept.items():
            v2.setdefault(p, s_)
        print(f"--keep {a.keep}: 분할 유지 사진 {len(kept)}장" + (f" (v2와 다른 {diff}장은 v2를 따름)" if diff else ""))

    # 2. 쓸 사진 = 정상/파손/전복 라벨 크롭이 있는 사진
    img_rows = defaultdict(list)
    for r in rows:
        lab = labels.get(r["crop"])
        if lab and lab[0] in CLASSES:
            img_rows[r["image"]].append((r, lab))
    imgs = sorted(set(img_rows) | set(v2))
    print(f"라벨 있는 사진 {len(img_rows)}장, 지문 계산 중...")
    hashes, ok_imgs, unread = [], [], []
    for p in imgs:
        h = dhash_variants(Path(p))
        if h is None:
            unread.append(p)
            continue
        hashes.append(h)
        ok_imgs.append(p)
    if unread:
        print(f"[주의] 읽지 못한 사진 {len(unread)}장 (v2 분할은 유지, 새 사진은 뺌)")
    H = np.array(hashes, dtype=np.uint64)  # (N, 4)
    orig = H[:, 0].copy()

    # 3. 장면 묶기 (union-find): 사진 j의 원본 vs 사진 i의 4가지 모습
    parent = list(range(len(ok_imgs)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for i in range(len(ok_imgs)):
        d = np.min(np.stack([hamming(orig, int(H[i, k])) for k in range(4)]), axis=0)
        d[: i + 1] = 99
        for j in np.nonzero(d <= a.sim_dist)[0]:
            ri, rj = find(i), find(int(j))
            if ri != rj:
                parent[rj] = ri
    if a.crop_thr > 0:
        idx = {p: i for i, p in enumerate(ok_imgs)}
        cnames, cimg, feats = [], [], []
        for p in ok_imgs:
            for r, _ in img_rows.get(p, []):
                data = np.fromfile(str(root / "images" / r["crop"]), dtype=np.uint8)
                im = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE) if data.size else None
                if im is None:
                    continue
                vs = []
                for v in (im, im[::-1, :], im[::-1, ::-1], im[:, ::-1]):
                    t = cv2.resize(np.ascontiguousarray(v), (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
                    t = ((t - t.mean()) / (t.std() + 1e-6)).flatten()
                    vs.append(t / (np.linalg.norm(t) + 1e-6))
                feats.append(vs)
                cimg.append(idx[p])
        Fc = np.array(feats, dtype=np.float32)   # (M, 4, 1024)
        cimg = np.array(cimg)
        base = Fc[:, 0, :]
        n_union = 0
        for s0 in range(0, len(base), 1000):
            blk = base[s0:s0 + 1000]
            best = np.max(np.stack([blk @ Fc[:, k, :].T for k in range(4)]), axis=0)
            ii, jj = np.nonzero(best >= a.crop_thr)
            for i_, j_ in zip(ii + s0, jj):
                pi, pj = int(cimg[i_]), int(cimg[j_])
                if pi != pj:
                    ri, rj = find(pi), find(pj)
                    if ri != rj:
                        parent[rj] = ri
                        n_union += 1
        print(f"크롭 상관 {a.crop_thr} 이상으로 추가로 묶인 장면 {n_union}건 (크롭 {len(base)}개 비교)")
    gid = {p: find(i) for i, p in enumerate(ok_imgs)}
    members = defaultdict(list)
    for p, g in gid.items():
        members[g].append(p)

    # 4. 분할 정하기
    split = {}
    new_counts, auto_only, mixed_excluded = defaultdict(Counter), [], 0
    for g, ps in members.items():
        v2s = {v2[p] for p in ps if p in v2}
        for p in ps:
            if p in v2:
                split[p] = v2[p]
        new_ps = [p for p in ps if p not in v2]
        if not new_ps:
            continue
        if len(v2s) == 1:
            for p in new_ps:
                split[p] = next(iter(v2s))
        elif len(v2s) > 1:
            for p in new_ps:
                split[p] = "excluded"
            mixed_excluded += len(new_ps)
        else:
            human = any(lab[1] == "human" for p in new_ps for _, lab in img_rows.get(p, []))
            if not human:
                auto_only.extend(new_ps)
                continue
            for p in new_ps:
                for _, lab in img_rows.get(p, []):
                    new_counts[g][lab[0]] += 1
    for p in auto_only:
        split[p] = "train"
    assign = split_groups(new_counts, ratios, a.seed)
    for g, s in assign.items():
        for p in members[g]:
            if p not in v2:
                split[p] = s
    for p in unread:
        if p in v2:
            split[p] = v2[p]

    # 5. 장난감 사진
    toy_img = {r["image"] for r in rows if is_toy(r)}

    def write(path, drop_train_toys):
        n = Counter()
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["image", "split"])
            for p in sorted(split):
                s = split[p]
                if drop_train_toys and s == "train" and p in toy_img:
                    s = "excluded"
                w.writerow([p, s])
                n[s] += 1
        return n
    n_toy = write(root / "split_v3_toy.csv", False)
    n_notoy = write(root / "split_v3_notoy.csv", True)

    # 6. 요약 (라벨 크롭 수, 자동 정상 거르기·정상 상한 적용 전)
    def table(drop_train_toys):
        c = defaultdict(Counter)
        for p, s in split.items():
            if drop_train_toys and s == "train" and p in toy_img:
                continue
            for r, lab in img_rows.get(p, []):
                c[s][lab[0]] += 1
        return c
    for name, drop in (("장난감 포함", False), ("장난감 제외", True)):
        c = table(drop)
        print(f"\n[{name}] 라벨 크롭 수 (build_dataset.py의 자동 정상 거르기·정상 상한 적용 전)")
        print(f"{'':<10}" + "".join(f"{k:>12}" for k in CLASSES))
        for s in SPLITS:
            print(f"{s:<10}" + "".join(f"{c[s][k]:>12}" for k in CLASSES))
    new_imgs = [p for p in split if p not in v2]
    print(f"\n새 사진 {len(new_imgs)}장: " + ", ".join(f"{s} {sum(split[p] == s for p in new_imgs)}" for s in SPLITS)
          + f" / 자동 정상만 있어 train으로 {len(auto_only)} / v2 분할이 섞인 장면이라 뺌 {mixed_excluded}")
    print(f"파일: {root / 'split_v3_toy.csv'} {dict(n_toy)}")
    print(f"      {root / 'split_v3_notoy.csv'} {dict(n_notoy)}")

    # 7. 시험 사진과 겹치는지
    if a.check_dir:
        tests = [p for p in Path(a.check_dir).rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png")]
        hits = []
        for t in tests:
            h = dhash_variants(t)
            if h is None:
                continue
            d = np.min(np.stack([hamming(orig, x) for x in h]), axis=0)
            for j in np.nonzero(d <= a.sim_dist)[0]:
                hits.append((t.name, ok_imgs[int(j)], int(d[j]), split.get(ok_imgs[int(j)], "")))
        print(f"\n시험 사진 {len(tests)}장과 지문이 가까운 학습 데이터 사진: {len(hits)}건")
        for h in hits[:30]:
            print(f"  {h[0]}  ~  {h[1]}  (차이 {h[2]}, {h[3]})")
        if hits:
            with open(root / "split_v3_overlap.csv", "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["test_image", "data_image", "dist", "split"])
                w.writerows(hits)
            print(f"  전체 목록: {root / 'split_v3_overlap.csv'}  → 결과를 Claude에게 보여 줄 것")


if __name__ == "__main__":
    main()
