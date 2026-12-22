"""4단계: 분류가 끝난 크롭으로 train/val/test 폴더를 만든다 (train.py가 읽는 구조).

- 같은 원본 사진에서 나온 크롭은 반드시 같은 분할로 (안 그러면 같은 장면을 외워서 점수가 부풀려짐)
- 원본 사진끼리 그림 지문(dHash) 차이가 --sim-dist 이하면 같은 장면으로 묶음 (연속 프레임, 살짝 다른 사본)
- 파손·전복이 각 분할에 비율대로 들어가도록 나눔
- train의 정상은 위험 차량 수의 --max-normal-ratio 배까지만 (정상만 잔뜩 있으면 정상으로 찍는 모델이 됨)

    python build_dataset.py --clear
    python train.py
    python evaluate.py --split val --sweep

2차 재학습 실험 (11-13): 분할을 파일로 고정하고, train에서만 다른 라벨 파일을 쓸 수 있다.
    python build_dataset.py --clear --max-normal-ratio 1.5 --split-file crops/split_v4.csv --out data/vehicle_state_B
    python build_dataset.py --clear --max-normal-ratio 1.5 --split-file crops/split_v4.csv \
        --train-labels crops/labels_claude.csv --out data/vehicle_state_A
"""
from __future__ import annotations

import argparse
import csv
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from common import CLASSES, DANGER
from make_crops import SPLITS
from sort_crops import read_labels


def group_images(img_hash: dict[str, int], max_dist: int) -> dict[str, str]:
    """원본 사진 → 장면 id. 지문이 가까운 사진끼리 union-find로 묶는다."""
    imgs = sorted(img_hash)
    parent = list(range(len(imgs)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    if max_dist > 0 and len(imgs) > 1:
        h = np.array([img_hash[p] for p in imgs], dtype=np.uint64)
        for i in range(len(imgs) - 1):
            x = np.bitwise_xor(h[i + 1:], h[i])
            d = np.unpackbits(x.view(np.uint8).reshape(-1, 8), axis=1).sum(1)
            for j in np.nonzero(d <= max_dist)[0]:
                ri, rj = find(i), find(i + 1 + int(j))
                if ri != rj:
                    parent[rj] = ri
    return {p: f"g{find(i)}" for i, p in enumerate(imgs)}


def split_groups(group_counts: dict[str, Counter], ratios, seed):
    """장면 묶음을 train/val/test로 나눈다. 클래스마다 따로 비율을 맞춘다.

    (2026-11-12 수정) 예전 방식은 모든 클래스의 부족분을 더해서 비교했다. 그러면 train이 정상을 아직 못 받은
    상태에서 '총 부족분'이 커 보여 위험 장면을 80%보다 훨씬 많이 가져가고, 정상은 val/test로 몰렸다
    (실제로 val 파손 21개 vs train 358개). 이제는 그 장면에 들어 있는 클래스의 부족분만, 장면의 개수만큼 본다.
    """
    rng = random.Random(seed)
    groups = list(group_counts)
    rng.shuffle(groups)  # 동점일 때 순서를 seed로 고정
    # 희귀 클래스가 든 장면부터 (전복 > 파손 > 정상), 큰 장면부터
    rarity = {c: i for i, c in enumerate(("overturned", "damaged", "normal"))}
    groups.sort(key=lambda g: (min((rarity[c] for c, n in group_counts[g].items() if n > 0), default=9), -sum(group_counts[g].values())))
    tot = Counter()
    for g in groups:
        tot.update(group_counts[g])
    have = {s: Counter() for s in SPLITS}
    assign = {}
    for g in groups:
        gc = group_counts[g]

        def deficit(s):
            r = ratios[SPLITS.index(s)]
            return sum(n * (r - have[s][c] / tot[c]) / max(r, 1e-9) for c, n in gc.items())
        s = max(SPLITS, key=deficit)
        assign[g] = s
        have[s].update(gc)
    return assign


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="crops")
    ap.add_argument("--out", default="data/vehicle_state")
    ap.add_argument("--ratios", default="0.8,0.1,0.1", help="train,val,test")
    ap.add_argument("--sim-dist", type=int, default=10)
    ap.add_argument("--max-normal-ratio", type=float, default=4.0, help="train 정상 ≤ 위험 × 이 값 (0=제한 없음)")
    ap.add_argument("--exclude-src", nargs="*", default=[], help="빼고 만들 출처 (실험용)")
    ap.add_argument("--auto", choices=["all", "none", "filter"], default="filter",
                    help="자동 정상 크롭: all=전부, none=안 씀, filter=아래 조건을 넘는 것만 (사람이 다시 본 것은 항상 사람 라벨)")
    ap.add_argument("--auto-origins", nargs="*", default=["given"],
                    help="filter일 때 출처 종류 조건: 여기 든 것(given=데이터셋 원래 박스)은 conf·크기와 상관없이 통과")
    ap.add_argument("--auto-min-conf", type=float, default=0.5, help="filter일 때 탐지 박스 확신도 하한")
    ap.add_argument("--auto-min-size", type=int, default=64, help="filter일 때 박스 긴 변 하한 (px)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--clear", action="store_true", help="--out 폴더를 지우고 새로 만듦")
    ap.add_argument("--split-file", default=None,
                    help="원본 사진별 분할을 고정 (image,split CSV, make_split_file.py가 만듦). 여기 없는 사진의 크롭은 뺌")
    ap.add_argument("--train-labels", default=None,
                    help="train 분할의 크롭은 이 파일의 라벨을 우선 사용 (val/test는 항상 labels.csv). --split-file 필요")
    ap.add_argument("--train-labels-sure-only", action="store_true",
                    help="--train-labels에서 unsure=1인 줄은 쓰지 않음 (Claude 라벨 중 확신한 것만)")
    ap.add_argument("--exclude-crops", default=None,
                    help="(11-24) 이 CSV의 crop 열에 있는 크롭은 뺌 (find_dups.py의 dup_exclude.csv)")
    a = ap.parse_args()
    if a.train_labels and not a.split_file:
        raise SystemExit("--train-labels는 --split-file과 함께 써야 함 (분할이 라벨에 따라 바뀌지 않게)")

    root, out = Path(a.root), Path(a.out)
    ratios = [float(t) for t in a.ratios.split(",")]
    with open(root / "manifest.csv", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["src"] not in a.exclude_src]
    if a.exclude_crops:
        with open(a.exclude_crops, encoding="utf-8") as f:
            ex = {r["crop"] for r in csv.DictReader(f)}
        n0 = len(rows)
        rows = [r for r in rows if r["crop"] not in ex]
        print(f"중복 제외 목록 {a.exclude_crops}: {n0 - len(rows)}개 뺌")
    labels = read_labels(root / "labels.csv")

    def auto_ok(r):
        if a.auto == "all":
            return True
        if a.auto == "none":
            return False
        if r["origin"] in a.auto_origins:
            return True
        side = max(float(r["x2"]) - float(r["x1"]), float(r["y2"]) - float(r["y1"]))
        return bool(r["det_conf"]) and float(r["det_conf"]) >= a.auto_min_conf and side >= a.auto_min_size

    fixed, tlab = None, {}
    if a.split_file:
        with open(a.split_file, encoding="utf-8") as f:
            fixed = {r["image"]: r["split"] for r in csv.DictReader(f)}
    if a.train_labels:
        tlab = read_labels(Path(a.train_labels))
        if a.train_labels_sure_only:
            with open(a.train_labels, encoding="utf-8") as f:
                unsure = {r["crop"] for r in csv.DictReader(f) if r.get("unsure") == "1"}
            tlab = {k: v for k, v in tlab.items() if k not in unsure}
        print(f"train 라벨 파일: {a.train_labels} ({len(tlab)}개)")

    items, unl, auto_in, auto_out, no_split, from_t = [], 0, 0, 0, 0, 0
    for r in rows:
        if fixed is not None and fixed.get(r["image"]) not in SPLITS:  # 분할 파일에 없거나 excluded
            no_split += 1
            continue
        if tlab and fixed[r["image"]] == "train" and r["crop"] in tlab:
            lab, by = tlab[r["crop"]]
            from_t += 1
        else:
            lab, by = labels.get(r["crop"], (None, None))
        if lab is None:
            unl += 1
        elif lab in CLASSES:
            if by == "auto":
                if not auto_ok(r):
                    auto_out += 1
                    continue
                auto_in += 1
            items.append((r, lab))
    print(f"자동 정상: 사용 {auto_in}개 / 뺌 {auto_out}개 (--auto {a.auto})")
    if fixed is not None:
        print(f"분할 고정: {a.split_file} (분할 파일에 없거나 excluded인 사진의 크롭 {no_split}개 뺌)")
    if tlab:
        print(f"train에서 {a.train_labels} 라벨을 쓴 크롭: {from_t}개")
    if unl:
        print(f"[주의] 아직 분류 안 된 크롭 {unl}개는 빠짐 (sort_crops.py로 마저 하면 다음에 들어감)")
    if not items:
        raise SystemExit("분류된 크롭이 없음")

    img_hash = {r["image"]: int(r["img_hash"]) for r, _ in items}
    if fixed is not None:  # 사진 = 장면 id, 분할은 파일 그대로
        gid = {p: p for p in img_hash}
        gc = defaultdict(Counter)
        for r, lab in items:
            gc[r["image"]][lab] += 1
        assign = {p: fixed[p] for p in img_hash}
    else:
        gid = group_images(img_hash, a.sim_dist)
        gc = defaultdict(Counter)
        for r, lab in items:
            gc[gid[r["image"]]][lab] += 1
        assign = split_groups(gc, ratios, a.seed)

    by_split = defaultdict(list)
    for r, lab in items:
        by_split[assign[gid[r["image"]]]].append((r, lab))

    if a.max_normal_ratio > 0:  # train 정상 줄이기 (val/test는 실제 비율 유지)
        tr = by_split["train"]
        nd = sum(1 for _, l in tr if l in DANGER)
        normals = [x for x in tr if x[1] == "normal"]
        cap = int(nd * a.max_normal_ratio)
        if nd and len(normals) > cap:
            rng = random.Random(a.seed)
            keep = set(id(x) for x in rng.sample(normals, cap))
            by_split["train"] = [x for x in tr if x[1] != "normal" or id(x) in keep]
            print(f"train 정상 {len(normals)} → {cap}개로 줄임 (위험 {nd} × {a.max_normal_ratio})")

    if out.exists():
        if not a.clear:
            raise SystemExit(f"{out} 가 이미 있음. --clear로 지우고 새로 만들 것")
        shutil.rmtree(out)
    for s in SPLITS:
        for r, lab in by_split[s]:
            d = out / s / lab
            d.mkdir(parents=True, exist_ok=True)
            shutil.copy2(root / "images" / r["crop"], d / r["crop"])

    # 요약
    srcs = sorted({r["src"] for r, _ in items})
    print(f"\n장면 묶음 {len(gc)}개 (원본 사진 {len(img_hash)}장)" + (" — 분할 파일 기준, 사진 단위" if fixed is not None else ""))
    print(f"{'':<8}" + "".join(f"{c:>12}" for c in CLASSES))
    for s in SPLITS:
        c = Counter(l for _, l in by_split[s])
        print(f"{s:<8}" + "".join(f"{c[k]:>12}" for k in CLASSES))
    print("\n출처별 (전체 분할 합):")
    for src in srcs:
        c = Counter(l for s in SPLITS for r, l in by_split[s] if r["src"] == src)
        print(f"  {src:<32}" + "  ".join(f"{k} {c[k]}" for k in CLASSES))
    for s in ("val", "test"):
        c = Counter(l for _, l in by_split[s])
        for k in DANGER:
            if 0 < c[k] < 20 or (c[k] == 0 and any(l == k for _, l in items)):
                print(f"[주의] {s}의 {k}가 {c[k]}개뿐 → 그 클래스 점수는 믿기 어려움 (분류를 더 하거나 알려줘)")
    print(f"\n완료: {out}\n다음: python train.py")


if __name__ == "__main__":
    main()
