"""2차 재학습용 분할 고정 파일을 만든다 (2026-11-13).

목적: 실험 A(train에 Claude 라벨) / B(재강 라벨) / v2를 **같은 val·test**로 비교하기.
  1) v2 분할을 그대로 재현한다 (labels.csv + 기본 옵션 + seed 0 → build_dataset.py와 같은 결과).
     이미 v2 train/val/test에 들어간 원본 사진은 그 분할을 유지한다.
  2) 새로 들어오는 사진(--new-labels에 라벨이 있는 크롭의 사진)은
     - 그림 지문이 기존 사진과 가까우면(같은 장면) 기존 사진의 분할을 따른다.
       단 --new-split train(기본)일 때 기존 val/test 장면과 닮은 새 사진은 'excluded' (val/test를 v2와 똑같이 유지)
     - --new-split train(기본): 나머지 새 사진은 전부 train → val/test는 v2와 완전히 같음
       (사람 라벨이 없어도 실험 A를 돌릴 수 있고, A·B·v2를 같은 val/test로 비교)
     - --new-split auto: 새 사진끼리 장면을 묶어 클래스 비율대로 나눔 (새 val/test 크롭은 사람 라벨 필요)
  3) 결과: image,split,kind (kind = v2 / new_follow / new) → crops/split_v4.csv

라벨에 따라 분할이 달라지지 않도록, 새 사진의 분할은 이 파일을 만들 때 한 번만 정한다.
A·B 모두 이 파일을 쓴다 (build_dataset.py --split-file).

    python make_split_file.py --new-labels crops/labels_claude.csv --out crops/split_v4.csv
"""
from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from build_dataset import group_images, split_groups
from common import CLASSES
from sort_crops import read_labels


def v2_items(rows, labels, auto_min_conf=0.5, auto_min_size=64, auto_origins=("given",)):
    """build_dataset.py 기본 옵션(--auto filter)과 같은 기준으로 v2에 들어간 크롭."""
    items = []
    for r in rows:
        lab, by = labels.get(r["crop"], (None, None))
        if lab not in CLASSES:
            continue
        if by == "auto" and r["origin"] not in auto_origins:
            side = max(float(r["x2"]) - float(r["x1"]), float(r["y2"]) - float(r["y1"]))
            if not (r["det_conf"] and float(r["det_conf"]) >= auto_min_conf and side >= auto_min_size):
                continue
        items.append((r, lab))
    return items


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="crops")
    ap.add_argument("--new-labels", required=True, help="새 크롭 라벨 (분할 비율 맞추기에만 씀)")
    ap.add_argument("--out", default="crops/split_v4.csv")
    ap.add_argument("--ratios", default="0.8,0.1,0.1")
    ap.add_argument("--sim-dist", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--new-split", choices=["train", "auto"], default="train")
    a = ap.parse_args()
    root = Path(a.root)
    ratios = [float(t) for t in a.ratios.split(",")]
    with open(root / "manifest.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    labels = read_labels(root / "labels.csv")
    new_lab = read_labels(Path(a.new_labels))

    # 1) v2 분할 재현
    items = v2_items(rows, labels)
    h_old = {r["image"]: int(r["img_hash"]) for r, _ in items}
    gid = group_images(h_old, a.sim_dist)
    gc = defaultdict(Counter)
    for r, lab in items:
        gc[gid[r["image"]]][lab] += 1
    g_assign = split_groups(gc, ratios, a.seed)
    split = {p: g_assign[gid[p]] for p in h_old}
    kind = {p: "v2" for p in h_old}
    print("v2 재현:", {s: sum(1 for v in split.values() if v == s) for s in ("train", "val", "test")}, "(사진 수)")

    # 2) 새 사진
    new_rows = [(r, new_lab[r["crop"]][0]) for r in rows if r["crop"] in new_lab and r["image"] not in split]
    h_new = {r["image"]: int(r["img_hash"]) for r, _ in new_rows}
    allh = dict(h_old)
    allh.update(h_new)
    gid_all = group_images(allh, a.sim_dist)
    old_split_of_group = defaultdict(set)
    for p in h_old:
        old_split_of_group[gid_all[p]].add(split[p])
    gc_new = defaultdict(Counter)
    follow = 0
    for r, lab in new_rows:
        g = gid_all[r["image"]]
        if old_split_of_group.get(g):
            ss = sorted(old_split_of_group[g])
            if len(ss) > 1:
                print(f"[주의] 새 사진 {r['image']}가 서로 다른 분할의 기존 장면과 닮음 {ss} → {ss[0]}")
            split[r["image"]] = ss[0] if (a.new_split == "auto" or ss == ["train"]) else "excluded"
            kind[r["image"]] = "new_follow"
            follow += 1
        elif lab in CLASSES:
            gc_new[g][lab] += 1
    # 버림만 나온 새 사진도 장면에 넣어 둔다 (사람 라벨에서는 쓸 수 있으므로)
    for r, lab in new_rows:
        g = gid_all[r["image"]]
        if r["image"] not in split and g not in gc_new:
            gc_new[g]["normal"] += 0
    if a.new_split == "train":
        g_new_assign = {g: "train" for g in gc_new}
    else:
        g_new_assign = split_groups(gc_new, ratios, a.seed) if gc_new else {}
    for r, _ in new_rows:
        if r["image"] not in split:
            split[r["image"]] = g_new_assign[gid_all[r["image"]]]
            kind[r["image"]] = "new"

    out = Path(a.out)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["image", "split", "kind"])  # split: train / val / test / excluded
        for p in sorted(split):
            w.writerow([p, split[p], kind[p]])
    c = Counter((kind[p], split[p]) for p in split)
    print(f"새 사진 {len({r['image'] for r, _ in new_rows})}장 (기존 장면 따라감 {len({r['image'] for r, _ in new_rows if kind[r['image']] == 'new_follow'})}장)")
    for k in ("v2", "new_follow", "new"):
        print(f"  {k:<11}" + "  ".join(f"{s} {c[(k, s)]}" for s in ("train", "val", "test", "excluded")))
    print(f"저장: {out}")


if __name__ == "__main__":
    main()
