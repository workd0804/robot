"""사람이 분류한 크롭으로 '버림(drop)'이 어디서 많이 나오는지 본다.
→ 탐지 conf나 최소 크기를 올려서 분류할 양을 줄여도 되는지 판단하는 근거.

    python crop_stats.py
    python crop_stats.py --src AccidentDetection_9k
"""
from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

from sort_crops import read_labels

LABS = ("normal", "damaged", "overturned", "drop")


def table(title, groups):
    print(f"\n[{title}]")
    print(f"{'':<14}{'개수':>6}" + "".join(f"{l:>12}" for l in LABS) + f"{'버림%':>8}")
    for k in sorted(groups, key=str):
        c = groups[k]
        n = sum(c.values())
        print(f"{str(k):<14}{n:>6}" + "".join(f"{c[l]:>12}" for l in LABS) + f"{c['drop'] / n:>8.0%}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="crops")
    ap.add_argument("--src", default=None)
    ap.add_argument("--reviewed-auto", action="store_true",
                    help="sort_crops.py --review auto 로 다시 본 자동 정상 크롭만 (자동 정상을 어디까지 믿을지)")
    a = ap.parse_args()
    root = Path(a.root)
    labels = read_labels(root / "labels.csv")
    only = None
    if a.reviewed_auto:
        only = set()
        with open(root / "sort_log.csv", encoding="utf-8") as f:
            for t in csv.reader(f):
                if len(t) >= 4 and t[3] == "normal":
                    only.add(t[1])
    with open(root / "manifest.csv", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if (a.src is None or r["src"] == a.src)
                and labels.get(r["crop"], ("", ""))[1] == "human"
                and (only is None or r["crop"] in only)]
    if not rows:
        raise SystemExit("사람이 분류한 크롭이 없음")
    by_origin, by_conf, by_size = defaultdict(Counter), defaultdict(Counter), defaultdict(Counter)
    by_src = defaultdict(Counter)
    for r in rows:
        lab = labels[r["crop"]][0]
        by_origin[r["origin"]][lab] += 1
        by_src[r["src"][:13]][lab] += 1
        if r["det_conf"]:
            c = float(r["det_conf"])
            by_conf[next(f"{t:.2f}~" for t in (0.7, 0.5, 0.4, 0.3, 0.25, 0.0) if c >= t)][lab] += 1
        side = max(float(r["x2"]) - float(r["x1"]), float(r["y2"]) - float(r["y1"]))
        by_size[next(f"{t}px~" for t in (400, 200, 100, 64, 40, 0) if side >= t)][lab] += 1
    print(f"사람이 분류한 크롭 {len(rows)}개")
    table("데이터셋", by_src)
    table("출처 종류 (given=원래 박스, det=탐지 모델, area=사고 영역 통째)", by_origin)
    table("탐지 확신도 (det만)", by_conf)
    table("박스 긴 변 크기", by_size)
    print("\n읽는 법: 어떤 칸이 버림%는 높은데 damaged/overturned가 거의 0이면, 그 구간은 잘라내도 손해가 적음")


if __name__ == "__main__":
    main()
