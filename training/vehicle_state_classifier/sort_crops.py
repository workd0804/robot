"""3단계: 크롭을 키보드로 분류한다. 언제 꺼도 이어서 할 수 있다 (누를 때마다 바로 저장).

화면: [크롭] [주변 확대 + 박스] [원본 전체 + 박스]
키:
    1 = 정상(normal)   2 = 파손(damaged)   3 = 전복(overturned)
    0 또는 x = 버림 (차가 아님 / 너무 흐림 / 판단 불가 / 일부만 보임)
    b 또는 Backspace = 바로 전 것 취소   s = 건너뛰기(나중에)   q 또는 Esc = 저장하고 종료

판단 기준 (문서 2.4): "이 사진만 보고 판단할 수 있는가". 헷갈리면 0.
  - 90도로 누운 차, 180도 뒤집힌 차 = 전복
  - 붙어 있지만 멀쩡한 차 = 정상 (장난감 차도 같은 기준)

    python sort_crops.py                    # 아직 정답이 없는 크롭 분류
    python sort_crops.py --review auto      # 자동 정상 중 200개를 뽑아 확인 → 오류율 출력
    python sort_crops.py --src AIDER_traffic_incident   # 특정 출처만
    python sort_crops.py --review-dirs data/vehicle_state/val data/vehicle_state/test
        # (11-13 추가) 이 폴더들에 들어 있는 크롭을 전부 다시 검수 (평가 세트 라벨 점검용).
        # 화면 오른쪽 위 now: 가 지금 라벨. 맞으면 같은 키, 틀리면 맞는 키. 판단 불가면 0.
    python sort_crops.py --list crops/todo_fill.csv
        # (11-22 추가) 목록 파일(crop 열)에 있는 크롭 중 아직 정답이 없는 것만, 목록 순서대로 분류.
"""
from __future__ import annotations

import argparse
import csv
import random
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from common import crop_square

KEYS = {ord("1"): "normal", ord("2"): "damaged", ord("3"): "overturned", ord("0"): "drop", ord("x"): "drop"}
COLORS = {"normal": (80, 200, 80), "damaged": (0, 160, 255), "overturned": (60, 60, 255), "drop": (150, 150, 150)}


def imread(p: Path):
    data = np.fromfile(str(p), dtype=np.uint8) if p.exists() else np.empty(0, np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None


def read_labels(path: Path):
    """뒤에 쓴 줄이 앞을 덮는다. label이 빈 칸이면 취소."""
    lab = {}
    if path.exists():
        with open(path, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r["label"]:
                    lab[r["crop"]] = (r["label"], r["by"])
                else:
                    lab.pop(r["crop"], None)
    return lab


def fit(im, size):
    h, w = im.shape[:2]
    s = size / max(h, w)
    im = cv2.resize(im, (max(1, int(w * s)), max(1, int(h * s))),
                    interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    out = np.full((size, size, 3), 40, np.uint8)
    y, x = (size - im.shape[0]) // 2, (size - im.shape[1]) // 2
    out[y:y + im.shape[0], x:x + im.shape[1]] = im
    return out


def render(row, root: Path, size: int, header: str, current: str | None):
    crop = imread(root / "images" / row["crop"])
    crop = fit(crop, size) if crop is not None else np.zeros((size, size, 3), np.uint8)
    orig = imread(Path(row["image"]))
    b = [float(row[k]) for k in ("x1", "y1", "x2", "y2")]
    if orig is not None:
        o = orig.copy()
        t = max(2, int(max(o.shape[:2]) / 300))
        cv2.rectangle(o, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (0, 0, 255), t)
        near = fit(crop_square(o, b, pad=1.5), size)          # 박스의 약 4배 영역
        whole = fit(o, size)
    else:
        near = whole = np.zeros((size, size, 3), np.uint8)
        cv2.putText(near, "original not found", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    canvas = np.hstack([crop, near, whole])
    bar = np.full((60, canvas.shape[1], 3), 25, np.uint8)
    cv2.putText(bar, header, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    cv2.putText(bar, "1 normal  2 damaged  3 overturned  0/x drop  b undo  s skip  q quit",
                (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 220, 255), 1)
    if current:
        cv2.putText(bar, f"now: {current}", (canvas.shape[1] - 260, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    COLORS.get(current.split()[0], (255, 255, 255)), 2)
    return np.vstack([bar, canvas])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="crops")
    ap.add_argument("--src", default=None, help="이 출처만 (manifest.csv의 src 값)")
    ap.add_argument("--review", choices=["auto", "dataset", "human"], default=None,
                    help="이미 정답이 있는 것 중 일부를 다시 보며 확인 (오류율 계산)")
    ap.add_argument("--review-dirs", nargs="+", default=None,
                    help="이 폴더들(하위 폴더 포함) 안에 있는 크롭 이름을 전부 다시 검수. 예: data/vehicle_state/val")
    ap.add_argument("--list", default=None,
                    help="(11-22) 이 CSV의 crop 열에 있는 크롭만, 파일 순서대로 분류 (정답 있는 것은 건너뜀)")
    ap.add_argument("--n", type=int, default=200, help="--review 때 볼 개수")
    ap.add_argument("--size", type=int, default=360, help="칸 하나 크기 (화면이 작으면 줄이기)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    root = Path(a.root)
    with open(root / "manifest.csv", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if a.src is None or r["src"] == a.src]
    if not rows:
        raise SystemExit("크롭이 없음. extract_crops.py를 먼저 실행 (또는 --src 이름 확인)")
    lab_path = root / "labels.csv"
    labels = read_labels(lab_path)

    if a.list and (a.review or a.review_dirs):
        raise SystemExit("--list는 --review / --review-dirs와 같이 쓸 수 없음")
    if a.review and a.review_dirs:
        raise SystemExit("--review와 --review-dirs는 같이 쓸 수 없음")
    if a.review_dirs:
        names = set()
        for d in a.review_dirs:
            if not Path(d).is_dir():
                raise SystemExit(f"폴더가 없음: {d}")
            names |= {p.name for p in Path(d).rglob("*") if p.is_file()}
        queue = sorted((r for r in rows if r["crop"] in names), key=lambda r: r["crop"])  # 같은 사진끼리 붙여서
        print(f"폴더 검수 모드: {len(queue)}개 (폴더 안 파일 {len(names)}개). 맞으면 같은 키, 틀리면 맞는 키를 누름")
        a.review = "dirs"  # 아래에서 지금 라벨 표시·바뀐 수 계산에 씀
    elif a.review:
        queue = [r for r in rows if labels.get(r["crop"], ("", ""))[1] == a.review]
        random.Random(a.seed).shuffle(queue)
        queue = queue[:a.n]
        print(f"검수 모드: '{a.review}' 라벨 {len(queue)}개. 맞으면 같은 키, 틀리면 맞는 키를 누름")
    elif a.list:
        with open(a.list, encoding="utf-8-sig") as f:
            order = [r["crop"] for r in csv.DictReader(f)]
        by = {r["crop"]: r for r in rows}
        queue = [by[c] for c in order if c in by and c not in labels]
        print(f"목록 분류 모드: 목록 {len(order)}개 중 아직 정답 없는 {len(queue)}개")
    else:
        queue = [r for r in rows if r["crop"] not in labels]
        print(f"분류할 크롭 {len(queue)}개 (전체 {len(rows)}개 중)")
    if not queue:
        print("할 것이 없음")
        return

    new_file = not lab_path.exists()
    fl = open(lab_path, "a", newline="", encoding="utf-8")
    w = csv.writer(fl)
    if new_file:
        w.writerow(["crop", "label", "by"])
    log = open(root / "sort_log.csv", "a", newline="", encoding="utf-8")
    lw = csv.writer(log)

    win = "sort_crops"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    i, history, changed, done = 0, [], 0, 0
    counts = {}
    while i < len(queue):
        r = queue[i]
        prev = labels.get(r["crop"])
        header = f"[{i + 1}/{len(queue)}] {r['src']}  {r['crop']}"
        cur = f"{prev[0]} ({prev[1]})" if (prev and a.review) else None
        cv2.imshow(win, render(r, root, a.size, header, cur))
        k = cv2.waitKey(0) & 0xFF
        if k in (ord("q"), 27):
            break
        if k == ord("s"):
            i += 1
            continue
        if k in (ord("b"), 8):
            if history:
                j, crop, old = history.pop()
                if old is None:
                    w.writerow([crop, "", "undo"]); labels.pop(crop, None)
                else:
                    w.writerow([crop, old[0], old[1]]); labels[crop] = old
                fl.flush()
                i = j
            continue
        if k not in KEYS:
            continue
        lab = KEYS[k]
        history.append((i, r["crop"], prev))
        w.writerow([r["crop"], lab, "human"]); fl.flush()
        lw.writerow([datetime.now().isoformat(timespec="seconds"), r["crop"], lab, prev[0] if prev else ""])
        log.flush()
        if a.review and prev and prev[0] != lab:
            changed += 1
        labels[r["crop"]] = (lab, "human")
        counts[lab] = counts.get(lab, 0) + 1
        done += 1
        i += 1
    cv2.destroyAllWindows()
    fl.close(); log.close()

    print(f"\n이번에 {done}개 처리: {counts}")
    if a.review and done:
        print(f"'{a.review}' 라벨 중 바뀐 것 {changed}/{done} = {changed / done:.1%}")
        if a.review == "auto" and changed / done > 0.03:
            print("  → 자동 정상 오류가 3%를 넘음. 사고 영역 밖에도 파손 차가 꽤 있다는 뜻. 알려줘 (자동 정상을 줄이는 쪽으로 바꿀 것)")
    if a.list:
        left_list = sum(1 for r in queue if r["crop"] not in labels)
        print(f"목록 중 남은 크롭 {left_list}개")
    left = sum(1 for r in rows if r["crop"] not in labels)
    print(f"남은 크롭 {left}개. 다시 실행하면 이어서 함")


if __name__ == "__main__":
    main()
