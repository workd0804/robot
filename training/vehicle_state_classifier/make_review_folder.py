"""(11-24) 버린 크롭 다시 보기 2단계: Claude가 고른 후보(crops/drop_review/pick.csv)를 재검수 폴더로 복사한다.

    python make_review_folder.py
    python sort_crops.py --review-dirs review_drop

화면 오른쪽 위 now: drop (human) 이 지금 라벨. 쓸 만하면 1/2/3, 그대로 버리면 0.
"""
import csv
import shutil
from pathlib import Path

root = Path("crops")
out = Path("review_drop")
out.mkdir(exist_ok=True)
with open(root / "drop_review" / "pick.csv", encoding="utf-8") as f:
    crops = [r["crop"] for r in csv.DictReader(f)]
n = 0
for c in crops:
    src = root / "images" / c
    if src.exists():
        shutil.copy2(src, out / c)
        n += 1
print(f"후보 {len(crops)}개 중 {n}개 복사 → {out}")
