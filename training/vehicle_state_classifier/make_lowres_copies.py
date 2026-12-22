"""2번 학습용 저해상도 사본 만들기: 기존 데이터셋을 복사하고, train 크롭에만 '작게 찍힌 차' 사본을 더한다.

    python make_lowres_copies.py --src data\\vehicle_state_v3_notoy --out data\\vehicle_state_v3lr
    python train.py --data data\\vehicle_state_v3lr --name state_v3lr_s0 --seed 0   (s1, s2도 같은 방식)

왜: 해상도 시험(eval_lowres.py, 12-17)에서 차 긴 변이 64px로 작아지면 전복 확률이 0.44 → 0.16,
    정상 확신이 0% → 18%가 됐다. 학습 크롭의 차 크기 중간값은 약 285px라 작은 차를 배운 적이 없다.

규칙
- **train만** 사본을 만든다. val/test는 그대로 복사 (평가 기준이 바뀌지 않게).
- **세 클래스 모두** 같은 비율로 만든다. 사고 클래스에만 만들면 '흐리면 사고'라는 지름길을 배운다.
- 사본마다 차 긴 변 L을 --min~--max 사이에서 로그 균등으로 뽑아, 원본 차 크기(S, crops/manifest.csv 박스 긴 변)가
  L보다 클 때만 만든다 (이미 작은 크롭은 더 줄이지 않음).
- 줄인 뒤 JPEG로 한 번 압축(품질 --jpeg-min~--jpeg-max)해서 CCTV 압축 손상을 흉내 낸다. 0이면 끔.
- 크기는 원래 크롭 크기로 되돌려 저장 (학습 때 224로 다시 맞춰짐).
- 파일 이름: <원래 이름>__lr<L>.jpg  → 어떤 원본에서 나온 사본인지 바로 알 수 있음.
"""
from __future__ import annotations

import argparse
import csv
import math
import random
import shutil
from collections import Counter
from pathlib import Path

import cv2


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default="data/vehicle_state_v3_notoy")
    ap.add_argument("--out", default="data/vehicle_state_v3lr")
    ap.add_argument("--manifest", default="crops/manifest.csv")
    ap.add_argument("--copies", type=int, default=1, help="원본 1장당 사본 수")
    ap.add_argument("--min", type=int, default=32, help="사본의 차 긴 변 최솟값(px)")
    ap.add_argument("--max", type=int, default=128, help="사본의 차 긴 변 최댓값(px)")
    ap.add_argument("--jpeg-min", type=int, default=50)
    ap.add_argument("--jpeg-max", type=int, default=90)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    src, out = Path(a.src), Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} 가 이미 있음. 지우고 다시 실행하거나 --out을 바꿀 것")
    man = {r["crop"]: r for r in csv.DictReader(open(a.manifest, encoding="utf-8"))}
    rng = random.Random(a.seed)
    stat, skip_small, no_man = Counter(), Counter(), 0

    for sp in ("val", "test"):
        if (src / sp).exists():
            shutil.copytree(src / sp, out / sp)
    for cdir in sorted((src / "train").iterdir()):
        if not cdir.is_dir():
            continue
        dst = out / "train" / cdir.name
        dst.mkdir(parents=True)
        for f in sorted(cdir.glob("*.jpg")):
            shutil.copy2(f, dst / f.name)
            stat[(cdir.name, "orig")] += 1
            r = man.get(f.name)
            if not r:
                no_man += 1
                continue
            S = max(float(r["x2"]) - float(r["x1"]), float(r["y2"]) - float(r["y1"]))
            im = None
            for _ in range(a.copies):
                L = round(math.exp(rng.uniform(math.log(a.min), math.log(a.max))))
                if L >= S:
                    skip_small[cdir.name] += 1
                    continue
                if im is None:
                    im = cv2.imread(str(f))
                h, w = im.shape[:2]
                s = L / S
                small = cv2.resize(im, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
                if a.jpeg_max > 0:
                    q = rng.randint(a.jpeg_min, a.jpeg_max)
                    ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, q])
                    small = cv2.imdecode(buf, cv2.IMREAD_COLOR)
                big = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
                name = f"{f.stem}__lr{L}.jpg"
                k = 1
                while (dst / name).exists():
                    k += 1; name = f"{f.stem}__lr{L}_{k}.jpg"
                cv2.imwrite(str(dst / name), big, [cv2.IMWRITE_JPEG_QUALITY, 95])
                stat[(cdir.name, "lowres")] += 1

    print("train 결과:")
    for c in sorted({k[0] for k in stat}):
        print(f"  {c:10s} 원본 {stat[(c, 'orig')]:5d}  + 저해상도 사본 {stat[(c, 'lowres')]:5d}"
              f"  (이미 작아서 건너뜀 {skip_small[c]})")
    if no_man:
        print(f"  manifest에 없어 사본을 못 만든 크롭 {no_man}개 (원본은 복사함)")
    print(f"val/test는 그대로 복사: {out}")
    print(f"다음: python train.py --data {out} --name state_v3lr_s0 --seed 0  (s1, s2)")


if __name__ == "__main__":
    main()
