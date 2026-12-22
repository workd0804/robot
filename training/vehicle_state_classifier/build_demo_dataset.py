"""기존 2번 데이터셋 + 시연 카메라 크롭 → 새 학습 데이터셋, 그리고 따로 떼어 둔 시연 평가 세트.

    python build_demo_dataset.py --base data\\vehicle_state_v3lr --demo data\\demo_crops\\1219 --out data\\vehicle_state_v3lr_demo --eval-out data\\demo_eval_1219

나누기 규칙 (과적합 방지)
- **영상(촬영 단위)으로 나눈다.** 같은 영상의 프레임이 학습과 평가에 동시에 들어가지 않는다.
- 라벨마다 영상 이름 순서로 뒤쪽 --eval-frac(기본 0.25) 만큼을 평가용으로 뗀다. --eval-videos로 직접 지정 가능.
- 평가용 영상이 하나도 없는 라벨이 있으면 경고 (그 라벨은 시연 성능을 잴 수 없음).
- val/test는 기존 것 그대로 → best.pt 선택과 기존 성능 비교 기준이 바뀌지 않는다.
- 시연 크롭은 train에만, --repeat 배로 복사 (기본 1. 기존 데이터보다 훨씬 적을 때만 2~3 고려).
- --rotate overturned: 누운 모형 크롭을 네 방향으로 (수직 카메라는 방향이 정해지지 않으므로).
- --drop normal:AccidentDetection_9k: 기존 train 정상에서 사람 눈높이 사진 출처를 뺌 (수직 카메라 전용 실험).
- --rotate-base overturned: 기존 train(실차)의 그 라벨 사진에 90·180·270도 사본 추가 (모형 없이 방향 무관 학습, 12-20).
  '라벨:앞부분'으로 출처를 고를 수 있음 (예: normal:AIDER normal:AerialShi — 위에서 찍은 사진만 회전).
- --demo 없이도 실행 가능 (기존 데이터만 고치는 실험).

결과
- <out>/train|val|test/<label>/  (학습용, train.py --data <out>)
- <eval-out>/test/<label>/       (시연 평가용, evaluate.py --data <eval-out> --split test)
"""
from __future__ import annotations

import argparse
import csv
import shutil

import cv2
from collections import defaultdict
from pathlib import Path

LABELS = ("normal", "damaged", "overturned")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default="data/vehicle_state_v3lr")
    ap.add_argument("--demo", nargs="*", default=[], help="make_demo_crops.py 결과 폴더(여러 개 가능)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--eval-out", default=None, help="없으면 시연 평가 세트를 만들지 않음 (--eval-frac 0과 함께)")
    ap.add_argument("--eval-frac", type=float, default=0.25)
    ap.add_argument("--eval-videos", nargs="*", default=None, help="평가용으로 뗄 영상 이름(확장자 없이)")
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--rotate", nargs="*", default=[], help="이 라벨의 시연 크롭은 0·90·180·270도 사본을 모두 넣음 (예: overturned)")
    ap.add_argument("--drop", nargs="*", default=[], help="기존 train에서 뺄 것 '라벨:파일이름앞부분' (예: normal:AccidentDetection_9k)")
    ap.add_argument("--rotate-base", nargs="*", default=[], help="기존 train 사진에 90·180·270도 사본 추가. '라벨' 또는 '라벨:파일이름앞부분' (예: overturned normal:AIDER)")
    a = ap.parse_args()

    base, out = Path(a.base), Path(a.out)
    ev = Path(a.eval_out) if a.eval_out else None
    for p in (out, ev):
        if p is not None and p.exists():
            raise SystemExit(f"{p} 가 이미 있음 — 다른 이름을 쓰거나 지우고 다시")

    # 1) 시연 크롭 모으기: label → video → [파일]
    vids: dict[str, dict[str, list[Path]]] = defaultdict(lambda: defaultdict(list))
    for d in map(Path, a.demo):
        for r in csv.DictReader(open(d / "manifest.csv", encoding="utf-8")):
            f = d / r["label"] / r["crop"]
            if f.exists():
                vids[r["label"]][f"{d.name}/{r['video']}"].append(f)

    # 2) 영상 단위로 평가용 떼기
    held: set[str] = set()
    for label, vs in vids.items():
        names = sorted(vs)
        if a.eval_videos is not None:
            pick = [n for n in names if n.split("/")[-1] in set(a.eval_videos)]
        else:
            k = round(len(names) * a.eval_frac)
            if len(names) >= 2:
                k = max(1, k)
            pick = names[len(names) - k:] if k else []
        held.update(pick)
        if not pick and ev is not None:
            print(f"[경고] {label}: 평가용 영상 없음 (영상 {len(names)}개) → 시연 성능을 잴 수 없음")

    # 3) 기존 데이터셋 복사
    shutil.copytree(base, out)
    if ev is not None:
        for lb in LABELS:
            (ev / "test" / lb).mkdir(parents=True, exist_ok=True)
    dropped = 0
    for spec in a.drop:
        lb, prefix = spec.split(":", 1)
        for f in (out / "train" / lb).glob(prefix + "*"):
            f.unlink(); dropped += 1
    if a.drop:
        print(f"기존 train에서 뺌: {dropped}장 ({', '.join(a.drop)})")
    for spec in a.rotate_base:
        lb, _, prefix = spec.partition(":")
        files = sorted(f for f in (out / "train" / lb).glob(prefix + "*.jpg") if "__brot" not in f.name)
        for f in files:
            im = cv2.imread(str(f))
            if im is None:
                continue
            for deg, code in ((90, cv2.ROTATE_90_CLOCKWISE), (180, cv2.ROTATE_180), (270, cv2.ROTATE_90_COUNTERCLOCKWISE)):
                cv2.imwrite(str(f.with_name(f.stem + f"__brot{deg}.jpg")), cv2.rotate(im, code), [cv2.IMWRITE_JPEG_QUALITY, 95])
        print(f"기존 train {spec}: {len(files)}장에 90·180·270도 사본 추가 → {len(files) * 4}장")

    # 4) 시연 크롭 배치
    stat = defaultdict(lambda: [0, 0, 0, 0])  # 학습 영상, 학습 장, 평가 영상, 평가 장
    for label, vs in vids.items():
        (out / "train" / label).mkdir(parents=True, exist_ok=True)
        for vname, files in vs.items():
            tag = vname.replace("/", "__")
            if vname in held and ev is not None:
                stat[label][2] += 1; stat[label][3] += len(files)
                for f in files:
                    shutil.copy2(f, ev / "test" / label / f"demo__{tag}__{f.name}")
            else:
                stat[label][0] += 1; stat[label][1] += len(files)
                for f in files:
                    for r in range(a.repeat):
                        dst = out / "train" / label / f"demo__{tag}__r{r}__{f.name}"
                        if label in a.rotate:
                            im = cv2.imread(str(f))
                            for deg, code in ((0, None), (90, cv2.ROTATE_90_CLOCKWISE), (180, cv2.ROTATE_180), (270, cv2.ROTATE_90_COUNTERCLOCKWISE)):
                                cv2.imwrite(str(dst.with_name(dst.stem + f"__rot{deg}.jpg")), im if code is None else cv2.rotate(im, code),
                                            [cv2.IMWRITE_JPEG_QUALITY, 95])
                        else:
                            shutil.copy2(f, dst)

    print("시연 크롭 배치 (영상 수 / 장 수):")
    for label in sorted(stat):
        s = stat[label]
        print(f"  {label:10s} 학습 {s[0]}개 영상 {s[1]}장 (×{a.repeat}) | 평가 {s[2]}개 영상 {s[3]}장")
    for lb in LABELS:
        n = len(list((out / "train" / lb).glob("*.jpg"))) if (out / "train" / lb).exists() else 0
        print(f"  새 train {lb}: {n}장")
    print(f"학습: {out}" + (f"\n시연 평가: {ev} (evaluate.py --data {ev} --split test)" if ev else ""))


if __name__ == "__main__":
    main()
