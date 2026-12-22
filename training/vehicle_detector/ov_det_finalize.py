"""1번 보강: CVAT에서 검수를 마친 전복 사진 라벨을 학습용 데이터로 정리하고, VisDrone과 합친 학습 설정을 만든다.

준비 (label_work/ov_det_1216/ 에 Claude가 만든 초안이 있음):
  1. CVAT 새 프로젝트, 라벨 3개: vehicle / check / check_area
  2. ov_det_1216_for_cvat.zip 을 "Ultralytics YOLO Detection 1.0"으로 가져오기
  3. 검수 (README_검수.md 참고) → 끝나면 check·check_area가 하나도 없어야 함
  4. "Ultralytics YOLO Detection 1.0", Save images 켜고 내보내기 → 예: label_work\\ov_det_1216_reviewed\\ 에 풀기

실행 (vehicle_detector 폴더에서):
  python ov_det_finalize.py --src ..\\vehicle_state_classifier\\label_work\\ov_det_1216_reviewed --manifest ..\\vehicle_state_classifier\\label_work\\ov_det_1216\\manifest.csv
  python train.py --data data\\vehicle_plus_ov.yaml --name visdrone_ov_v1 --workers 2

결과:
  data/vehicle_ov/images|labels/{train,val,test}/   (분할은 2번 모델 v3 분할을 그대로 따름 → 2번 test 사진은 1번 test에도 남음)
  data/vehicle_ov/ov_train_repeat.txt              (전복 train 사진을 --repeat 번 반복한 목록)
  data/vehicle_plus_ov.yaml                         (train = VisDrone train + 전복 train×repeat, val = VisDrone val + 전복 val)
"""
from __future__ import annotations

import argparse
import csv
import shutil
from collections import Counter
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="CVAT에서 내보내 푼 폴더 (images/train, labels/train 이 있는 곳)")
    ap.add_argument("--manifest", required=True, help="label_work/ov_det_1216/manifest.csv (이름 ↔ 분할)")
    ap.add_argument("--visdrone", default="data/vehicle_visdrone", help="prepare_dataset.py가 만든 VisDrone 폴더")
    ap.add_argument("--out", default="data/vehicle_ov")
    ap.add_argument("--repeat", type=int, default=5,
                    help="전복 train 사진 반복 횟수. VisDrone 6,471장에 비해 113장뿐이라 늘려 준다 (5면 약 565장분)")
    ap.add_argument("--images", default=None,
                    help="사진 폴더를 따로 줄 때. CVAT Online 무료는 라벨만 내보낼 수 있으므로, "
                         "그때는 처음 받은 ov_det_1216_for_cvat.zip을 푼 폴더의 images\\train 을 준다")
    ap.add_argument("--allow-check", choices=["error", "drop", "vehicle"], default="error",
                    help="검수 안 끝난 check/check_area 박스 처리. 기본은 멈춤")
    a = ap.parse_args()

    src, out, vis = Path(a.src), Path(a.out), Path(a.visdrone)
    split = {r["name"]: r["split_v3"] for r in csv.DictReader(open(a.manifest, encoding="utf-8"))}
    names = {}
    yml = src / "data.yaml"
    if yml.exists():  # CVAT가 클래스 순서를 바꿀 수 있어 이름으로 읽는다
        import yaml
        n = yaml.safe_load(yml.read_text(encoding="utf-8")).get("names", {})
        names = dict(enumerate(n)) if isinstance(n, list) else {int(k): v for k, v in n.items()}
    vid = [k for k, v in names.items() if v == "vehicle"]
    vid = vid[0] if vid else 0
    print(f"클래스: {names or '(data.yaml 없음, 0=vehicle로 가정)'}")

    lbl_dir = next((p for p in [src / "labels" / "train", src / "labels"] if p.is_dir()), None)
    img_dir = Path(a.images) if a.images else next(
        (p for p in [src / "images" / "train", src / "images"] if p.is_dir() and any(p.glob("*.jpg"))), None)
    if not lbl_dir:
        raise SystemExit(f"{src} 안에 labels/train 이 없음")
    if not img_dir or not any(img_dir.glob("*.jpg")):
        raise SystemExit(f"{src} 안에 사진이 없음 (라벨만 내보낸 경우) → --images <처음 zip을 푼 폴더>\\images\\train")

    if out.exists():
        shutil.rmtree(out)
    stat, left, missing = Counter(), [], []
    for img in sorted(img_dir.glob("*.jpg")):
        sp = split.get(img.stem)
        if sp not in ("train", "val", "test"):
            missing.append(img.name); continue
        lf = lbl_dir / f"{img.stem}.txt"
        lines = []
        for l in (lf.read_text().splitlines() if lf.exists() else []):
            if not l.strip(): continue
            k, *xywh = l.split()
            if int(k) == vid:
                lines.append("0 " + " ".join(xywh))
            else:
                left.append(img.name)
                if a.allow_check == "vehicle": lines.append("0 " + " ".join(xywh))
        (out / "images" / sp).mkdir(parents=True, exist_ok=True)
        (out / "labels" / sp).mkdir(parents=True, exist_ok=True)
        shutil.copy2(img, out / "images" / sp / img.name)
        (out / "labels" / sp / f"{img.stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
        stat[sp] += 1; stat[sp + "_boxes"] += len(lines)
    if left and a.allow_check == "error":
        shutil.rmtree(out)
        raise SystemExit(f"검수가 덜 끝남: check/check_area 박스가 {len(left)}개 남음 (사진 {len(set(left))}장). "
                         f"예: {sorted(set(left))[:5]}\n  CVAT에서 마저 고치거나 --allow-check drop|vehicle")
    if missing:
        print(f"manifest에 없는 사진 {len(missing)}장은 건너뜀: {missing[:3]}")

    train_imgs = sorted((out / "images" / "train").resolve().glob("*.jpg"))
    rep = out / "ov_train_repeat.txt"
    rep.write_text("".join(f"{p}\n" for _ in range(a.repeat) for p in train_imgs), encoding="utf-8")
    vis = vis.resolve()
    if not (vis / "images" / "train").is_dir():
        raise SystemExit(f"VisDrone 폴더를 찾지 못함: {vis} (prepare_dataset.py 먼저)")
    y = out.parent / "vehicle_plus_ov.yaml"
    y.write_text(
        "# VisDrone + 전복 사진 (ov_det_finalize.py가 만듦)\n"
        f"train:\n  - {vis / 'images' / 'train'}\n  - {rep.resolve()}\n"
        f"val:\n  - {vis / 'images' / 'val'}\n  - {(out / 'images' / 'val').resolve()}\n"
        f"test:\n  - {(out / 'images' / 'test').resolve()}\n"
        "names:\n  0: vehicle\n", encoding="utf-8")
    print(f"완료: {dict(stat)}")
    print(f"학습 설정: {y}  (전복 train {len(train_imgs)}장 × {a.repeat})")
    print("다음: python train.py --data data\\vehicle_plus_ov.yaml --name visdrone_ov_v1 --workers 2")


if __name__ == "__main__":
    main()
