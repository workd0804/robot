"""1번 모델(차량 탐지)용 데이터셋 준비.

1) Ultralytics 내장 VisDrone.yaml로 VisDrone을 내려받고 YOLO 형식으로 변환한다.
2) 10개 클래스 중 차량(car, van, truck, bus)만 남겨 클래스 0 "vehicle" 하나로 합친다.
3) 학습용 vehicle.yaml을 만든다.

사용법:
    python prepare_dataset.py                       # 다운로드 + 변환
    python prepare_dataset.py --src ~/datasets/VisDrone   # 이미 받은 경우
"""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

# VisDrone.yaml (Ultralytics) 클래스 번호
# 0 pedestrian, 1 people, 2 bicycle, 3 car, 4 van, 5 truck,
# 6 tricycle, 7 awning-tricycle, 8 bus, 9 motor
VEHICLE_CLASSES = {3, 4, 5, 8}
SPLITS = ("train", "val", "test")
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def download_visdrone() -> Path:
    """Ultralytics가 VisDrone을 받고 YOLO 라벨로 변환한 뒤, 데이터셋 경로를 돌려준다."""
    from ultralytics.data.utils import check_det_dataset

    info = check_det_dataset("VisDrone.yaml", autodownload=True)
    return Path(info["path"])


def find_split_dirs(root: Path, split: str) -> tuple[Path, Path] | None:
    """Ultralytics 변환 결과(images/<split>, labels/<split>) 위치를 찾는다."""
    candidates = {
        "train": ["train", "VisDrone2019-DET-train"],
        "val": ["val", "VisDrone2019-DET-val"],
        "test": ["test", "test-dev", "VisDrone2019-DET-test-dev"],
    }[split]
    for name in candidates:
        img = root / "images" / name
        lbl = root / "labels" / name
        if img.is_dir() and lbl.is_dir():
            return img, lbl
        img = root / name / "images"
        lbl = root / name / "labels"
        if img.is_dir() and lbl.is_dir():
            return img, lbl
    return None


def convert_label_file(src: Path, dst: Path) -> tuple[int, int]:
    """차량 클래스만 남기고 클래스 번호를 0으로 바꾼다. (남긴 수, 버린 수)를 돌려준다."""
    kept, dropped = [], 0
    if src.exists():
        for line in src.read_text().splitlines():
            parts = line.split()
            if len(parts) < 5:
                continue
            if int(float(parts[0])) in VEHICLE_CLASSES:
                kept.append(" ".join(["0", *parts[1:5]]))
            else:
                dropped += 1
    dst.write_text("\n".join(kept) + ("\n" if kept else ""))
    return len(kept), dropped


def link_or_copy(src: Path, dst: Path, copy: bool) -> None:
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if not copy:
        try:
            os.symlink(src.resolve(), dst)
            return
        except OSError:
            # 윈도우는 관리자 권한/개발자 모드가 없으면 링크를 만들 수 없음 → 복사로 대체
            pass
    shutil.copy2(src, dst)


def build(src_root: Path, out_root: Path, copy: bool) -> Path:
    out_root.mkdir(parents=True, exist_ok=True)
    yaml_splits = {}
    for split in SPLITS:
        found = find_split_dirs(src_root, split)
        if found is None:
            print(f"[경고] {split} 분할을 찾지 못해 건너뜀 ({src_root})")
            continue
        img_dir, lbl_dir = found
        out_img = out_root / "images" / split
        out_lbl = out_root / "labels" / split
        out_img.mkdir(parents=True, exist_ok=True)
        out_lbl.mkdir(parents=True, exist_ok=True)

        n_img = n_box = n_drop = n_empty = 0
        for img in sorted(img_dir.iterdir()):
            if img.suffix.lower() not in IMG_EXTS:
                continue
            link_or_copy(img, out_img / img.name, copy)
            kept, dropped = convert_label_file(lbl_dir / f"{img.stem}.txt", out_lbl / f"{img.stem}.txt")
            n_img += 1
            n_box += kept
            n_drop += dropped
            n_empty += kept == 0
        yaml_splits[split] = f"images/{split}"
        print(f"{split:5s}: 이미지 {n_img}장, 차량 박스 {n_box}개, 제외 박스 {n_drop}개, 차량 없는 이미지 {n_empty}장")

    if "train" not in yaml_splits or "val" not in yaml_splits:
        raise SystemExit("train/val 분할이 없어 vehicle.yaml을 만들 수 없음")

    yaml_path = out_root / "vehicle.yaml"
    lines = [f"path: {out_root.resolve()}"]
    lines += [f"{k}: {v}" for k, v in yaml_splits.items()]
    lines += ["names:", "  0: vehicle", ""]
    yaml_path.write_text("\n".join(lines))
    print(f"데이터 설정 파일: {yaml_path}")
    return yaml_path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, help="이미 변환된 VisDrone 폴더 (없으면 자동 다운로드)")
    ap.add_argument("--out", type=Path, default=Path("data/vehicle_visdrone"), help="출력 폴더")
    ap.add_argument("--copy", action="store_true", help="이미지를 링크 대신 복사 (윈도우·외장 디스크용)")
    args = ap.parse_args()

    src = args.src.expanduser() if args.src else download_visdrone()
    print(f"VisDrone 위치: {src}")
    build(src, args.out.expanduser(), args.copy)


if __name__ == "__main__":
    main()
