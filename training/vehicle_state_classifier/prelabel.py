"""2번 모델 라벨링 준비: 사고 장면 사진에 1번(차량 탐지) 모델로 박스를 미리 쳐 둔다.

모든 박스는 일단 'normal'(0)로 붙는다. 사람은 CVAT에서
  - 파손·전복 차량의 클래스를 바꾸고
  - 잘못 친 박스(잔해·짐 더미 등)를 지우고
  - **놓친 차량에 박스를 새로 친다** (특히 전복 차: 1번 모델은 뒤집힌 차를 배운 적이 없어 놓치기 쉬움)
그다음 CVAT에서 "Ultralytics YOLO Detection 1.0"으로 (이미지 포함) 내보내 make_crops.py에 넣는다.

    python prelabel.py --src raw\\AIDER\\<교통사고 폴더> --det ..\\vehicle_detector\\runs\\vehicle\\visdrone_v1-2\\weights\\best.pt --name aider

출력 (label_work/<name>/):
    data.yaml, train.txt, images/train/, labels/train/   ← CVAT "Ultralytics YOLO Detection 1.0" 가져오기 구조
    <name>_for_cvat.zip                                  ← 위 구조를 묶은 것. CVAT 프로젝트에 이 파일을 올린다
    manifest.csv                                         ← 새 파일 이름 ↔ 원본 경로, 자동 박스 수
    no_box.txt                                           ← 박스가 하나도 안 잡힌 사진 (반드시 직접 확인)

클래스 번호는 make_crops.py 기본값과 같다: 0 normal, 1 damaged, 2 overturned.
"""
from __future__ import annotations

import argparse
import csv
import re
import shutil
import zipfile
from pathlib import Path

import cv2
from ultralytics import YOLO

from common import CLASSES, pick_device
from make_crops import dhash

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def safe_name(p: Path, i: int) -> str:
    """CVAT·윈도우에서 문제없는 이름 (공백·한글·괄호 제거). 원래 이름은 manifest.csv에 남긴다."""
    stem = re.sub(r"[^0-9A-Za-z_\-]+", "_", p.stem).strip("_")[:60] or "img"
    return f"{i:05d}_{stem}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="사고 장면 사진 폴더 (하위 폴더 포함)")
    ap.add_argument("--det", required=True, help="1번 차량 탐지 모델 가중치 (best.pt)")
    ap.add_argument("--name", required=True, help="출력 이름 (label_work/<name>/)")
    ap.add_argument("--out", default="label_work")
    ap.add_argument("--conf", type=float, default=0.15,
                    help="낮게 둔다: 틀린 박스를 지우는 것이 빠진 박스를 새로 치는 것보다 빠름")
    ap.add_argument("--imgsz", type=int, default=None, help="안 주면 1번 모델 학습 때 값")
    ap.add_argument("--no-dedupe", action="store_true", help="같은 그림 중복 제거 끄기")
    ap.add_argument("--device", default=None)
    ap.add_argument("--sample", type=int, default=0, help="큰 데이터에서 무작위 N장만 (검수 분량 조절). 0이면 전부")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    src = Path(a.src)
    files = sorted(p for p in src.rglob("*") if p.suffix.lower() in IMG_EXT and p.is_file())
    if a.sample and len(files) > a.sample:
        import random
        files = sorted(random.Random(a.seed).sample(files, a.sample))
        print(f"무작위 {a.sample}장만 사용 (--sample, seed {a.seed}). 같은 seed면 같은 사진이 뽑힘")
    if not files:
        raise SystemExit(f"{src} 에 이미지가 없음")

    out = Path(a.out) / a.name
    if out.exists():
        raise SystemExit(f"{out} 가 이미 있음. 검수 중인 결과를 덮어쓰지 않도록 멈춤 (다른 --name을 쓰거나 직접 지울 것)")
    (out / "images" / "train").mkdir(parents=True)
    (out / "labels" / "train").mkdir(parents=True)

    model = YOLO(a.det)
    imgsz = a.imgsz or int((getattr(model, "ckpt", None) or {}).get("train_args", {}).get("imgsz", 960))
    device = a.device or pick_device()
    print(f"사진 {len(files)}장, 탐지 모델 {a.det} (imgsz {imgsz}, conf {a.conf})")

    seen, rows, no_box, dup = set(), [], [], 0
    for i, p in enumerate(files):
        im = cv2.imread(str(p))
        if im is None:
            print(f"[경고] 읽을 수 없음: {p}")
            continue
        if not a.no_dedupe:
            k = dhash(im)
            if k in seen:
                dup += 1
                continue
            seen.add(k)
        name = safe_name(p, i)
        dst = out / "images" / "train" / f"{name}.jpg"
        if p.suffix.lower() in (".jpg", ".jpeg"):
            shutil.copy2(p, dst)
        else:
            cv2.imwrite(str(dst), im)
        r = model.predict(im, imgsz=imgsz, conf=a.conf, device=device, verbose=False)[0]
        lines = [f"0 {x:.6f} {y:.6f} {w:.6f} {h:.6f}" for x, y, w, h in r.boxes.xywhn.cpu().numpy()]
        (out / "labels" / "train" / f"{name}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        rows.append([name, p.as_posix(), len(lines)])
        if not lines:
            no_box.append(name)
        if (len(rows)) % 50 == 0:
            print(f"  {len(rows)}장 처리")

    (out / "train.txt").write_text("".join(f"images/train/{n}.jpg\n" for n, _, _ in rows), encoding="utf-8")
    (out / "data.yaml").write_text(
        "path: ./\ntrain: train.txt\nnames:\n" + "".join(f"  {i}: {c}\n" for i, c in enumerate(CLASSES)),
        encoding="utf-8")
    with open(out / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([["name", "original", "auto_boxes"], *rows])
    (out / "no_box.txt").write_text("".join(n + "\n" for n in no_box), encoding="utf-8")

    zp = out / f"{a.name}_for_cvat.zip"
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
        for f in ["data.yaml", "train.txt"]:
            z.write(out / f, f)
        for sub in ("images/train", "labels/train"):
            for f in sorted((out / sub).iterdir()):
                z.write(f, f"{sub}/{f.name}")

    nb = sum(r[2] for r in rows)
    print(f"\n완료: 사진 {len(rows)}장 (중복 건너뜀 {dup}장), 자동 박스 {nb}개, 박스 0개인 사진 {len(no_box)}장")
    print(f"CVAT에 올릴 파일: {zp}")
    print(f"박스가 없는 사진 목록: {out / 'no_box.txt'}  ← 차가 정말 없는지 직접 확인")


if __name__ == "__main__":
    main()
