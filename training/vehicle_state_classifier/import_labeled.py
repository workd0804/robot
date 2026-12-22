"""2번 모델 라벨링 준비 (박스가 이미 있는 데이터용, 예: Roboflow AirSynDrone).

원래 데이터의 차량 박스는 'normal'로 옮기고, 사고 영역 박스 안에서 1번 모델이 찾은 차량은
'check'(사람이 반드시 판단)로 표시해, CVAT 검수용 zip을 만든다.

    python import_labeled.py --src raw\\airsyn --class-map "car:normal,accident:accident_area" ^
        --det ..\\vehicle_detector\\runs\\vehicle\\visdrone_v1-2\\weights\\best.pt --name airsyn

--class-map: 원래 클래스 이름 → 우리 이름
    normal / damaged / overturned : 그대로 옮김
    accident_area                 : 사고 영역(여러 차를 크게 묶은 박스). 참고용으로 남기고,
                                    그 안의 차량은 1번 모델로 찾아 'check'로 넣는다
    -                             : 버림

CVAT 라벨 (data.yaml 순서): 0 normal, 1 damaged, 2 overturned, 3 check, 4 accident_area, 5 oblique_view
    check         : 검수에서 반드시 damaged / overturned / normal 중 하나로 바꿀 것 (남아 있으면 make_crops.py가 멈춤)
    accident_area : 참고용. 그대로 둬도 됨 (make_crops.py가 무시)
    oblique_view  : 비스듬한(CCTV 같은) 사진이면 아무 곳에 작게 하나 친다 → 그 사진은 train에만 들어감

같은 원본의 증강 복사본(이름_jpg.rf.xxx)은 한 장만 남긴다.
"""
from __future__ import annotations

import argparse
import csv
import re
import shutil
import zipfile
from collections import Counter
from pathlib import Path

import cv2
import yaml

from common import pick_device
from make_crops import RF_TAIL, dhash

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
NAMES = ["normal", "damaged", "overturned", "check", "accident_area", "oblique_view"]
IDX = {n: i for i, n in enumerate(NAMES)}


def find_label(img: Path) -> Path | None:
    parts = list(img.parts)
    for i in range(len(parts) - 1, -1, -1):
        if parts[i] == "images":
            p = Path(*parts[:i], "labels", *parts[i + 1:]).with_suffix(".txt")
            return p if p.exists() else None
    return None


def read_names(src: Path) -> dict[int, str]:
    ys = sorted(src.rglob("data.yaml"))
    if not ys:
        raise SystemExit(f"{src} 에 data.yaml이 없음 (원래 클래스 이름을 알 수 없음)")
    n = yaml.safe_load(ys[0].read_text(encoding="utf-8")).get("names", {})
    if isinstance(n, list):
        n = dict(enumerate(n))
    return {int(k): str(v) for k, v in n.items()}


def to_xyxy(v, w, h):
    if len(v) > 4:  # 다각형 → 감싸는 박스
        xs, ys = v[0::2], v[1::2]
        return min(xs) * w, min(ys) * h, max(xs) * w, max(ys) * h
    cx, cy, bw, bh = v
    return (cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h


def iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def center_in(b, r):
    cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    return r[0] <= cx <= r[2] and r[1] <= cy <= r[3]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="Roboflow YOLO 내보내기 폴더 (data.yaml 포함)")
    ap.add_argument("--class-map", required=True, help='예: "car:normal,accident:accident_area"')
    ap.add_argument("--det", default=None, help="1번 모델 가중치. 없으면 사고 영역 안 차량을 자동으로 찾지 않음")
    ap.add_argument("--conf", type=float, default=0.15)
    ap.add_argument("--imgsz", type=int, default=None)
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", default="label_work")
    ap.add_argument("--device", default=None)
    ap.add_argument("--sample", type=int, default=0, help="큰 데이터에서 무작위 N장만 (검수 분량 조절). 0이면 전부")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    src = Path(a.src)
    orig = read_names(src)
    cmap = {}
    for part in a.class_map.split(","):
        k, v = (s.strip() for s in part.split(":"))
        if v != "-" and v not in ("normal", "damaged", "overturned", "accident_area"):
            raise SystemExit(f"--class-map 값 '{v}' 은 normal/damaged/overturned/accident_area/- 중 하나")
        cmap[k] = v
    missing = set(orig.values()) - set(cmap)
    if missing:
        raise SystemExit(f"원래 클래스 {sorted(missing)} 이 --class-map에 없음 (원래 클래스: {orig})")
    print(f"원래 클래스 {orig} → {cmap}")

    out = Path(a.out) / a.name
    if out.exists():
        raise SystemExit(f"{out} 가 이미 있음. 검수 중인 결과를 덮어쓰지 않도록 멈춤")
    (out / "images" / "train").mkdir(parents=True)
    (out / "labels" / "train").mkdir(parents=True)

    model = None
    if a.det:
        from ultralytics import YOLO
        model = YOLO(a.det)
        imgsz = a.imgsz or int((getattr(model, "ckpt", None) or {}).get("train_args", {}).get("imgsz", 960))
        device = a.device or pick_device()

    files = sorted(p for p in src.rglob("*") if p.suffix.lower() in IMG_EXT and "images" in p.parts)
    if a.sample and len(files) > a.sample:
        import random
        files = sorted(random.Random(a.seed).sample(files, a.sample))
        print(f"무작위 {a.sample}장만 사용 (--sample, seed {a.seed}). 같은 seed면 같은 사진이 뽑힘")
    seen_base, seen_hash = set(), set()
    rows, stat = [], Counter()
    for i, p in enumerate(files):
        base = RF_TAIL.sub("", p.stem)
        if base in seen_base:
            stat["증강 복사본 건너뜀"] += 1
            continue
        im = cv2.imread(str(p))
        if im is None:
            continue
        k = dhash(im)
        if k in seen_hash:
            stat["같은 그림 건너뜀"] += 1
            continue
        seen_base.add(base)
        seen_hash.add(k)
        h, w = im.shape[:2]

        boxes = []  # (우리 이름, xyxy)
        lab = find_label(p)
        if lab:
            for line in lab.read_text(encoding="utf-8", errors="ignore").splitlines():
                v = line.split()
                if len(v) < 5:
                    continue
                name = cmap[orig[int(float(v[0]))]]
                if name == "-":
                    continue
                boxes.append((name, to_xyxy([float(t) for t in v[1:]], w, h)))
        areas = [b for n, b in boxes if n == "accident_area"]
        cars = [b for n, b in boxes if n != "accident_area"]

        if model is not None and areas:
            r = model.predict(im, imgsz=imgsz, conf=a.conf, device=device, verbose=False)[0]
            for d in r.boxes.xyxy.cpu().numpy().tolist():
                if any(center_in(d, ar) for ar in areas) and not any(iou(d, c) > 0.5 for c in cars):
                    boxes.append(("check", tuple(d)))
                    stat["check (사고 영역 안 자동 박스)"] += 1
        stat["사고 영역 있는 사진"] += bool(areas)

        name = f"{len(rows):05d}_{re.sub(r'[^0-9A-Za-z_-]+', '_', base)[:60]}"
        dst = out / "images" / "train" / f"{name}.jpg"
        if p.suffix.lower() in (".jpg", ".jpeg"):
            shutil.copy2(p, dst)
        else:
            cv2.imwrite(str(dst), im)
        lines = []
        for n, (x1, y1, x2, y2) in boxes:
            x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
            if x2 - x1 < 1 or y2 - y1 < 1:
                continue
            lines.append(f"{IDX[n]} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")
            stat[n] += 1
        (out / "labels" / "train" / f"{name}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        rows.append([name, p.as_posix(), bool(areas)])
        if len(rows) % 200 == 0:
            print(f"  {len(rows)}장 처리")

    (out / "train.txt").write_text("".join(f"images/train/{n}.jpg\n" for n, _, _ in rows), encoding="utf-8")
    (out / "data.yaml").write_text("path: ./\ntrain: train.txt\nnames:\n" +
                                   "".join(f"  {i}: {n}\n" for i, n in enumerate(NAMES)), encoding="utf-8")
    with open(out / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([["name", "original", "has_accident_area"], *rows])
    zp = out / f"{a.name}_for_cvat.zip"
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
        for f in ("data.yaml", "train.txt"):
            z.write(out / f, f)
        for sub in ("images/train", "labels/train"):
            for f in sorted((out / sub).iterdir()):
                z.write(f, f"{sub}/{f.name}")

    print(f"\n사진 {len(rows)}장")
    for k, v in stat.items():
        print(f"  {k}: {v}")
    print(f"CVAT에 올릴 파일: {zp}")
    print("CVAT 프로젝트 라벨은 data.yaml과 같은 6개: " + ", ".join(NAMES))


if __name__ == "__main__":
    main()
