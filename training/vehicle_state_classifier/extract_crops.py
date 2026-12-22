"""1단계 → 2단계: 원데이터에서 차량 크롭을 뽑는다 (데이터셋 하나당 한 번씩 실행).

박스를 그리지 않는 방식이다. 차를 찾아 잘라 두기만 하고, 정답은 sort_crops.py에서 키보드로 붙인다.

데이터셋마다 하는 일 (data.yaml의 클래스 이름을 보고 자동으로 정함. 실행하면 어떻게 정했는지 먼저 출력한다):
  - 'flip/overturn/upside' 이름 클래스  → 전복으로 바로 확정 (AerialShi Flipped-Car)
  - 'normal' 이름 클래스               → 정상으로 바로 확정 (AerialShi Normal-Car)
  - 'accident/crash' 이름 클래스        → 사고 영역 (차 박스 아님)
  - 그 밖의 클래스 (car 등)             → 차량 박스 (정답은 사람이 붙임)
  - data.yaml이 없는 폴더 (AIDER)        → 탐지 모델로 차를 찾음
  사고 영역 안에서는 탐지 모델로 놓친 차를 더 찾는다 (사고 차는 원래 박스가 없는 경우가 많음).

  사고 영역 '밖'의 차 → 자동 정상(auto). 사고 영역 '안'의 차 → 사람이 분류.
  사고 영역이 없는 사진 (AIDER traffic_incident) → 전부 사람이 분류.
  --auto-normal 로 준 폴더 (AIDER normal) → 전부 자동 정상(auto).
  자동 정상은 sort_crops.py --review auto 로 일부를 뽑아 맞는지 확인한다.

예 (vehicle_state_classifier 폴더에서):
    set DET=..\\vehicle_detector\\runs\\vehicle\\visdrone_v1-2\\weights\\best.pt
    python extract_crops.py --src raw\\AerialShi.v1i.yolov8
    python extract_crops.py --src raw\\AirSynDrone.v10i.yolov8 --det %DET%
    python extract_crops.py --src raw\\AccidentDetection-9k --det %DET% --sample 1500
    python extract_crops.py --src raw\\AIDER\\traffic_incident --det %DET%
    python extract_crops.py --src raw\\AIDER\\normal --det %DET% --auto-normal --sample 300

출력 (crops/):
    images/      크롭 사진
    manifest.csv 크롭 ↔ 원본 사진, 박스 위치, 어디서 왔는지
    labels.csv   정답 기록 (dataset=데이터셋 라벨, auto=자동 정상, human=사람). 뒤에 쓴 줄이 앞을 덮는다
"""
from __future__ import annotations

import argparse
import csv
import random
import re
from pathlib import Path

import cv2
import numpy as np
import yaml

from common import DEFAULT_PAD, crop_square, pick_device
from make_crops import RF_TAIL, dhash

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
MAN_COLS = ["crop", "src", "image", "img_hash", "x1", "y1", "x2", "y2", "origin", "in_area", "det_conf"]
VEH_NAMES = {"car", "van", "truck", "bus", "vehicle", "cars"}  # 탐지 모델에서 차량으로 볼 클래스


def imread(p: Path):
    """윈도우에서 한글·공백 경로도 읽히게."""
    data = np.fromfile(str(p), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None


def imwrite(p: Path, im) -> None:
    ok, buf = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 92])
    if ok:
        buf.tofile(str(p))


def role_of(name: str) -> str:
    n = name.lower()
    if any(k in n for k in ("flip", "overturn", "upside", "rollover")):
        return "overturned"
    if "normal" in n:
        return "normal"
    if any(k in n for k in ("accident", "crash", "collision")):
        return "area"
    return "vehicle"


def find_label(img: Path) -> Path | None:
    parts = list(img.parts)
    for i in range(len(parts) - 1, -1, -1):
        if parts[i] == "images":
            p = Path(*parts[:i], "labels", *parts[i + 1:]).with_suffix(".txt")
            return p if p.exists() else None
    return None


def read_yolo(lbl: Path | None, w: int, h: int):
    out = []
    if lbl is None:
        return out
    for line in lbl.read_text(encoding="utf-8").splitlines():
        v = line.split()
        if len(v) < 5:
            continue
        c, xs = int(float(v[0])), [float(t) for t in v[1:]]
        if len(xs) > 4:  # 다각형 → 감싸는 박스
            px, py = xs[0::2], xs[1::2]
            b = (min(px) * w, min(py) * h, max(px) * w, max(py) * h)
        else:
            cx, cy, bw, bh = xs[:4]
            b = ((cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h)
        out.append((c, b))
    return out


def iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def center_in(b, r):
    cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    return r[0] <= cx <= r[2] and r[1] <= cy <= r[3]


class Detectors:
    """1번 모델(드론 시점) + COCO 모델(CCTV·지면 시점)을 둘 다 돌려 합친다."""

    def __init__(self, paths, conf, device):
        from ultralytics import YOLO
        self.models = []
        for p in paths:
            m = YOLO(p)
            ids = [i for i, n in m.names.items() if str(n).lower() in VEH_NAMES]
            if not ids:
                ids = list(m.names)  # 차량 이름이 없으면 전부 (1번 모델이 car 하나만 배운 경우 등)
            imgsz = int((getattr(m, "ckpt", None) or {}).get("train_args", {}).get("imgsz", 640))
            self.models.append((m, ids, imgsz))
            print(f"  탐지 모델 {p}: 클래스 {[m.names[i] for i in ids]}, imgsz {imgsz}")
        self.conf, self.device = conf, device

    def __call__(self, im):
        found = []
        for m, ids, imgsz in self.models:
            r = m.predict(im, imgsz=imgsz, conf=self.conf, classes=ids, device=self.device, verbose=False)[0]
            for b, c in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()):
                found.append((tuple(float(t) for t in b), float(c)))
        found.sort(key=lambda t: -t[1])
        keep = []
        for b, c in found:  # 두 모델이 같은 차를 잡으면 하나만
            if all(iou(b, k) <= 0.5 for k, _ in keep):
                keep.append((b, c))
        return keep


def load_existing(out: Path):
    man = out / "manifest.csv"
    if not man.exists():
        return set(), set()
    srcs, hashes = set(), set()
    with open(man, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            srcs.add(r["src"])
            hashes.add(int(r["img_hash"]))
    return srcs, hashes


def remove_source(out: Path, name: str) -> None:
    with open(out / "manifest.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    mine = {r["crop"] for r in rows if r["src"] == name}
    with open(out / "labels.csv", encoding="utf-8") as f:
        labs = list(csv.DictReader(f))
    human = [r for r in labs if r["crop"] in mine and r["by"] == "human"]
    if human:
        raise SystemExit(f"'{name}'에 사람이 분류한 크롭이 {len(human)}개 있음. 지우면 작업이 날아가서 멈춤")
    with open(out / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=MAN_COLS); w.writeheader()
        w.writerows(r for r in rows if r["src"] != name)
    with open(out / "labels.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["crop", "label", "by"]); w.writeheader()
        w.writerows(r for r in labs if r["crop"] not in mine)
    for c in mine:
        (out / "images" / c).unlink(missing_ok=True)
    print(f"'{name}' 기존 크롭 {len(mine)}개 지움 (--replace)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="데이터셋 폴더 하나")
    ap.add_argument("--name", default=None, help="출처 이름 (기본: 폴더 이름에서 만듦)")
    ap.add_argument("--det", nargs="*", default=[], help="1번 차량 탐지 모델 best.pt (박스 없는 사진·사고 영역용)")
    ap.add_argument("--coco", default="yolo26s.pt", help="CCTV·지면 시점용 일반 모델. 'none'이면 안 씀")
    ap.add_argument("--conf", type=float, default=0.25, help="낮추면 차를 덜 놓치지만 0번(버림)을 더 눌러야 함")
    ap.add_argument("--auto-normal", action="store_true", help="이 폴더의 차는 전부 정상 (사고 없는 사진)")
    ap.add_argument("--sample", type=int, default=0, help="사진 N장만 무작위로 (0=전부)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-size", type=int, default=24, help="박스 긴 변이 이 픽셀보다 작으면 버림")
    ap.add_argument("--pad", type=float, default=DEFAULT_PAD)
    ap.add_argument("--max-side", type=int, default=480, help="저장 크롭 최대 크기 (용량 절약)")
    ap.add_argument("--out", default="crops")
    ap.add_argument("--device", default=None)
    ap.add_argument("--no-area-fallback", action="store_true",
                    help="끄면: 사고 영역 안에서 차를 하나도 못 찾았을 때 영역 자체를 크롭으로 넣지 않음")
    ap.add_argument("--replace", action="store_true",
                    help="이 출처를 이미 뽑았으면 지우고 다시 뽑음 (사람이 분류한 것이 있으면 멈춤)")
    a = ap.parse_args()

    src = Path(a.src)
    if not src.is_dir():
        raise SystemExit(f"폴더가 없음: {src}")
    name = a.name or re.sub(r"[^0-9A-Za-z]+", "_", "_".join(src.parts[-2:] if src.parent.name.lower() != "raw" else src.parts[-1:])).strip("_")
    out = Path(a.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    done_srcs, seen_hash = load_existing(out)
    if name in done_srcs:
        if not a.replace:
            raise SystemExit(f"'{name}'은 이미 뽑았음. 다시 뽑으려면 --replace (또는 --name을 바꿀 것)")
        remove_source(out, name)
        done_srcs, seen_hash = load_existing(out)

    # 클래스 역할
    ys = sorted(src.rglob("data.yaml"))
    roles = {}
    if ys:
        names = yaml.safe_load(ys[0].read_text(encoding="utf-8")).get("names", {})
        names = dict(enumerate(names)) if isinstance(names, list) else {int(k): str(v) for k, v in names.items()}
        roles = {i: role_of(n) for i, n in names.items()}
        print(f"[{name}] data.yaml 클래스 → 역할:")
        for i, n in names.items():
            print(f"    {i}: {n:<20} → {roles[i]}")
        print("    (역할이 틀렸으면 멈추고 알려줘)")
    else:
        print(f"[{name}] data.yaml 없음 → 탐지 모델로 차를 찾음" + (" (전부 자동 정상)" if a.auto_normal else ""))

    need_det = (not ys) or any(r == "area" for r in roles.values())
    det = None
    if need_det:
        paths = list(a.det) + ([] if a.coco.lower() == "none" else [a.coco])
        if not paths:
            raise SystemExit("이 데이터셋은 탐지 모델이 필요함: --det <1번 모델 best.pt>")
        det = Detectors(paths, a.conf, a.device or pick_device())

    files = sorted(p for p in src.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXT)
    if ys:
        files = [p for p in files if "images" in p.parts]
    # Roboflow 증강 사본(같은 원본에서 나온 .rf.xxx)은 하나만
    by_base = {}
    for p in files:
        by_base.setdefault(RF_TAIL.sub("", p.stem), p)
    files = sorted(by_base.values())
    if a.sample and len(files) > a.sample:
        files = sorted(random.Random(a.seed).sample(files, a.sample))
        print(f"무작위 {a.sample}장 사용 (seed {a.seed})")
    print(f"사진 {len(files)}장 처리 시작")

    man_new = not (out / "manifest.csv").exists()
    lab_new = not (out / "labels.csv").exists()
    fm = open(out / "manifest.csv", "a", newline="", encoding="utf-8")
    fl = open(out / "labels.csv", "a", newline="", encoding="utf-8")
    wm, wl = csv.writer(fm), csv.writer(fl)
    if man_new:
        wm.writerow(MAN_COLS)
    if lab_new:
        wl.writerow(["crop", "label", "by"])

    stats = {"area": 0, "images": 0, "dup": 0, "unreadable": 0, "small": 0, "human": 0, "auto": 0, "dataset": 0, "no_car": 0}
    for n_img, p in enumerate(files):
        im = imread(p)
        if im is None:
            stats["unreadable"] += 1
            continue
        hsh = dhash(im)
        if hsh in seen_hash:  # 다른 데이터셋·같은 데이터셋에 이미 있는 같은 그림
            stats["dup"] += 1
            continue
        seen_hash.add(hsh)
        stats["images"] += 1
        h, w = im.shape[:2]

        cars = []  # (box, origin, in_area, label_or_None, conf)
        if ys:
            ann = read_yolo(find_label(p), w, h)
            areas = [b for c, b in ann if roles.get(c) == "area"]
            given = [(b, roles.get(c)) for c, b in ann if roles.get(c) in ("vehicle", "normal", "overturned")]
            for b, r in given:
                ia = any(center_in(b, ar) for ar in areas)
                cars.append((b, "given", ia, r if r in ("normal", "overturned") else None, ""))
            if det is not None and areas:
                area_only = not any(r == "vehicle" for r in roles.values())
                for b, c in det(im):
                    if all(iou(b, g) <= 0.3 for g, _ in given):
                        inside = any(center_in(b, ar) for ar in areas)
                        # 차 박스가 원래 있는 데이터셋은 영역 안만 보충. 사고 영역만 있는 데이터셋(AccidentDetection-9k)은 밖도
                        if inside or area_only:
                            cars.append((b, "det", inside, None, f"{c:.2f}"))
            if not a.no_area_fallback:
                # 사고 영역 안에서 차를 하나도 못 찾음 = 탐지 모델이 부서지거나 뒤집힌 차를 놓쳤을 가능성.
                # 영역 자체를 크롭으로 넣고 사람이 판단 (차 여러 대가 섞여 판단이 안 되면 0)
                for ar in areas:
                    if not any(ia and center_in(b, ar) for b, _, ia, _, _ in cars):
                        cars.append((ar, "area", True, None, ""))
        else:
            for b, c in det(im):
                cars.append((b, "det", None, None, f"{c:.2f}"))
        if not cars:
            stats["no_car"] += 1

        rel = p.as_posix()
        for k, (b, origin, ia, lab, c) in enumerate(cars):
            if max(b[2] - b[0], b[3] - b[1]) < a.min_size:
                stats["small"] += 1
                continue
            crop = crop_square(im, b, pad=a.pad)
            if crop.shape[0] > a.max_side:
                crop = cv2.resize(crop, (a.max_side, a.max_side), interpolation=cv2.INTER_AREA)
            cname = f"{name}__{n_img:05d}_{k:02d}.jpg"
            imwrite(out / "images" / cname, crop)
            wm.writerow([cname, name, rel, hsh, *(f"{t:.1f}" for t in b), origin,
                         "" if ia is None else int(ia), c])
            if lab is not None:
                wl.writerow([cname, lab, "dataset"])
                stats["dataset"] += 1
            elif a.auto_normal or ia is False:  # 사고 영역 밖 = 정상으로 가정 (나중에 표본 검수)
                wl.writerow([cname, "normal", "auto"])
                stats["auto"] += 1
            else:
                stats["human"] += 1
                stats["area"] += origin == "area"
        if (n_img + 1) % 100 == 0:
            print(f"  {n_img + 1}/{len(files)}장")
            fm.flush(); fl.flush()
    fm.close(); fl.close()

    print(f"\n[{name}] 완료")
    print(f"  사용한 사진 {stats['images']}장 (중복 건너뜀 {stats['dup']}, 못 읽음 {stats['unreadable']}, 차 없음 {stats['no_car']})")
    print(f"  크롭: 사람이 분류할 것 {stats['human']} / 자동 정상 {stats['auto']} / 데이터셋 라벨 {stats['dataset']}  (너무 작아 버림 {stats['small']})")
    if stats["area"]:
        print(f"  그중 사고 영역 통째 크롭 {stats['area']}개 (안에서 차를 못 찾은 영역)")
    print("  다음: python sort_crops.py")


if __name__ == "__main__":
    main()
