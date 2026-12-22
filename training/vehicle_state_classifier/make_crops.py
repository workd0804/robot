"""사고 장면 이미지 + YOLO 박스 라벨 → 차량 상태 분류용 자른 이미지 (문서 2.3).

입력 (Roboflow / CVAT에서 'YOLO' 형식으로 내보낸 것):
    <src>/**/images/*.jpg
    <src>/**/labels/*.txt      한 줄 = "클래스 cx cy w h" (0~1 정규화)
    Roboflow의 train/valid/test 폴더가 있어도 **무시하고 장면 단위로 다시 나눈다**.
    (Roboflow는 이미지 단위로 무작위 분할하고, 증강 복사본도 만들어서 그대로 쓰면 test가 오염된다.)

클래스 번호 → 상태 이름은 --class-map 으로 지정한다 (기본 "0:normal,1:damaged,2:overturned").
다른 공개 데이터의 라벨을 가져올 때는 예: --class-map "0:damaged,1:normal,2:-"  ('-'는 버림)

출력:
    <out>/{train,val,test}/{normal,damaged,overturned}/*.jpg
    <out>/manifest.csv     자른 이미지마다 원본·장면·분할·박스 기록
    <out>/summary.txt      분할×클래스 개수

장면(그룹) 단위 분할 (문서 0.3, 2.3-4):
    같은 사고 장면에서 나온 이미지는 같은 분할에만 들어간다.
    기본 장면 이름 = 파일 이름에서 Roboflow 꼬리(_jpg.rf.xxxx)를 뗀 것 (같은 원본의 증강 복사본이 한 장면이 됨).
    그다음 그림 지문이 비슷한 이미지(연속 프레임, 거의 같은 사진)를 같은 장면으로 합친다 (--sim-dist).
    파일 이름 끝 숫자로 묶는 방식은 IMG_1234 같은 이름을 모두 한 장면으로 만들어 기본에서 뺐다 (--group-regex로 선택).
    여러 데이터셋에 중복으로 올라온 같은 그림은 한 번만 쓴다 (--no-dedupe로 끔).
    더 정확히 하려면 --groups groups.csv (열: image,group) 로 직접 지정한다.
"""
from __future__ import annotations

import argparse
import csv
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import cv2

from common import CLASSES, DEFAULT_PAD, DANGER, crop_square

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
# import_labeled.py → CVAT 검수용 특수 라벨 (data.yaml 이름으로 읽을 때만)
SPECIAL = {"check": "__check__", "oblique_view": "__oblique__"}
SPLITS = ("train", "val", "test")
RF_TAIL = re.compile(r"(_jpg|_jpeg|_png|_bmp|_webp)?\.rf\.[0-9a-zA-Z]+$")  # Roboflow 내보내기 꼬리


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, action="append",
                    help="YOLO 형식 데이터 폴더 (images/, labels/ 포함). 여러 번 줄 수 있음")
    ap.add_argument("--out", default="data/vehicle_state")
    ap.add_argument("--class-map", action="append", default=None,
                    help='--src마다 하나씩 (순서대로). 하나만 주면 모든 --src에 적용. 안 주면 각 src의 data.yaml '
                         '클래스 이름(normal/damaged/overturned)을 쓰고, data.yaml이 없으면 "0:normal,1:damaged,2:overturned". '
                         '여러 --src 중 일부만 data.yaml을 쓰려면 그 자리에 "auto"')
    ap.add_argument("--no-dedupe", action="store_true",
                    help="같은 그림(여러 데이터셋에 중복으로 올라온 이미지)을 한 번만 쓰는 기능 끄기")
    ap.add_argument("--groups", default=None, help="image,group 열을 가진 CSV (선택)")
    ap.add_argument("--group-regex", default=None,
                    help="파일 이름(Roboflow 꼬리 제거 후)에서 지워서 장면 이름을 만드는 정규식. 예: 영상 프레임이면 "
                         "'[_\\-]?(frame)?\\d+$'. 기본은 쓰지 않음 (IMG_1234 같은 이름이 한 장면으로 묶이는 문제)")
    ap.add_argument("--sim-dist", type=int, default=10,
                    help="그림 지문(64비트) 차이가 이 값 이하인 이미지는 같은 장면으로 묶음 (연속 프레임·비슷한 사진). "
                         "0이면 끔")
    ap.add_argument("--ratios", default="0.7,0.15,0.15", help="train,val,test 비율 (장면 단위)")
    ap.add_argument("--pad", type=float, default=DEFAULT_PAD)
    ap.add_argument("--min-size", type=int, default=24, help="박스 긴 변이 이 픽셀보다 작으면 버림")
    ap.add_argument("--max-normal-ratio", type=float, default=0,
                    help="train에서 정상 수를 (파손+전복)×이 값 이하로 줄임. 0이면 줄이지 않음. val/test는 그대로")
    ap.add_argument("--jitter", type=int, default=0,
                    help="train 박스마다 위치·크기를 흔든 복사본 개수. 1번 모델 박스가 사람 박스보다 부정확한 것에 대비")
    ap.add_argument("--rot90", action="store_true",
                    help="train의 **탑뷰** 사진에만 90/180/270도 회전 복사본 추가 (Ultralytics 분류 학습에는 회전 증강이 없음). "
                         "비스듬한 사진은 돌리면 바퀴가 위로 가 '가짜 전복'처럼 보이므로 돌리지 않는다")
    ap.add_argument("--oblique-in-eval", action="store_true",
                    help="비스듬한 사진도 val/test에 넣음 (기본: train에만). 탑뷰 사진이 너무 적어 val/test를 못 만들 때만")
    ap.add_argument("--drop-oblique", action="store_true",
                    help="oblique_view 표시가 있는 사진(비스듬한 시점)을 아예 빼기 (실험 A: 탑뷰만)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--clear", action="store_true", help="출력 폴더의 기존 자른 이미지 삭제")
    return ap.parse_args()


def parse_class_map(s: str) -> dict[int, str | None]:
    m = {}
    for part in s.split(","):
        k, v = part.split(":")
        v = v.strip()
        if v != "-" and v not in CLASSES:
            raise SystemExit(f"--class-map: '{v}'는 {CLASSES} 또는 '-' 이어야 함")
        m[int(k)] = None if v == "-" else v
    return m


def class_map_from_yaml(src: Path) -> dict[int, str | None]:
    """--class-map이 없을 때: src의 data.yaml 클래스 이름이 normal/damaged/overturned이면 그대로 쓴다.
    (prelabel.py → CVAT 검수 → 내보낸 데이터). 다른 이름이 있으면 멈추고 --class-map을 요구한다."""
    import yaml
    ys = sorted(src.rglob("data.yaml"))
    if not ys:
        print(f"{src}: data.yaml 없음 → 기본 class-map 0:normal,1:damaged,2:overturned")
        return parse_class_map("0:normal,1:damaged,2:overturned")
    names = yaml.safe_load(ys[0].read_text(encoding="utf-8")).get("names", {})
    if isinstance(names, list):
        names = dict(enumerate(names))
    names = {int(k): str(v).strip().lower() for k, v in names.items()}
    names = {k: (None if v == "accident_area" else SPECIAL.get(v, v)) for k, v in names.items()}
    bad = {k: v for k, v in names.items() if v is not None and v not in CLASSES and v not in SPECIAL.values()}
    if bad:
        raise SystemExit(f"{ys[0]}의 클래스 {names} 중 {bad}는 정상/파손/전복이 아님 → "
                         f'--class-map으로 지정할 것 (예: "0:overturned,1:normal,2:-")')
    print(f"{src}: data.yaml 클래스 이름으로 class-map 사용 {names}")
    return names


def find_pairs(src: Path):
    """이미지와 같은 이름의 라벨 파일 쌍을 찾는다 (images/ ↔ labels/)."""
    pairs = []
    for img in sorted(src.rglob("*")):
        if img.suffix.lower() not in IMG_EXT or "images" not in img.parts:
            continue
        parts = list(img.parts)
        i = len(parts) - 1 - parts[::-1].index("images")
        parts[i] = "labels"
        lbl = Path(*parts).with_suffix(".txt")
        pairs.append((img, lbl if lbl.exists() else None))
    return pairs


def read_boxes(lbl: Path | None, cmap, w, h):
    boxes = []
    if lbl is None:
        return boxes
    for line in lbl.read_text().splitlines():
        v = line.split()
        if len(v) < 5:
            continue
        c = int(float(v[0]))
        if c not in cmap:
            raise SystemExit(f"{lbl}: 클래스 {c}가 --class-map에 없음")
        name = cmap[c]
        if name is None:
            continue
        if len(v) > 5:  # 세그멘테이션 다각형 → 감싸는 박스
            xs = [float(t) for t in v[1::2]]
            ys = [float(t) for t in v[2::2]]
            x1, x2, y1, y2 = min(xs) * w, max(xs) * w, min(ys) * h, max(ys) * h
        else:
            cx, cy, bw, bh = (float(t) for t in v[1:5])
            x1, y1, x2, y2 = (cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h
        boxes.append((name, (x1, y1, x2, y2)))
    return boxes


def dhash(im) -> int:
    """작게 줄인 밝기 차이로 만든 64비트 지문. 다시 저장·크기 변경된 같은 그림을 찾는 데 쓴다."""
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) if im.ndim == 3 else im
    s = cv2.resize(g, (9, 8), interpolation=cv2.INTER_AREA)
    bits = (s[:, 1:] > s[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def group_of(img: Path, regex, table):
    if table is not None:
        g = table.get(img.name) or table.get(img.stem)
        if g is None:
            raise SystemExit(f"--groups CSV에 {img.name}이 없음")
        return g
    stem = RF_TAIL.sub("", img.stem)
    return (regex.sub("", stem) or stem) if regex else stem


def merge_similar(items, hashes, max_dist):
    """그림 지문이 비슷한 이미지끼리 같은 장면으로 합친다 (union-find).
    파일 이름이 제각각이어도 같은 영상의 이웃 프레임이 train·test로 갈라지지 않게 한다."""
    groups = sorted({g for _, g, _ in items})
    parent = {g: g for g in groups}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    hs = [(h, g) for h, (_, g, _) in zip(hashes, items)]
    merged = 0
    for i in range(len(hs)):
        hi, gi = hs[i]
        for j in range(i + 1, len(hs)):
            hj, gj = hs[j]
            if (hi ^ hj).bit_count() <= max_dist:
                ri, rj = find(gi), find(gj)
                if ri != rj:
                    parent[rj] = ri
                    merged += 1
    return [(p, find(g), b) for p, g, b in items], merged


def split_groups(group_counts: dict[str, Counter], ratios, seed):
    """위험 클래스(파손·전복)가 각 분할에 비율대로 들어가도록 장면을 나눈다.

    위험 차량이 많은 장면부터, 목표 대비 가장 모자란 분할에 넣는다 (탐욕 방식).
    """
    rng = random.Random(seed)
    groups = list(group_counts)
    rng.shuffle(groups)  # 동점일 때 순서를 seed로 고정
    groups.sort(key=lambda g: -sum(group_counts[g][c] for c in DANGER))
    tot = Counter()
    for g in groups:
        tot.update(group_counts[g])
    have = {s: Counter() for s in SPLITS}
    assign = {}
    for g in groups:
        def deficit(s):
            r = ratios[SPLITS.index(s)]
            d = 0.0
            for c in CLASSES:
                if tot[c]:
                    d += (r - have[s][c] / tot[c]) * (3 if c in DANGER else 1)
            return d
        s = max(SPLITS, key=deficit)
        assign[g] = s
        have[s].update(group_counts[g])
    return assign


def jitter_box(box, rng, amt=0.1):
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    dx, dy = rng.uniform(-amt, amt) * bw, rng.uniform(-amt, amt) * bh
    s = rng.uniform(1 - amt, 1 + amt)
    cx, cy = (x1 + x2) / 2 + dx, (y1 + y2) / 2 + dy
    return (cx - bw * s / 2, cy - bh * s / 2, cx + bw * s / 2, cy + bh * s / 2)


def main():
    a = parse_args()
    srcs, out = [Path(x) for x in a.src], Path(a.out)
    if a.class_map:
        cms = a.class_map * len(srcs) if len(a.class_map) == 1 else a.class_map
        if len(cms) != len(srcs):
            raise SystemExit(f"--src {len(srcs)}개, --class-map {len(cms)}개: 개수를 맞추거나 하나만 줄 것")
        # "auto" = 그 src의 data.yaml 이름을 읽음 (CVAT 검수 결과처럼 check/oblique_view가 있는 데이터)
        cmaps = [class_map_from_yaml(s) if c.strip().lower() == "auto" else parse_class_map(c)
                 for s, c in zip(srcs, cms)]
    else:
        cmaps = [class_map_from_yaml(s) for s in srcs]
    ratios = [float(x) for x in a.ratios.split(",")]
    assert len(ratios) == 3 and abs(sum(ratios) - 1) < 1e-6, "--ratios 합은 1"
    regex = re.compile(a.group_regex, re.IGNORECASE) if a.group_regex else None
    table = None
    if a.groups:
        with open(a.groups, newline="", encoding="utf-8") as f:
            table = {r["image"]: r["group"] for r in csv.DictReader(f)}

    pairs = []  # (img, lbl, cmap)
    for src, cmap in zip(srcs, cmaps):
        ps = find_pairs(src)
        if not ps:
            raise SystemExit(f"{src} 아래에 images/ 폴더의 이미지가 없음")
        print(f"{src}: 이미지 {len(ps)}장, class-map {cmap}")
        pairs += [(i, l, cmap) for i, l in ps]

    # 1) 박스 읽기 (이미지 크기 필요)
    items = []  # (img_path, group, [(name, box)])
    skipped_small, no_label, dup = 0, 0, 0
    seen = {}
    hashes = []
    unchecked, oblique_imgs, n_oblique = [], set(), 0
    for img_p, lbl_p, cmap in pairs:
        if lbl_p is None:
            no_label += 1
        im = cv2.imread(str(img_p))
        if im is None:
            print(f"[경고] 읽을 수 없는 이미지: {img_p}")
            continue
        k = dhash(im)
        if not a.no_dedupe:
            if k in seen:
                dup += 1
                continue
            seen[k] = img_p
        h, w = im.shape[:2]
        boxes = []
        oblique = False
        for name, b in read_boxes(lbl_p, cmap, w, h):
            if name == "__oblique__":
                oblique = True
                continue
            if name == "__check__":
                unchecked.append(img_p.name)
                continue
            if max(b[2] - b[0], b[3] - b[1]) < a.min_size:
                skipped_small += 1
                continue
            boxes.append((name, b))
        if oblique:
            n_oblique += 1
            if a.drop_oblique:
                continue
            oblique_imgs.add(img_p)
        items.append((img_p, group_of(img_p, regex, table), boxes))
        hashes.append(k)

    if unchecked:
        raise SystemExit(f"검수가 끝나지 않음: 'check' 박스가 {len(unchecked)}개 남아 있음 "
                         f"(예: {sorted(set(unchecked))[:5]}). CVAT에서 normal/damaged/overturned로 바꾼 뒤 다시 내보낼 것")

    if table is None and a.sim_dist > 0:
        items, merged = merge_similar(items, hashes, a.sim_dist)
        print(f"비슷한 그림끼리 장면 합치기: {merged}번 합침 (--sim-dist {a.sim_dist})")

    # 2) 장면 단위 분할
    # 비스듬한 사진(oblique_view)이 들어 있는 장면은 train에만 넣고, val/test는 탑뷰 장면으로만 만든다
    #   (실제 입력은 위에서 본 차량이므로 평가 점수가 그 조건을 대표해야 함)
    obl_groups = {g for p, g, _ in items if p in oblique_imgs}
    gcount = defaultdict(Counter)
    for _, g, boxes in items:
        if g not in obl_groups:
            gcount[g].update(n for n, _ in boxes)
    assign = split_groups(gcount, ratios, a.seed)
    if a.oblique_in_eval:
        gcount = defaultdict(Counter)
        for _, g, boxes in items:
            gcount[g].update(n for n, _ in boxes)
        assign = split_groups(gcount, ratios, a.seed)
    else:
        for g in obl_groups:
            assign[g] = "train"
    if n_oblique:
        print(f"비스듬한 사진(oblique_view) {n_oblique}장: " +
              ("제외함 (--drop-oblique)" if a.drop_oblique else
               "train·val·test 모두에 섞음 (--oblique-in-eval)" if a.oblique_in_eval else
               f"train에만 넣음 (장면 {len(obl_groups)}개)"))

    # 3) train 정상 줄이기 대상 고르기
    rng = random.Random(a.seed)
    keep_normal = None
    if a.max_normal_ratio > 0:
        train_normals = [(i, j) for i, (_, g, bs) in enumerate(items) if assign[g] == "train"
                         for j, (n, _) in enumerate(bs) if n == "normal"]
        n_danger = sum(1 for _, g, bs in items if assign[g] == "train" for n, _ in bs if n in DANGER)
        cap = int(n_danger * a.max_normal_ratio)
        if len(train_normals) > cap:
            keep_normal = set(rng.sample(train_normals, cap))

    # 4) 자르고 저장
    if a.clear and out.exists():
        for p in out.rglob("*.jpg"):
            p.unlink()
    for s in SPLITS:
        for c in CLASSES:
            (out / s / c).mkdir(parents=True, exist_ok=True)

    counts = {s: Counter() for s in SPLITS}
    vcounts = {s: Counter() for s in SPLITS}
    rows = []
    for i, (img_p, g, boxes) in enumerate(items):
        if not boxes:
            continue
        s = assign[g]
        view = "oblique" if img_p in oblique_imgs else "top"
        im = cv2.imread(str(img_p))
        for j, (name, b) in enumerate(boxes):
            if name == "normal" and s == "train" and keep_normal is not None and (i, j) not in keep_normal:
                continue
            variants = [("", b)]
            if s == "train":
                variants += [(f"_j{k}", jitter_box(b, rng)) for k in range(a.jitter)]
            for tag, bb in variants:
                crop = crop_square(im, bb, a.pad)
                rots = [(0, crop)]
                if s == "train" and a.rot90 and view == "top":
                    rots += [(90, cv2.rotate(crop, cv2.ROTATE_90_CLOCKWISE)),
                             (180, cv2.rotate(crop, cv2.ROTATE_180)),
                             (270, cv2.rotate(crop, cv2.ROTATE_90_COUNTERCLOCKWISE))]
                for deg, c_img in rots:
                    fn = f"{img_p.stem}_{j:03d}{tag}" + (f"_r{deg}" if deg else "") + ".jpg"
                    dst = out / s / name / fn
                    cv2.imwrite(str(dst), c_img, [cv2.IMWRITE_JPEG_QUALITY, 95])
                    counts[s][name] += 1
                    if deg == 0 and not tag:
                        vcounts[s][(view, name)] += 1
                    rows.append([dst.relative_to(out).as_posix(), str(img_p), g, s, name,
                                 *[round(v, 1) for v in bb], tag.strip("_") or "orig", deg, view])

    with open(out / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["crop", "source", "group", "split", "class", "x1", "y1", "x2", "y2", "jitter", "rot", "view"])
        wr.writerows(rows)

    n_groups = Counter(assign.values())
    lines = [f"원본 이미지 {len(items)}장, 장면 {len(assign)}개, 라벨 없는 이미지 {no_label}장, "
             f"작아서 버린 박스 {skipped_small}개, 중복이라 건너뛴 이미지 {dup}장",
             f"설정: pad={a.pad} min_size={a.min_size} max_normal_ratio={a.max_normal_ratio} "
             f"jitter={a.jitter} rot90={a.rot90} seed={a.seed}",
             "", f"{'분할':6s} {'장면':>5s} " + " ".join(f"{c:>11s}" for c in CLASSES)]
    for s in SPLITS:
        lines.append(f"{s:6s} {n_groups[s]:5d} " + " ".join(f"{counts[s][c]:11d}" for c in CLASSES))
    if any(v[("oblique", c)] for v in vcounts.values() for c in CLASSES):
        lines += ["", "시점별 원본 차량 수 (복사본 제외)   " + " ".join(f"{c:>11s}" for c in CLASSES)]
        for s in SPLITS:
            for view in ("top", "oblique"):
                lines.append(f"{s:6s} {view:8s}" + " " * 21 + " ".join(f"{vcounts[s][(view, c)]:11d}" for c in CLASSES))
    if len(assign) < 10:
        lines.append(f"[경고] 장면이 {len(assign)}개뿐. 파일 이름 규칙이 맞지 않아 여러 장면이 하나로 묶였을 수 있음 "
                     "→ manifest.csv의 group 열을 확인하고 필요하면 --groups CSV로 지정")
    for s in ("val", "test"):
        empty = [c for c in CLASSES if counts[s][c] == 0]
        if empty:
            lines.append(f"[경고] {s}에 {empty} 이미지가 없음 → 그 클래스 Recall을 잴 수 없음. 데이터 추가 필요")
    text = "\n".join(lines)
    (out / "summary.txt").write_text(text + "\n", encoding="utf-8")
    print(text)
    print(f"\n저장: {out.resolve()}")


if __name__ == "__main__":
    main()
