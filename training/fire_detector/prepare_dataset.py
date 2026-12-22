"""3번 모델 데이터 준비: D-Fire → data/fire/ (YOLO 형식, fire=0 / smoke=1).

D-Fire는 자동 다운로드가 안 된다 (OneDrive). https://github.com/gaiasd/DFireDataset 에서 두 가지를 받는다.
  ① "D-Fire dataset (only images and labels)"  → 이미지·라벨 본체. 압축을 풀어 --src 로 넘긴다.
  ② "Training, validation and test sets"       → 이미지 없이 파일 이름 목록(txt)만 들어 있음.
                                                  압축을 푼 "Data splitting" 폴더를 --splits 로 넘긴다.

    # 원본 클래스 번호를 눈으로 확인할 그림만 만들기 (파일은 안 씀)
    python prepare_dataset.py --src raw\\D-Fire --splits "raw\\Data splitting" --preview 20 --dry-run

    # 추천: VisDrone(1번 모델 데이터)을 '화재 없음' 이미지로 추가 (위에서 본 빨간 차·흰 차 오탐 방지)
    python prepare_dataset.py --src raw\\D-Fire --splits "raw\\Data splitting" --neg-root ..\\vehicle_detector\\data\\vehicle_visdrone\\images

하는 일
  1) 분할: --splits 가 있으면 공식 목록(dfire_train.txt 17,221 / dfire_test.txt 4,306)을 따른다.
     없으면 경로 속 train/val/test 폴더 이름을 쓴다.
     공식 val은 없다 (5-fold 목록의 valid는 train에서 무작위로 뽑은 것). 그래서 val은 train에서 떼어 낸다:
       --val-mode block (기본): 파일 이름 접두어(AoF, WEB, PublicDataset)별로 **번호가 가장 큰 10%**를 val로.
         공식 test가 바로 이 방식(번호 뒤쪽 한 덩어리)으로 나뉘어 있어서 같은 규칙을 따른다.
         AoF 등이 감시 영상 프레임이면 무작위로 나눌 때 옆 프레임이 train·val에 섞여 val 점수가 과장된다.
       --val-mode random: 무작위 10% (seed 고정).
  2) 원본 클래스 번호가 fire인지 smoke인지를 **박스 수로 자동 판단**한다
     (README: fire 14,692개 / smoke 11,865개). 애매하면 멈추고 --fire-id를 요구한다.
  3) 라벨을 우리 번호(fire=0, smoke=1)로 바꿔 쓴다. 이미지는 하드링크 → 심볼릭 링크 → 복사 순으로 시도.
  4) --neg-root를 주면 VisDrone train/val 이미지 일부를 빈 라벨로 train/val에 넣고,
     VisDrone test 이미지는 data/fire/aerial_negatives/ 에 따로 둔다 (오탐률 측정 전용, test 점수에는 안 섞음).
  5) data/fire/fire.yaml 과 data/fire/prepare_report.txt 를 만든다.
"""
from __future__ import annotations

import argparse
import os
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

from common import DFIRE_BOXES, IMG_EXT, NAMES

SPLIT_ALIASES = {"train": "train", "val": "val", "valid": "val", "validation": "val", "test": "test"}


# ---------------------------------------------------------------- 원본 찾기
def find_label(img: Path) -> Path | None:
    """YOLO 관례: .../images/xxx.jpg ↔ .../labels/xxx.txt. 같은 폴더의 xxx.txt도 허용."""
    parts = list(img.parts)
    for i in range(len(parts) - 1, -1, -1):
        if parts[i].lower() == "images":
            cand = Path(*parts[:i], "labels", *parts[i + 1:]).with_suffix(".txt")
            if cand.exists():
                return cand
    cand = img.with_suffix(".txt")
    return cand if cand.exists() else None


def split_of(path: Path, root: Path) -> str:
    for part in path.relative_to(root).parts[:-1]:
        s = SPLIT_ALIASES.get(part.lower())
        if s:
            return s
    return "all"


def collect(src: Path):
    items = defaultdict(list)  # split -> [(img, label or None)]
    for img in sorted(src.rglob("*")):
        if img.suffix.lower() in IMG_EXT and img.is_file():
            items[split_of(img, src)].append((img, find_label(img)))
    return items


def read_boxes(label: Path | None):
    """[(cls, xc, yc, w, h)]. 형식이 이상한 줄은 버리고 개수를 센다."""
    if label is None:
        return [], []
    boxes, bad = [], []
    for line in label.read_text(encoding="utf-8", errors="ignore").splitlines():
        v = line.split()
        if not v:
            continue
        try:
            c = int(float(v[0]))
            xc, yc, w, h = map(float, v[1:5])
        except (ValueError, IndexError):
            bad.append(line)
            continue
        if len(v) != 5 or not (0 <= xc <= 1 and 0 <= yc <= 1 and 0 < w <= 1 and 0 < h <= 1):
            bad.append(line)
            continue
        boxes.append((c, xc, yc, w, h))
    return boxes, bad


# ---------------------------------------------------------------- 분할
def name_key(path: Path):
    """'AoF00123.jpg' → ('AoF', 123). 번호가 없으면 (이름, -1)."""
    import re
    m = re.match(r"^(.*?)(\d+)$", path.stem)
    return (m.group(1), int(m.group(2))) if m else (path.stem, -1)


def kind_of(label: Path | None) -> str:
    """라벨 속 원본 클래스 번호 조합. 'none' / '0' / '1' / '0+1' 등."""
    ids = sorted({c for c, *_ in read_boxes(label)[0]})
    return "+".join(map(str, ids)) if ids else "none"


def apply_split_lists(items, splits_dir: Path, log):
    """공식 파일 이름 목록으로 분할을 다시 정한다."""
    def read_list(name):
        f = next(iter(sorted(splits_dir.rglob(name))), None)
        if f is None:
            raise SystemExit(f"{splits_dir} 안에 {name} 이 없음")
        return {l.strip().replace("\\", "/").split("/")[-1].lower()
                for l in f.read_text(encoding="utf-8", errors="ignore").splitlines() if l.strip()}
    lists = {"train": read_list("dfire_train.txt"), "test": read_list("dfire_test.txt")}
    if lists["train"] & lists["test"]:
        raise SystemExit("공식 train·test 목록이 겹침. 목록 파일을 확인할 것")
    allpairs = [p for v in items.values() for p in v]
    seen, out, unlisted = set(), defaultdict(list), 0
    for img, lab in allpairs:
        key = img.name.lower()
        if key in seen:
            continue  # 같은 이름이 두 번(압축을 두 번 푼 경우 등) → 한 번만
        seen.add(key)
        for s, names in lists.items():
            if key in names:
                out[s].append((img, lab))
                break
        else:
            unlisted += 1
    for s, names in lists.items():
        missing = len(names) - len(out[s])
        log(f"공식 {s} 목록 {len(names):,}장 중 찾은 이미지 {len(out[s]):,}장" + (f"  ! 못 찾은 {missing:,}장" if missing else ""))
    if unlisted:
        log(f"! 목록에 없는 이미지 {unlisted:,}장은 제외함")
    return dict(out)


def split_val(train, val_frac, mode, rng, log):
    if mode == "random":
        tr = list(train)
        rng.shuffle(tr)
        nv = max(1, int(len(tr) * val_frac))
        log(f"val: train에서 무작위 {nv}장({val_frac:.0%})")
        log("  주의: 같은 영상의 연속 프레임이 train·val에 섞이면 val 점수가 과장될 수 있음")
        return tr[nv:], tr[:nv]
    # (접두어, 사진 종류)마다 번호 뒤쪽 val_frac을 뗀다.
    # 접두어만으로 떼면 번호 뒤쪽에 특정 종류(예: 연기만)가 몰려 val 구성이 train과 달라진다 (2026-11-06 실제로 발생).
    groups = defaultdict(list)
    for p in train:
        groups[(name_key(p[0])[0], kind_of(p[1]))].append(p)
    tr, va = [], []
    log("val (접두어 × 원본 클래스 조합별 번호 뒤쪽):")
    for (g, k), ps in sorted(groups.items()):
        ps.sort(key=lambda p: name_key(p[0])[1])
        nv = int(round(len(ps) * val_frac))
        tr += ps[:len(ps) - nv]
        va += ps[len(ps) - nv:]
        log(f"  {g:14s} {k:5s} {len(ps):6,}장 중 {nv:5,}장" + (f" ({name_key(ps[len(ps) - nv][0])[1]}번부터)" if nv else ""))
    return tr, va


def make_splits(items, val_frac, test_frac, seed, log, val_mode="block"):
    rng = random.Random(seed)
    items = {k: list(v) for k, v in items.items()}
    if "all" in items and not any(k in items for k in ("train", "val", "test")):
        log("! train/val/test 폴더를 찾지 못함 → 전체를 무작위로 나눔")
        allv = items.pop("all")
        rng.shuffle(allv)
        nt = int(len(allv) * test_frac)
        items["test"], items["train"] = allv[:nt], allv[nt:]
    elif "all" in items:
        log(f"! 분할 폴더 밖 이미지 {len(items['all'])}장은 제외함")
        items.pop("all")
    if "test" not in items:
        raise SystemExit("test 분할이 없음. 발표용 숫자를 낼 수 없으므로 멈춤 (문서 0.3)")
    if "val" not in items:
        items["train"], items["val"] = split_val(items["train"], val_frac, val_mode, rng, log)
    return items


# ---------------------------------------------------------------- 클래스 번호
def decide_fire_id(counts: Counter, fire_id_arg, log) -> int:
    ids = sorted(counts)
    log(f"원본 클래스 번호별 박스 수: {dict(sorted(counts.items()))}")
    log(f"  (README 기준 fire {DFIRE_BOXES['fire']:,} / smoke {DFIRE_BOXES['smoke']:,})")
    if fire_id_arg is not None:
        log(f"--fire-id {fire_id_arg} 사용 (자동 판단 생략)")
        return fire_id_arg
    if len(ids) != 2:
        raise SystemExit(f"원본 클래스가 2개가 아님: {ids}. --fire-id 로 지정할 것")
    a, b = ids
    # 두 가지 배정 중 README 박스 수와 더 가까운 쪽을 고른다
    err_a = abs(counts[a] - DFIRE_BOXES["fire"]) + abs(counts[b] - DFIRE_BOXES["smoke"])
    err_b = abs(counts[b] - DFIRE_BOXES["fire"]) + abs(counts[a] - DFIRE_BOXES["smoke"])
    ratio = max(counts[a], counts[b]) / max(min(counts[a], counts[b]), 1)
    if ratio < 1.08:
        raise SystemExit("두 클래스 박스 수가 너무 비슷해 자동 판단 불가. --preview 그림을 보고 --fire-id 지정")
    fid = a if err_a < err_b else b
    log(f"→ 자동 판단: 원본 {fid} = fire, 원본 {b if fid == a else a} = smoke")
    log("  반드시 --preview 그림으로 한 번 눈으로 확인할 것")
    return fid


def draw_preview(pairs, n, out_dir: Path, seed):
    import cv2
    out_dir.mkdir(parents=True, exist_ok=True)
    colors = [(0, 0, 255), (255, 200, 0), (0, 255, 0)]
    with_boxes = [(i, l) for i, l in pairs if l is not None and read_boxes(l)[0]]
    random.Random(seed).shuffle(with_boxes)
    for img_p, lab in with_boxes[:n]:
        img = cv2.imread(str(img_p))
        if img is None:
            continue
        h, w = img.shape[:2]
        for c, xc, yc, bw, bh in read_boxes(lab)[0]:
            x1, y1 = int((xc - bw / 2) * w), int((yc - bh / 2) * h)
            x2, y2 = int((xc + bw / 2) * w), int((yc + bh / 2) * h)
            col = colors[c % len(colors)]
            cv2.rectangle(img, (x1, y1), (x2, y2), col, 2)
            cv2.putText(img, f"id{c}", (x1, max(y1 - 4, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2)
        cv2.imwrite(str(out_dir / f"{img_p.stem}.jpg"), img)
    return min(n, len(with_boxes))


# ---------------------------------------------------------------- 쓰기
def place(src: Path, dst: Path, mode: str) -> str:
    """하드링크 → 심볼릭 링크 → 복사. 윈도우는 권한 없이 심볼릭 링크를 못 만듦 (WinError 1314)."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if mode == "copy":
        shutil.copy2(src, dst)
        return "copy"
    try:
        os.link(src, dst)
        return "hardlink"
    except OSError:
        pass
    try:
        os.symlink(src.resolve(), dst)
        return "symlink"
    except OSError:
        shutil.copy2(src, dst)
        return "copy"


def write_label(path: Path, boxes):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"{c} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}\n" for c, xc, yc, w, h in boxes),
                    encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="D-Fire 압축을 푼 폴더")
    ap.add_argument("--out", default="data/fire")
    ap.add_argument("--splits", default=None,
                    help='공식 분할 목록 폴더 ("Data splitting", dfire_train.txt·dfire_test.txt 포함)')
    ap.add_argument("--val-mode", choices=("block", "random"), default="block",
                    help="val 떼어 내는 방식. block = 접두어별 번호 뒤쪽 10%% (공식 test와 같은 방식)")
    ap.add_argument("--fire-id", type=int, default=None, help="원본에서 fire인 클래스 번호 (자동 판단을 덮어씀)")
    ap.add_argument("--val-frac", type=float, default=0.1, help="train에서 val로 떼어 낼 비율")
    ap.add_argument("--test-frac", type=float, default=0.2, help="분할 폴더가 전혀 없을 때만 사용")
    ap.add_argument("--neg-root", default=None,
                    help="'화재 없음' 이미지 폴더. 안에 train/ val/ test/ 가 있어야 함 (예: VisDrone images 폴더)")
    ap.add_argument("--neg-frac", type=float, default=0.1,
                    help="추가할 화재 없음 이미지 수 = D-Fire 해당 분할 이미지 수 × 이 값")
    ap.add_argument("--preview", type=int, default=0, help="원본 번호를 그린 확인용 이미지 장수")
    ap.add_argument("--copy", action="store_true", help="링크 대신 항상 복사")
    ap.add_argument("--dry-run", action="store_true", help="세기·판단·미리보기만 하고 파일은 안 씀")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    src, out = Path(a.src), Path(a.out)
    if not src.exists():
        raise SystemExit(f"{src} 없음")
    lines = []

    def log(s=""):
        print(s)
        lines.append(s)

    items = collect(src)
    if a.splits:
        items = apply_split_lists(items, Path(a.splits), log)
    elif not any(k in items for k in ("train", "val", "test")):
        log("! --splits 없이 분할 폴더도 못 찾음. D-Fire는 공식 목록(--splits)을 쓰는 것을 권장")
    items = make_splits(items, a.val_frac, a.test_frac, a.seed, log, a.val_mode)

    counts, bad_lines = Counter(), []
    for pairs in items.values():
        for _, lab in pairs:
            boxes, bad = read_boxes(lab)
            bad_lines += [(lab.name, b) for b in bad]
            counts.update(c for c, *_ in boxes)
    if bad_lines:
        log(f"! 형식이 이상해 버린 라벨 줄: {len(bad_lines)} (예시 최대 5개)")
        for name, b in bad_lines[:5]:
            log(f"    {name}: {b}")
    fire_id = decide_fire_id(counts, a.fire_id, log)
    remap = {fire_id: 0, **{c: 1 for c in counts if c != fire_id}}

    if a.preview:
        n = draw_preview([p for v in items.values() for p in v], a.preview, out / "preview", a.seed)
        log(f"확인용 그림 {n}장 → {out / 'preview'}  (id{fire_id}가 불꽃에 붙어 있으면 맞음)")
    if a.dry_run:
        return

    for sub in ("images", "labels"):
        if (out / sub).exists():
            shutil.rmtree(out / sub)
    mode_used = Counter()
    stats = {}
    for split in ("train", "val", "test"):
        nb = Counter()
        empty = 0
        kinds = Counter()
        for img, lab in items[split]:
            boxes, _ = read_boxes(lab)
            boxes = [(remap[c], *rest) for c, *rest in boxes]
            name = f"dfire_{img.stem}"
            mode_used[place(img, out / "images" / split / f"{name}{img.suffix.lower()}", "copy" if a.copy else "link")] += 1
            write_label(out / "labels" / split / f"{name}.txt", boxes)
            nb.update(c for c, *_ in boxes)
            empty += not boxes
            cs = {c for c, *_ in boxes}
            kinds["both" if cs == {0, 1} else "fire" if cs == {0} else "smoke" if cs == {1} else "none"] += 1
        stats[split] = dict(img=len(items[split]), fire=nb[0], smoke=nb[1], empty=empty, neg=0, kinds=kinds)

    if a.neg_root:
        neg_root = Path(a.neg_root)
        rng = random.Random(a.seed)
        for split in ("train", "val", "test"):
            d = neg_root / split
            files = sorted(p for p in d.glob("*") if p.suffix.lower() in IMG_EXT) if d.exists() else []
            if not files:
                log(f"! {d} 에 이미지가 없어 화재 없음 이미지({split})를 건너뜀")
                continue
            if split == "test":
                # 오탐률 측정 전용. test 점수(D-Fire)와 섞지 않는다.
                for p in files:
                    mode_used[place(p, out / "aerial_negatives" / f"neg_{p.name}", "copy" if a.copy else "link")] += 1
                log(f"화재 없음 평가용(aerial_negatives): {len(files)}장")
                continue
            k = min(len(files), max(1, int(stats[split]["img"] * a.neg_frac)))
            for p in rng.sample(files, k):
                name = f"neg_{p.stem}"
                mode_used[place(p, out / "images" / split / f"{name}{p.suffix.lower()}", "copy" if a.copy else "link")] += 1
                write_label(out / "labels" / split / f"{name}.txt", [])
            stats[split]["neg"] = k
        log("  주의: 화재 없음 이미지에 실제로 연기·불이 없는지 [확인 필요] (VisDrone은 도심 장면이라 드물 것으로 예상)")

    yaml = out / "fire.yaml"
    yaml.write_text(
        f"# prepare_dataset.py 가 생성. 원본 fire id = {fire_id}\n"
        f"path: {out.resolve().as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\n"
        "names:\n" + "".join(f"  {k}: {v}\n" for k, v in NAMES.items()),
        encoding="utf-8")

    log("\n분할   D-Fire  fire박스  smoke박스  빈이미지  +화재없음")
    for s, v in stats.items():
        log(f"{s:6s} {v['img']:7d} {v['fire']:9d} {v['smoke']:10d} {v['empty']:9d} {v['neg']:10d}")
    log("\n사진 종류 비율 (D-Fire만)   빈 이미지   불만   연기만   둘 다")
    for s, v in stats.items():
        k, n = v["kinds"], max(v["img"], 1)
        log(f"{s:6s}" + " " * 20 + "".join(f"{k[x] / n:>9.1%}" for x in ("none", "fire", "smoke", "both")))
    log("  → train·val·test 비율이 비슷해야 val로 고른 best.pt를 믿을 수 있음")
    log(f"파일 배치 방식: {dict(mode_used)}")
    log(f"→ {yaml}")
    (out / "prepare_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n다음: python train.py")


if __name__ == "__main__":
    main()
