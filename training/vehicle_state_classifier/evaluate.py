"""2번 모델 평가 (문서 2.6).

    # 1) val로 '애매' 기준값 정하기
    python evaluate.py --weights runs/state/state_v1/weights/best.pt --split val
    # 2) 정한 값으로 test 한 번만 측정 (발표용)
    python evaluate.py --weights runs/state/state_v1/weights/best.pt --split test --conf 0.6 --margin 0.2

출력 (runs/state_eval/<실행이름>_<split>/):
    predictions.csv   이미지별 정답·확률·판정
    confusion.png     혼동 행렬 (애매 열 포함)
    sweep.csv         애매 기준값(conf, margin)을 바꿨을 때 지표 (--split val 일 때)
    errors/           틀린 이미지 복사본 (--save-errors)

지표 정의:
    클래스별 Recall        정답이 c인 것 중 c로 판정한 비율 (애매는 맞힌 것으로 치지 않음)
    관제자 확인 비율        '애매'로 넘어간 비율
    위험→정상 비율         정답이 파손·전복인데 자동으로 '정상' 판정한 비율. **가장 나쁜 실수** (펜스를 안 침)

(11-13 추가) 구별 능력 — 기준값과 상관없는 지표. 모델끼리 비교할 때는 이것을 먼저 본다.
    위험 AUC               risky_sum(=p_damaged+p_overturned)로 위험 차량이 정상보다 높게 나올 확률
    파손↔전복 AUC          위험 차량끼리 p_overturned로 전복을 파손보다 높게 볼 확률
    클래스별 Recall 평균    top-1 기준 세 클래스 Recall의 평균 (세 클래스를 고르게 맞히는지)
    오경보 고정 표          오경보를 2%/5%/10%로 맞췄을 때 위험→정상 비율 (separation.csv)
"""
from __future__ import annotations

import argparse
import csv
import shutil
from pathlib import Path

import numpy as np
from ultralytics import YOLO

from common import CLASSES, DANGER, DEFAULT_CONF, active_classes, DEFAULT_MARGIN, UNCERTAIN, decide, pick_device, probs_by_name

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
COLS = list(CLASSES) + [UNCERTAIN]


def predict_split(model, root: Path, imgsz, device, batch=64):
    files = [(p, c) for c in CLASSES for p in sorted((root / c).glob("*")) if p.suffix.lower() in IMG_EXT]
    if not files:
        raise SystemExit(f"{root} 에 이미지가 없음")
    out = []
    for i in range(0, len(files), batch):
        chunk = files[i:i + batch]
        res = model.predict([str(p) for p, _ in chunk], imgsz=imgsz, device=device, verbose=False)
        for (p, c), r in zip(chunk, res):
            out.append((p, c, probs_by_name(r.probs, r.names)))
    return out


def metrics(preds, conf, margin):
    cm = {t: {c: 0 for c in COLS} for t in CLASSES}
    for _, t, p in preds:
        cm[t][decide(p, conf, margin)] += 1
    n = {t: sum(cm[t].values()) for t in CLASSES}
    recall = {t: cm[t][t] / n[t] if n[t] else float("nan") for t in CLASSES}
    total = sum(n.values())
    unc = sum(cm[t][UNCERTAIN] for t in CLASSES) / total
    nd = sum(n[t] for t in DANGER)
    d2n = sum(cm[t]["normal"] for t in DANGER) / nd if nd else float("nan")
    n2d = sum(cm["normal"][t] for t in DANGER) / n["normal"] if n["normal"] else float("nan")
    decided = total - sum(cm[t][UNCERTAIN] for t in CLASSES)
    acc_dec = sum(cm[t][t] for t in CLASSES) / decided if decided else float("nan")
    return dict(cm=cm, n=n, recall=recall, uncertain=unc, danger_to_normal=d2n,
                normal_to_danger=n2d, acc_decided=acc_dec)


def print_report(m, conf, margin, title):
    print(f"\n=== {title}  (conf={conf}, margin={margin}) ===")
    head = "true\\pred"
    print(f"{head:12s}" +"".join(f"{c:>12s}" for c in COLS) + f"{'개수':>8s}{'Recall':>9s}")
    for t in CLASSES:
        print(f"{t:12s}" + "".join(f"{m['cm'][t][c]:12d}" for c in COLS) + f"{m['n'][t]:8d}{m['recall'][t]:9.3f}")
    print(f"관제자 확인(애매) 비율 {m['uncertain']:.3f} | 위험→정상 {m['danger_to_normal']:.3f} | "
          f"정상→위험(오경보) {m['normal_to_danger']:.3f} | 자동 판정 정확도 {m['acc_decided']:.3f}")


def auc(pos, neg):
    """pos 점수가 neg 점수보다 클 확률 (같으면 0.5). 비어 있으면 nan."""
    if not pos or not neg:
        return float("nan")
    neg = np.sort(np.asarray(neg))
    s = 0.0
    for v in pos:
        lo = np.searchsorted(neg, v, "left")
        hi = np.searchsorted(neg, v, "right")
        s += lo + 0.5 * (hi - lo)
    return s / (len(pos) * len(neg))


def separation(preds, out: Path):
    """기준값과 상관없는 구별 능력. 결과를 출력하고 separation.csv에 저장."""
    risky = lambda p: sum(p.get(c, 0.0) for c in DANGER)
    pos = [risky(p) for _, t, p in preds if t in DANGER]
    neg = [risky(p) for _, t, p in preds if t == "normal"]
    a_risk = auc(pos, neg)
    a_ov = float("nan")
    if "overturned" in CLASSES and "damaged" in CLASSES:
        a_ov = auc([p["overturned"] for _, t, p in preds if t == "overturned"],
                   [p["overturned"] for _, t, p in preds if t == "damaged"])
    m0 = metrics(preds, 0.0, 0.0)
    macro = float(np.nanmean([m0["recall"][c] for c in CLASSES]))
    print(f"\n=== 구별 능력 (기준값과 무관, 모델 비교용) ===")
    print(f"위험 AUC {a_risk:.3f} | 파손↔전복 AUC {a_ov:.3f} | 클래스별 Recall 평균(top-1) {macro:.3f}")
    rows = []
    negs = np.sort(np.asarray(neg))[::-1]
    for fa in (0.02, 0.05, 0.10):
        k = int(np.floor(fa * len(negs)))                 # 오경보 허용 개수
        t = negs[k] if k < len(negs) else -1.0            # 이 값보다 커야 위험 판정
        caught = sum(v > t for v in pos)
        rows.append(dict(fa_target=fa, risky_sum_threshold=round(float(t), 4), false_alarm=k / max(len(negs), 1),
                         danger_to_normal=1 - caught / max(len(pos), 1), caught=caught, n_danger=len(pos)))
        print(f"  오경보 {fa:.0%} 이하로 맞추면 → risky_sum > {t:.3f}, 위험→정상 {rows[-1]['danger_to_normal']:.3f} "
              f"({len(pos) - caught}/{len(pos)} 놓침)")
    with open(out / "separation.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]) + ["auc_danger", "auc_overturned_vs_damaged", "macro_recall_top1"])
        wr.writeheader()
        for r in rows:
            wr.writerow({**r, "auc_danger": a_risk, "auc_overturned_vs_damaged": a_ov, "macro_recall_top1": macro})


def plot_cm(m, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    arr = np.array([[m["cm"][t][c] for c in COLS] for t in CLASSES])
    norm = arr / np.maximum(arr.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(6, 4.2))
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(COLS)), COLS)
    ax.set_yticks(range(len(CLASSES)), CLASSES)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            ax.text(j, i, f"{arr[i, j]}\n{norm[i, j]:.2f}", ha="center", va="center",
                    color="white" if norm[i, j] > 0.5 else "black", fontsize=9)
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", default="data/vehicle_state")
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--imgsz", type=int, default=224)
    ap.add_argument("--conf", type=float, default=DEFAULT_CONF)
    ap.add_argument("--margin", type=float, default=DEFAULT_MARGIN)
    ap.add_argument("--max-miss", type=float, default=0.02,
                    help="val 기준값 추천 조건: 위험→정상 비율이 이 값 이하 [미정, 팀 합의 필요]")
    ap.add_argument("--save-errors", action="store_true")
    ap.add_argument("--device", default=None)
    a = ap.parse_args()

    w = Path(a.weights)
    run = w.parent.parent.name if w.parent.name == "weights" else w.stem
    out = Path("runs/state_eval") / f"{run}_{a.split}"
    out.mkdir(parents=True, exist_ok=True)

    model = YOLO(str(w))
    # 모델이 배운 클래스만으로 평가 (정상/전복 2클래스 모델도 지원)
    global CLASSES, DANGER, COLS
    CLASSES = active_classes(model.names.values())
    DANGER = tuple(c for c in DANGER if c in CLASSES)
    COLS = list(CLASSES) + [UNCERTAIN]
    print(f"평가 클래스: {CLASSES}")
    preds = predict_split(model, Path(a.data) / a.split, a.imgsz, a.device or pick_device())

    with open(out / "predictions.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["file", "true", *[f"p_{c}" for c in CLASSES], "pred_top1", "decision"])
        for p, t, pr in preds:
            top = max(pr, key=pr.get)
            wr.writerow([p.as_posix(), t, *[f"{pr[c]:.4f}" for c in CLASSES], top, decide(pr, a.conf, a.margin)])

    # 애매 규칙 없이 (top-1) 결과도 같이 보여 준다
    m0 = metrics(preds, 0.0, 0.0)
    print_report(m0, 0.0, 0.0, f"{a.split} / 애매 규칙 없음 (top-1)")
    m = metrics(preds, a.conf, a.margin)
    print_report(m, a.conf, a.margin, f"{a.split} / 애매 규칙 적용")
    plot_cm(m, out / "confusion.png", f"{run} {a.split} conf={a.conf} margin={a.margin}")
    separation(preds, out)

    if a.split == "val":
        rows = []
        for conf in np.round(np.arange(0.0, 0.951, 0.05), 2):
            for margin in (0.0, 0.1, 0.2, 0.3, 0.4):
                mm = metrics(preds, float(conf), margin)
                rows.append(dict(conf=float(conf), margin=margin, uncertain=mm["uncertain"],
                                 danger_to_normal=mm["danger_to_normal"], normal_to_danger=mm["normal_to_danger"],
                                 acc_decided=mm["acc_decided"],
                                 **{f"recall_{c}": mm["recall"][c] for c in CLASSES}))
        with open(out / "sweep.csv", "w", newline="", encoding="utf-8") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0]))
            wr.writeheader()
            wr.writerows(rows)
        nd = sum(m0["n"][c] for c in DANGER)
        if nd < 50:
            print(f"\n[주의] val의 파손+전복이 {nd}장뿐. 1장 차이로 비율이 {1/max(nd,1):.3f}씩 바뀌므로 추천값을 믿기 어려움")
        ok = [r for r in rows if r["danger_to_normal"] <= a.max_miss]
        print(f"\n[기준값 추천] 위험→정상 ≤ {a.max_miss} 를 만족하면서 관제자 확인 비율이 가장 낮은 설정:")
        if ok:
            best = min(ok, key=lambda r: (r["uncertain"], -r["acc_decided"]))
            print(f"  conf={best['conf']} margin={best['margin']} → 관제자 확인 {best['uncertain']:.3f}, "
                  f"위험→정상 {best['danger_to_normal']:.3f}, 오경보 {best['normal_to_danger']:.3f}")
            print(f"  (test는 최종 모델·기준값을 정한 뒤 한 번만) python evaluate.py --weights {a.weights} --split test "
                  f"--conf {best['conf']} --margin {best['margin']}")
        else:
            print("  만족하는 설정 없음 → 모델/데이터 개선 필요 (기준을 낮추기 전에 팀 논의)")

    if a.save_errors:
        ed = out / "errors"
        shutil.rmtree(ed, ignore_errors=True)
        for p, t, pr in preds:
            d = decide(pr, a.conf, a.margin)
            if d != t:
                dst = ed / f"{t}_as_{d}"
                dst.mkdir(parents=True, exist_ok=True)
                shutil.copy2(p, dst / p.name)
        print(f"틀린 이미지: {ed}")
    print(f"\n저장: {out.resolve()}")


if __name__ == "__main__":
    main()
