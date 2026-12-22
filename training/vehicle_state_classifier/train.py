"""2번 모델 학습: 잘라 낸 차량 이미지 → normal / damaged / overturned.

    python train.py                       # 기본 설정 (문서 2.5)
    python train.py --model yolo26s-cls.pt --name state_v2

실제로 쓰인 모든 설정은 runs/state/<name>/args.yaml 에 저장된다 (재현 기준).
"""
from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO

from common import CLASSES, active_classes, class_dirs_with_images, pick_device


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/vehicle_state", help="train/ val/ test/ 를 가진 폴더")
    ap.add_argument("--model", default="yolo26n-cls.pt")
    ap.add_argument("--imgsz", type=int, default=224)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--workers", type=int, default=2, help="윈도우 RAM 부족 오류가 나면 0~1로")
    ap.add_argument("--erasing", type=float, default=0.1,
                    help="무작위 지우기 확률. 파손 부위가 지워지면 '파손' 라벨이 틀린 정답이 되므로 기본(0.4)보다 낮춤")
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--flipud", type=float, default=0.0,
                    help="상하 반전. 비스듬한 사진이 섞이면 0 (가짜 전복 방지). 탑뷰만으로 학습할 때만 0.5")
    ap.add_argument("--fraction", type=float, default=1.0)
    ap.add_argument("--name", default="state_v1")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()

    data = Path(a.data)
    act = active_classes(class_dirs_with_images(data / "train"))
    skipped = [c for c in CLASSES if c not in act]
    print(f"학습 클래스: {act}" + (f"  (이번에 빠진 클래스: {skipped})" if skipped else ""))
    for s in ("train", "val"):
        for c in CLASSES:
            d = data / s / c
            n = len(list(d.glob("*"))) if d.exists() else 0
            print(f"{s:5s} {c:10s} {n:6d}장")
            if c in act and n == 0:
                raise SystemExit(f"{d} 가 비어 있음. make_crops.py 결과를 확인할 것\n"
                                 f"  탑뷰 사진에 이 클래스가 없어서라면: make_crops.py에 --oblique-in-eval 을 붙여 "
                                 f"비스듬한 사진도 val/test에 넣을 수 있음 (그 경우 val/test 점수에 시점이 섞임을 기록할 것)")
            if c not in act and d.exists():
                # 빈 폴더가 있으면 Ultralytics가 클래스로 셈 → 지운다
                if not any(d.iterdir()):
                    d.rmdir()

    model = YOLO(a.model)
    model.train(
        data=str(data),
        imgsz=a.imgsz,
        epochs=a.epochs,
        patience=a.patience,
        batch=a.batch,
        workers=a.workers,
        device=a.device or pick_device(),
        seed=a.seed,
        deterministic=True,
        project=str(Path("runs/state").resolve()),  # 상대 경로면 runs/classify/ 아래로 들어가는 버전이 있음
        name=a.name,
        exist_ok=False,
        fraction=a.fraction,
        # 좌우 반전은 탑뷰·비스듬한 사진 모두 자연스러움.
        # 상하 반전은 끔: 비스듬한 사진의 정상 차를 뒤집으면 '가짜 전복'처럼 보인다 (2026-11-10).
        # 탑뷰 회전·뒤집기는 make_crops.py --rot90 으로 탑뷰 사진에만 미리 만든다.
        fliplr=0.5,
        flipud=a.flipud,
        erasing=a.erasing,
        dropout=a.dropout,
        plots=True,
    )
    print(f"\n다음: python evaluate.py --weights runs/state/{a.name}/weights/best.pt --split val")


if __name__ == "__main__":
    main()
