"""3번 모델 학습: 영상 → fire / smoke 박스.

    # 동작 확인 (데이터 5%, 3 epoch)
    python train.py --model yolo26n.pt --epochs 3 --fraction 0.05 --name smoke_test
    # 본 학습 (문서 3.4)
    python train.py --batch 16 --workers 2

실제로 쓰인 모든 설정은 runs/fire/<name>/args.yaml 에 저장된다 (재현 기준).
"""
from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO

from common import pick_device


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/fire/fire.yaml")
    ap.add_argument("--model", default="yolo26s.pt", help="1번과 같은 크기")
    ap.add_argument("--imgsz", type=int, default=640, help="D-Fire 원본은 416px. 640은 VisDrone 화재 없음 이미지 기준")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--batch", type=int, default=16, help="GPU 메모리 부족 시 8")
    ap.add_argument("--workers", type=int, default=2, help="윈도우 RAM 부족 오류(MemoryError) 시 0~1")
    ap.add_argument("--flipud", type=float, default=0.0,
                    help="상하 반전. D-Fire는 지상 시점이라 '연기는 위로 올라감'이 특징 → 기본 0 [미정]")
    ap.add_argument("--hsv-h", type=float, default=0.005,
                    help="색조 변화. 기본(0.015)보다 낮춤: 불꽃 색이 바뀌면 '불'의 핵심 단서가 흐려짐 [미정]")
    ap.add_argument("--fraction", type=float, default=1.0)
    ap.add_argument("--name", default="dfire_v1")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()

    if not Path(a.data).exists():
        raise SystemExit(f"{a.data} 없음. 먼저 python prepare_dataset.py --src <D-Fire 폴더>")

    model = YOLO(a.model)
    model.train(
        data=a.data,
        imgsz=a.imgsz,
        epochs=a.epochs,
        patience=a.patience,
        batch=a.batch,
        workers=a.workers,
        device=a.device or pick_device(),
        seed=a.seed,
        deterministic=True,
        project=str(Path("runs/fire").resolve()),  # 절대 경로로 줘야 runs/detect/ 아래로 들어가지 않음
        name=a.name,
        exist_ok=False,  # 같은 이름이 있으면 Ultralytics가 _2 등을 붙임 → 출력 경로를 꼭 확인
        fraction=a.fraction,
        fliplr=0.5,
        flipud=a.flipud,
        degrees=0.0,
        hsv_h=a.hsv_h,
        plots=True,
    )
    save_dir = Path(model.trainer.save_dir)
    print(f"\n저장 위치: {save_dir}")
    print(f"다음: python evaluate.py --weights {save_dir / 'weights' / 'best.pt'}")


if __name__ == "__main__":
    main()
