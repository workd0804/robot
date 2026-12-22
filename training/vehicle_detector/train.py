"""1번 모델(차량 탐지) 학습.

사용법:
    python train.py                         # 기본값 (yolo26s, 960px, 100 epoch, 장치 자동 선택)
    python train.py --model yolo26n.pt --imgsz 640 --epochs 3 --fraction 0.05   # 동작 확인용 짧은 학습

결과는 runs/vehicle/<name>/ 에 저장된다 (weights/best.pt 가 최종 모델).
"""

from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO

RUNS = str(Path("runs/vehicle").resolve())  # 절대 경로로 넘겨야 runs/detect/ 아래로 중첩되지 않음


def auto_device() -> str:
    """NVIDIA GPU → 0, 맥북 → mps, 둘 다 없으면 cpu."""
    import torch

    if torch.cuda.is_available():
        return "0"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/vehicle_visdrone/vehicle.yaml")
    ap.add_argument("--model", default="yolo26s.pt", help="사전학습 가중치 (yolo26n.pt / yolo26s.pt ...)")
    ap.add_argument("--imgsz", type=int, default=960, help="VisDrone은 차량이 작아서 640보다 크게")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=8, help="메모리 부족하면 줄이기")
    ap.add_argument("--device", default=None, help="비우면 자동 선택 (CUDA → mps → cpu)")
    ap.add_argument("--fraction", type=float, default=1.0, help="학습 데이터 사용 비율 (시험용)")
    ap.add_argument("--name", default="visdrone_v1")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    args.device = args.device or auto_device()
    print(f"사용 장치: {args.device}")

    model = YOLO(args.model)
    model.train(
        data=args.data,
        imgsz=args.imgsz,
        epochs=args.epochs,
        batch=args.batch,
        device=args.device,
        fraction=args.fraction,
        workers=args.workers,
        project=RUNS,
        name=args.name,
        patience=20,          # 20 epoch 동안 개선이 없으면 멈춤
        degrees=180.0,        # 항공 시점: 차량이 어느 방향이든 나오도록 회전 증강
        flipud=0.5,           # 위에서 본 장면이라 상하 반전도 자연스러움
        fliplr=0.5,
        seed=0,
        plots=True,
    )


if __name__ == "__main__":
    main()
