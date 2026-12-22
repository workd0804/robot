"""1번 모델 평가와 결과 확인.

1) test 분할(VisDrone test-dev, 학습에 쓰지 않은 실제 도로 영상)로 성능 측정
2) 이미지·영상·폴더에 탐지 결과를 그려 저장 (시연 영상, 실제 도로 영상 확인용)

사용법:
    python evaluate.py --weights runs/vehicle/visdrone_v1/weights/best.pt
    python evaluate.py --weights best.pt --source my_video.mp4 --conf 0.3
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
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", default="data/vehicle_visdrone/vehicle.yaml")
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--device", default=None, help="비우면 자동 선택 (CUDA → mps → cpu)")
    ap.add_argument("--source", help="그려 볼 이미지/영상/폴더 (없으면 성능 측정만)")
    ap.add_argument("--conf", type=float, default=0.25)
    args = ap.parse_args()
    args.device = args.device or auto_device()
    print(f"사용 장치: {args.device}")

    model = YOLO(args.weights)

    if args.source is None:
        m = model.val(data=args.data, split="test", imgsz=args.imgsz, device=args.device,
                      project=RUNS, name="test_eval")
        print("\n=== test 분할 결과 (학습에 쓰지 않은 실제 도로 영상) ===")
        print(f"Precision : {m.box.mp:.3f}   (차량이라고 한 것 중 진짜 차량 비율)")
        print(f"Recall    : {m.box.mr:.3f}   (실제 차량 중 찾아낸 비율 — 우리에겐 이게 더 중요)")
        print(f"mAP50     : {m.box.map50:.3f}")
        print(f"mAP50-95  : {m.box.map:.3f}")
    else:
        model.predict(source=args.source, imgsz=args.imgsz, conf=args.conf, device=args.device,
                      save=True, project=RUNS, name="predict")
        print("결과 이미지/영상: runs/vehicle/predict*/")


if __name__ == "__main__":
    main()
