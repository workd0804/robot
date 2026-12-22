# 1번 모델: 차량 탐지

항공(드론) 시점 영상에서 차량을 박스로 찾는 모델이다. 차종은 구분하지 않고 `vehicle` 클래스 하나로 탐지한다.
상태(정상·파손·전복)는 2번 모델이 판정한다.

## 데이터

- **VisDrone2019-DET** (드론 시점, 실제 도로)
  - train 6,471장 / val 548장 / test-dev 1,610장
  - Ultralytics 내장 `VisDrone.yaml`이 처음 실행할 때 자동으로 내려받고 YOLO 형식으로 변환한다 (약 4GB 여유 공간 필요).
- **차량으로 남기는 클래스:** car, van, truck, bus → 모두 `vehicle`(0)
- **제외하는 클래스:** pedestrian, people, bicycle, tricycle, awning-tricycle, motor
  - 이 클래스의 박스는 지우고, 이미지는 그대로 둔다.
- **test-dev는 학습에 쓰지 않는다.** "학습하지 않은 실제 도로 영상" 성능을 재는 기준으로 남겨 둔다.
- **사용 조건:** 연구·개발에 쓸 때 아래 논문을 인용한다. 라이선스는 원본 사이트에서 다시 확인한다.
  - Zhu et al., "Detection and Tracking Meet Drones Challenge", IEEE TPAMI, 2022.

## 준비

```bash
pip install ultralytics
```

## 실행 순서

```bash
# 1) 데이터 준비: VisDrone 다운로드 → 차량 1클래스로 변환 → data/vehicle_visdrone/vehicle.yaml 생성
python prepare_dataset.py
#    이미 받아 둔 VisDrone이 있으면:
python prepare_dataset.py --src ~/datasets/VisDrone

# 2) 동작 확인용 짧은 학습 (데이터 5%, 3 epoch, 수 분 정도)
python train.py --model yolo26n.pt --imgsz 640 --epochs 3 --fraction 0.05 --name smoke_test

# 3) 본 학습 (기본값: yolo26s / 960px / 100 epoch / batch 8, 장치는 CUDA → mps → cpu 순으로 자동 선택)
python train.py
#    메모리가 부족하면: --batch 4  또는  --imgsz 768

# 4) test-dev 성능 측정
python evaluate.py --weights runs/vehicle/visdrone_v1/weights/best.pt

# 5) 다른 영상에 그려 보기 (실제 도로 영상, 시연 영상 등)
python evaluate.py --weights runs/vehicle/visdrone_v1/weights/best.pt --source 영상.mp4
```

## 설정 이유

| 설정 | 값 | 이유 |
|---|---|---|
| 모델 | yolo26s | 노트북에서 돌릴 수 있는 크기 중 정확도 여유가 있는 쪽. 느리면 yolo26n으로 |
| 입력 크기 | 960 | VisDrone 차량은 작아서 640이면 놓치기 쉬움 |
| 회전 증강 | 0~180° | 위에서 본 장면이라 차량이 어느 방향으로든 나옴 |
| 상하 반전 | 0.5 | 항공 시점에서는 상하 반전도 자연스러운 장면 |
| patience | 20 | 20 epoch 동안 val 성능이 안 오르면 조기 종료 |

## 확인할 지표

- **Recall (재현율)** 을 가장 중요하게 본다. 사고 차량을 놓치면 펜스를 치지 못한다.
- Precision, mAP50, mAP50-95는 같이 기록한다.
- 공개 데이터(test-dev) 성능과 시연 영상 성능은 따로 기록한다.

## 알려진 한계

- VisDrone은 주로 도심 도로이고, 비스듬한 시점이 많다. 고속도로를 바로 위에서 본 장면과는 다르다.
- VisDrone의 "무시 영역"(군중·먼 차량 등 라벨이 없는 구역)은 Ultralytics 변환에서 빠진다. 그 안의 차량은 라벨이 없어서 학습에 약간의 잡음이 될 수 있다.
- 오토바이·삼륜차는 차량에서 제외했다. 사고에 이륜차가 포함되면 이 모델은 찾지 못한다.
