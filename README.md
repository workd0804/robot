# 사고 현장 안전 펜스 로봇 — 비전 모델 (재강)

드론 영상에서 사고 차량과 화재를 찾아 펜스 로봇이 둘러쌀 범위를 정하는 데 쓰는 비전 모델 3개와, 그 학습 코드·추론 코드를 모아 둔 저장소다.

| # | 모델 | 하는 일 | 지금 버전 | 설명 |
|---|---|---|---|---|
| 1 | 차량 탐지 (YOLO26s, 960) | 사진에서 차 박스 찾기 | `best_ov_v1` | [docs/models/1_vehicle.md](docs/models/1_vehicle.md) |
| 2 | 상태 분류 (YOLO26n-cls, 224) | 차 박스 → 정상 / 파손 / 전복 | `state_d3_s1` (2번-d) | [docs/models/2_state.md](docs/models/2_state.md) |
| 3 | 화재 탐지 (YOLO26s, 640) | 불꽃·연기 박스 찾기 | `dfire_v1` | [docs/models/3_fire.md](docs/models/3_fire.md) |

가중치는 GitHub 릴리스 **models-v4** (12-20)에 있다. 바뀐 기록은 [share_vision/RELEASES.md](share_vision/RELEASES.md).

## 폴더

| 폴더 | 내용 |
|---|---|
| `share_vision/` | 세 모델을 묶어 돌리는 추론 코드 `vision.py`, 설정, 가중치 받기 `get_weights.py`. 팀원 저장소와 같은 코드 |
| `training/vehicle_detector/` | 1번 데이터 준비·학습·평가 코드 + 학습 설정(`run_config/`) |
| `training/vehicle_state_classifier/` | 2번 데이터 정리(분류·중복·뒤집힘 검사, 저해상도·회전 사본)·학습·평가 코드 + 학습 설정 |
| `training/fire_detector/` | 3번 데이터 준비·학습·평가 코드 + 학습 설정 |
| `docs/models/` | 모델별 설명(데이터, 설정, 성능, 한계, 채택하지 않은 시도)과 학습 그래프 |

## 빠른 시작

```bash
pip install ultralytics opencv-python pyyaml
cd share_vision
gh auth login                      # 비공개 저장소라 필요
python get_weights.py fetch        # 릴리스에서 가중치 받기 (+ COCO 보조 모델은 직접, models/README.md)
python vision.py 사진.jpg           # 자세한 사용법은 share_vision/README.md
```

## 규칙

- **이 저장소는 비공개로 유지한다.** 학습 데이터(VisDrone 등) 중 비상업 조건이 있는 것이 있고, 가중치도 그 데이터로 학습했다.
- 데이터셋(`datasets/`, `data/`)과 학습 결과 폴더(`runs/`), 영상은 올리지 않는다. 학습 설정(`args.yaml`)과 지표(`results.csv`)만 `run_config/`에 남긴다 (PC 경로는 지움).
- 가중치(`.pt`)는 git에 넣지 않고 릴리스에 올린다. 파일 목록과 해시는 `share_vision/models/weights.json`.
- 실험용으로 학습했지만 채택하지 않은 모델은 올리지 않고, `docs/models/`에 결과만 적는다.
