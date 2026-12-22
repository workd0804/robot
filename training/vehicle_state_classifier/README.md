# 2번 모델 (차량 상태 분류) — 빠른 흐름 (2026-11-10~)

박스를 그리지 않고 **크롭을 키보드로 분류**한다. CVAT 흐름(아래 옛 설명)은 쓰지 않아도 된다.

```
set DET=..\vehicle_detector\runs\vehicle\visdrone_v1-2\weights\best.pt
python extract_crops.py --src raw\AerialShi.v1i.yolov8
python extract_crops.py --src raw\AirSynDrone.v10i.yolov8 --det %DET%
python extract_crops.py --src raw\AccidentDetection-9k --det %DET% --sample 1500
python extract_crops.py --src raw\AIDER\traffic_incident --det %DET%
python extract_crops.py --src raw\AIDER\normal --det %DET% --auto-normal --sample 300
python sort_crops.py                 # 1 정상 / 2 파손 / 3 전복 / 0 버림 / b 취소 / q 종료 (이어서 가능)
python sort_crops.py --review auto   # 자동 정상 200개 확인 → 오류율
python build_dataset.py --clear
python train.py
python evaluate.py --split val --sweep
```

- `--det` 1번 모델 + `--coco yolo26s.pt`(처음 실행 때 자동 다운로드)를 같이 돌려 차를 찾는다 (드론 시점 + CCTV 시점).
- 사고 영역 밖 차 = 자동 정상, 안 = 사람이 분류. AerialShi는 원래 라벨을 그대로 씀.
- 결과는 `crops/` (images, manifest.csv, labels.csv). labels.csv는 뒤에 쓴 줄이 앞을 덮는다.

---

# 2번 모델: 차량 상태 분류 (normal / damaged / overturned)

1번 모델이 찾은 차량을 잘라서 상태를 판정한다. 자세한 기준은 `비전모델_파이프라인.md` 2절.

## 폴더 배치

```
robot project\
├─ vehicle_detector\runs\vehicle\visdrone_v1-2\weights\best.pt   ← 1번 모델 (박스 자동 생성에 사용)
└─ vehicle_state_classifier\        ← 여기서 모든 명령 실행
    ├─ raw\aerialshi\               ← Roboflow AerialShi (YOLOv8 내보내기 그대로)
    ├─ raw\airsyn\                  ← Roboflow AirSynDrone (YOLOv8 내보내기 그대로)
    ├─ raw\airsyn_reviewed\         ← CVAT 검수 후 내보낸 것 (3단계)
    ├─ label_work\                  ← import_labeled.py 결과 (CVAT에 올릴 zip)
    ├─ data\vehicle_state\          ← make_crops.py 결과 (학습 데이터. 직접 넣지 말 것)
    └─ runs\state\                  ← 학습 결과
```

## 실행 순서

```
cd vehicle_state_classifier

# 1) AirSynDrone → CVAT 검수용 zip
python import_labeled.py --src raw\airsyn --class-map "car:normal,accident:accident_area" --det ..\vehicle_detector\runs\vehicle\visdrone_v1-2\weights\best.pt --name airsyn
#    결과: label_work\airsyn\airsyn_for_cvat.zip

# 2) CVAT 검수 (아래 '검수 규칙')
#    프로젝트 라벨 6개를 이 순서·철자로: normal, damaged, overturned, check, accident_area, oblique_view
#    Import dataset → "Ultralytics YOLO Detection 1.0" → airsyn_for_cvat.zip
#    검수 후 Export dataset → "Ultralytics YOLO Detection 1.0", Save images 켜기

# 3) 내보낸 zip을 raw\airsyn_reviewed\ 에 풀기

# 4) 자르기 (AerialShi와 합침)
python make_crops.py --src raw\airsyn_reviewed --class-map auto --src raw\aerialshi --class-map "0:overturned,1:normal" --rot90 --clear
#    마지막 표에서 val/test에 damaged·overturned가 있는지 확인.
#    "val에 ['damaged'] 이미지가 없음" 경고가 나오면 --oblique-in-eval 을 붙여 다시 실행

# 5) 학습
python train.py
#    GPU 메모리 부족 → --batch 32 / 윈도우 RAM 부족(MemoryError) → --workers 0

# 6) 평가 (val로 애매 기준값 정하기 → 추천된 값으로 test 한 번)
python evaluate.py --weights runs\state\state_v1\weights\best.pt --split val --save-errors
python evaluate.py --weights runs\state\state_v1\weights\best.pt --split test --conf <추천값> --margin <추천값>
```

## 검수 규칙 (CVAT)

| 할 일 | 방법 |
|---|---|
| `check` 박스 | **전부** normal / damaged / overturned 로 바꾸거나 삭제. 하나라도 남으면 4)에서 멈춤 |
| 사고 영역 안에서 놓친 차 | 새로 박스 (특히 전복 차, 장난감 차) |
| `accident_area` | 그대로 둬도 됨 (학습에 안 씀) |
| 비스듬한(CCTV 같은) 사진 | 아무 곳에 `oblique_view` 박스를 작게 하나 |
| 원래 `normal` 박스 | 실제로 파손·전복이면 바꾸기 |

상태 판단 기준 ("그 사진에서 보이는 대로")

| 상태 | 붙일 라벨 |
|---|---|
| 차끼리 **붙어 있지만 멀쩡함** (장난감 접촉 사고 포함) | `normal` ← 접촉 여부는 사고 후보 규칙이 판단한다. 파손으로 붙이면 "옆 차가 붙어 있으면 파손"을 배움 |
| 찌그러짐·부품 이탈·유리 파손·불탄 흔적이 **보임** | `damaged` |
| 뒤집힘 (180도) 또는 옆으로 누움 (90도) | `overturned` |
| 판단이 안 섬 / 절반 이상 가려짐 / 너무 작음 / 이륜차 | 박스 삭제 |

## 증강 설정과 이유 (2026-11-10)
- 학습 시 좌우 반전 0.5, **상하 반전 0** (`train.py --flipud`): 비스듬한 사진의 정상 차를 위아래로 뒤집으면 바퀴가 위로 간 "가짜 전복"이 된다.
- `make_crops.py --rot90`: 90/180/270도 회전 복사본을 **탑뷰 사진에만** 만든다. 같은 이유.
- 비스듬한 사진은 기본적으로 **train에만** 들어간다. val/test는 실제 입력과 같은 탑뷰로만 만든다. 탑뷰에 어떤 클래스가 없으면 `--oblique-in-eval`로 섞을 수 있으나, 그 경우 점수에 시점이 섞여 있음을 기록한다.
