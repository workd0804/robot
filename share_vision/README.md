# 펜스로봇 비전 모델 묶음 (share_vision)

- 만든 날: 2026-11-12 / 담당: 재강
- 사진(또는 영상 프레임) 한 장을 넣으면 **차량 박스 + 차량 상태(정상·파손·전복·애매) + 불·연기 박스**를 돌려준다.
- 좌표는 전부 **픽셀**이다. 도로 mm 좌표 변환과 사고 범위 계산은 들어 있지 않다 (아래 "여기서 하지 않는 것").
- 지금 모델 (**models-v4**, 12-20): 1번 `best_ov_v1.pt` + COCO 보조, 2번 `state_d3_s1.pt`, 3번 `best.pt`(dfire_v1). 모델별 설명은 [`docs/models/`](../docs/models/), 바뀐 기록은 [`RELEASES.md`](RELEASES.md).
- 가중치는 git에 없다. 처음 받으면 `python get_weights.py fetch` (아래 "가중치 받기").

## 12-20 추가: 두 번째 의견 모델 (선택, 기본은 꺼짐)
- `vision_config.yaml`에 `models.state2`를 적으면, 2번이 '확실한 정상'(`auto_normal`)이라고 한 차를 두 번째 모델이 위험 점수 ≥ `state.second_min`(기본 = `danger_min` 0.78)으로 보면 **관제자 확인(`rule: review_2nd`)으로만** 올린다. 위험으로 바꾸지는 않는다. 결과에 `probs2` 추가.
- 2번-b(`state_v3lr_s2`) + 2번-d 조합으로 시험했을 때 바퀴가 아래로 보이는 누운 모형 영상에서 '정상' 판정이 107 → 36으로 줄고 세운 차 판정은 그대로였다. models-v4는 2번-d 단독을 쓰므로 기본 설정에는 `state2`가 없다.

## 12-01 바뀐 점 (예전 파일은 재강 PC `share_vision`에만: `vision_v2backup.py`, `vision_config_v2backup.yaml`, `README_v2backup.md`)
- **2번 모델 v3** (`models/2_state/state_v3_notoy_s2.pt`). 예전 v2는 `models/2_state/best.pt`에 그대로 있음.
- **판정 규칙 `mode: risk`**: 위험 점수 r = 파손 + 전복 확률.
  `r ≤ 0.06` → `normal`(`auto_normal`), `r ≥ 0.78` → 파손·전복 중 큰 쪽(`auto_danger`), 그 사이 → `uncertain`(`review`, 관제자 확인).
  기준값은 v3 val(위험 67, 정상 210)에서 놓침 0·오경보 0으로 정함. val이 작아 실제로는 조금 틀릴 수 있음.
- **관심 구역(ROI)**: `--roi center`(화면 중앙 원) / `--roi x,y,반경px` / `--roi pick`(첫 장면에서 중심 → 가장자리 클릭).
  ROI 안의 차만 2번 판정. 밖의 차는 지우지 않고 `state: "unchecked"`, `rule: "out_of_roi"`로 남김 (배치 계산에서 장애물로 쓰이므로).
  기본(`vision_config.yaml`의 `roi.mode`)은 `"off"` = 예전처럼 화면 전체.
- **멈춘 차 표시** (영상·추적일 때): `stopped` = `true` / `false` / `null`(30프레임 미만으로 봄). 화면 좌표 기준이라 카메라가 움직이면 믿기 어려움. 판정에는 쓰지 않음.
- 결과 dict에 `roi`([cx, cy, r] 또는 null), `vehicles[].in_roi`, `vehicles[].stopped` 추가. 나머지 칸은 그대로.

## 12-06 추가: 자동 관심 구역 (`--roi auto`, 시험 단계)
- 영상·추적일 때 **멈춘 차 중 위험·애매 판정이 있는 차**를 씨앗으로, 바로 옆의 멈춘 차까지 묶어 원을 자동으로 잡는다. 결과에 `roi_source`(`auto`/`manual`), `roi_candidates`(다른 후보 원) 추가. 설정은 `vision_config.yaml`의 `roi.auto`.
- **아직 기본값으로 쓰지 말 것** (시험 영상이 TAD 3개뿐, 시연 시점에서는 아직 안 돌려 봄).

### 12-06 저녁 보완 (예전 파일: `vision_v3b_backup.py`, `vision_config_v3b_backup.yaml`)
처음 판(12-06 낮)에서 나온 실패를 고쳤다.
- **카메라 움직임 보정** (`CameraMotion`): 차 박스를 뺀 배경 특징점으로 프레임 사이 이동·회전·확대를 추정해, 멈춤 기록과 ROI 원을 같이 옮긴다. 화면이 흘러도(드론 흔들림, CCTV 회전) 멈춘 차를 멈춘 차로 본다.
  추정 실패나 한 프레임에 크게 바뀌면(빠른 확대·장면 전환) `camera_jump: true` → 멈춤 기록을 지우고 **ROI도 지운다 (화면 전체 판정 = 안전한 쪽)**. 설정 `stop.camera_motion`.
- **움직임 계산 변경**: 최근 30프레임의 앞 1/3 중심 중간값 ↔ 뒤 1/3 중간값 거리 / 박스 긴 변 → `vehicles[].move`. `stopped = move < 0.1`.
  예전 방식(가장 먼 점)은 사람이 가리거나 박스가 두 차를 오가며 흔들리면 멈춘 사고 차를 '움직임'으로 봤다.
- **추적 번호 이어받기**: 새 번호의 박스가 최근 60프레임 안에 사라진 번호의 마지막 박스와 IoU ≥ 0.3이면 기록(멈춤·위험 점수)을 이어받는다. `vehicles[].root_id` = 처음 번호 (관제자 수정을 번호 기준으로 저장할 때 이 값을 쓰면 번호가 바뀌어도 이어짐).
- **위험 점수 평균** `vehicles[].risk_avg`: 최근 30프레임 평균. 씨앗 고르기·순위에 씀 (한 프레임 튐에 ROI가 흔들리지 않게).
- **씨앗 조건 완화**: `move < seed_move(0.25)`이면 씨앗 (멈춤 0.1보다 느슨). 멈춤 판단 전이라도 2번이 `auto_danger`면 씨앗 (처음 1초 대응).
- **직전 ROI 유지**: 직전 ROI 안에 위험 점수 평균 > 0.06이고 분명히 달리지는 않는(`move < keep_move 0.5`) 차가 남아 있으면, 다른 후보가 0.15 이상 높을 때만 옮긴다.
- 시험 (TAD 8초 클립 3개, 사고 차가 보이는 프레임 중 ROI 밖 `unchecked`가 된 프레임 수): v100 1 → **0**, T9 80 → **0**, T12 76 → **2**.
- 남은 한계: 2번이 사고 차를 `normal`로 확신하면 씨앗이 안 됨 (대형 트럭 전복). 정체 차량과의 구분은 여전히 위험 점수에 기댐. 처음 30프레임·카메라 급변 직후 30프레임은 ROI 없음(화면 전체).

## 12-06 밤 추가: 불·연기 거르기 (`fire_filter`, 영상·추적일 때. 예전 파일: `vision_v3c_backup.py`, `vision_config_v3c_backup.yaml`)
- 화재 모델이 **야간 차 불빛·노면 표시·방송 로고**를 불로 잡는 문제 대응. 학습은 다시 하지 않고 규칙만 추가.
- 박스마다 "최근 1초 동안 같은 자리(박스를 긴 변 × 0.5만큼 넓힌 범위)에 같은 종류 박스가 몇 프레임에서 있었나"를 본다.
  - `fires`: **확정된 것만** (1초를 다 봤고 60% 이상 프레임에서 같은 자리). 지나가는 차 불빛은 같은 자리에 머물지 않아 빠진다.
  - `fires_review`: 불 박스가 차 박스 안(80% 이상)이고 차 넓이의 15% 미만인 경우가 절반 이상 → **차 불빛 의심**, 관제자 확인용.
  - `fires_dropped`: 그 외 (처음 1초, 깜빡이듯 가끔만 잡힘, 지나가는 불빛).
  - 각 박스에 `status`(`confirmed`/`vehicle_light`/`pending`), `hit_ratio`, `on_vehicle` 추가.
- **팀원 코드 영향:** 영상에서 `fires`의 뜻이 "모델이 잡은 전부" → "확정된 것만"으로 바뀜. 사진 한 장(`track=False`)은 예전과 같음. 끄려면 `fire_filter.enabled: false`.
- 시험 (TAD 클립, conf 0.25, 프레임 수): 실제 차량 화재(야간, 흔들리는 휴대폰 영상) 167 → **133 유지**, 처음 확정까지 약 0.6초 지연. 사고 차 전조등·비상등(T11) 129 → 0 (전부 관제자 확인), 사고 차 전조등(T5) 84 → 0, 노란 노면 표시 58 → **25 남음**.
- **못 거르는 것:** 차 밖에 계속 같은 자리에 있는 가짜 불 (노란 노면 표시, 방송 로고). → "불 없음" 사진 추가 학습이 필요. 진짜 화재 영상은 1개로만 확인함.

## 폴더 구성

```
share_vision/
├─ README.md               ← 지금 이 파일
├─ vision.py               ← 세 모델을 한 번에 돌리는 코드
├─ vision_config.yaml      ← 모델 경로·기준값
├─ get_weights.py          ← 가중치를 GitHub 릴리스에서 받고 확인 (이 저장소용)
├─ RELEASES.md             ← 모델 릴리스 기록 (팀원 저장소 share_model과 같은 내용)
├─ 정해둔_규칙.md           ← (참고) 사고 범위 계산에 쓰려고 정해 둔 규칙과 근거
└─ models/
   ├─ README.md, weights.json   ← 어느 릴리스의 어느 파일인지 + 해시
   ├─ 1_vehicle/  best_ov_v1.pt, best.pt(예전), yolo26s_coco.pt(직접 받기)
   ├─ 2_state/    state_d3_s1.pt, state_v3_notoy_s2.pt(예전)
   └─ 3_fire/     best.pt
```

## 설치

```bash
pip install ultralytics pyyaml opencv-python
```
- 재강 PC에서 쓴 버전: Python 3.14.3, PyTorch 2.15.0 (CUDA), **Ultralytics 8.4.163**. 버전이 크게 다르면 결과가 조금 달라질 수 있다.
- 동작 확인 (11-12): Linux + CPU + Ultralytics 8.4.211에서 시험 사진 2장 결과가 재강 PC 결과와 같게 나옴 (확률 차이 0.002 이하).
- 장치는 자동 선택: CUDA → Apple `mps` → `cpu`. 맥북에서는 `mps`로 돈다 (**맥에서 실제로 돌려 본 적은 아직 없음**. 안 되면 `--device cpu`).

## 사용법

### 명령으로 확인
```bash
python vision.py --source 사진.jpg
python vision.py --source 사진폴더 --name test1
python vision.py --source 영상.mp4 --every 10      # 10프레임마다 한 번
```
→ `runs/<name>/`에 결과 그림과 `results.jsonl`이 생긴다.
그림 색: 초록 = 정상, 주황 = 파손, 빨강 = 전복, 흰색 = 애매(`?이유`), 주황 박스 = 불, 회색 박스 = 연기.

### 코드에서
```python
from vision import VisionModels, imread
vm = VisionModels("vision_config.yaml")   # 처음 한 번만 (모델 4개를 읽음)
r = vm.run(imread("사진.jpg"))            # OpenCV BGR 이미지(numpy)를 넣어도 됨: vm.run(frame)
for v in r["vehicles"]:
    print(v["id"], v["state"], v["box"])
```

## 출력 형식 (`vm.run()`이 돌려주는 dict)

```json
{
  "image_size": [1920, 1080],
  "vehicles": [
    {"id": 0, "box": [414.3, 867.3, 784.2, 1019.0], "det_conf": 0.892, "vtype": "car",
     "probs": {"damaged": 0.012, "normal": 0.337, "overturned": 0.65},
     "state": "overturned", "rule": "top1"}
  ],
  "fires": [
    {"id": 0, "cls": "fire", "conf": 0.48, "box": [1045.7, 603.7, 1555.7, 893.9]}
  ]
}
```

| 필드 | 뜻 |
|---|---|
| `box` | `[x1, y1, x2, y2]` 픽셀. 왼쪽 위가 (0, 0) |
| `det_conf` | 1번 탐지 확신도 |
| `vtype` | 박스를 낸 모델의 클래스 이름. 1번 모델이면 `vehicle`, COCO 보조 모델이면 `car`/`bus`/`truck` |
| `probs` | 2번 확률. 박스가 너무 작으면(긴 변 24px 미만) `null` |
| `state` | `normal` / `damaged` / `overturned` / `uncertain` / `unchecked`(ROI 밖, 판정 안 함) |
| `in_roi`, `stopped` | (12-01) ROI 안인지 / 멈춘 차인지(`null` = 아직 모름) |
| `fires[].status`, `fires_review`, `fires_dropped` | (12-06 밤) 영상·추적일 때 불·연기 거르기 결과. 위 절 참고 |
| `move`, `risk_avg`, `root_id` | (12-06) 영상·추적일 때: 최근 30프레임 움직임(박스 긴 변 대비) / 위험 점수 평균 / 번호가 바뀌어도 이어지는 처음 번호. 사진이면 `null`·`null`·`id` |
| `rule` | `state`를 정한 이유. (위 예시는 실제 시험 사진 결과인데, 사실은 **파손된 차를 '전복'으로 판정한 오답**이다 — 2번 README 참고) `top1`(1등 그대로), `low_conf`(최고 확률 0.6 미만), `risky_normal`(정상 1등이지만 파손+전복 ≥ 0.3), `too_small`, `small_margin` |
| `fires[].cls` | `fire`(불꽃) 또는 `smoke`(연기) |

- **`uncertain`은 학습한 클래스가 아니라 규칙**이다. 모델이 자신 없으면 관제자에게 넘기라는 뜻.
- 차량 id는 사진 안에서만 의미가 있다 (영상 프레임 사이 추적은 하지 않음).

## 여기서 하지 않는 것

1. **픽셀 → 도로 mm 좌표 변환.** 공통 규격(구현 계획 4절: x = 진행 방향, y = 가로, mm)으로 바꾸는 부분은 따로 만들어야 한다.
   - 참고: 박스의 **아랫변 가운데 점**이 차가 땅에 닿은 점에 가장 가깝다. 박스 네 모서리를 바닥으로 보면 비스듬한 카메라에서 차 길이가 3~6배로 부풀었다 (재강 시험, 11-12).
2. **사고 범위(Zone) 계산.** 어떤 차를 묶고 여유를 얼마나 둘지는 `정해둔_규칙.md`에 정리해 두었다.
3. **차선 인식(4번).** 보류. 지금은 클릭으로 차선을 찍어 설정 파일로 쓰는 방식.

## 모델 상태 요약 (자세한 내용은 [`docs/models/`](../docs/models/))

| # | 모델 | 버전 | 한 줄 요약 |
|---|---|---|---|
| 1 | 차량 탐지 | `best_ov_v1` (models-v3) | 뒤집힌 차를 학습에 추가. 위에서 본 옆으로 누운 차는 아직 놓치는 장면 있음, 사람 다리·의자 오탐 조금 |
| 2 | 상태 분류 | `state_d3_s1` (models-v4) | 실차 전복 사진 회전 학습으로 누운 차를 거의 안 놓침. 대신 정상 차 절반을 관제자 확인 |
| 3 | 화재 탐지 | `dfire_v1` | 지상 시점 데이터로 배움. 밤 조명·전조등을 불로 잡는 경우 있어 `fire_filter`로 거름 |

실제 CCTV 사고 사진 30장(TAD, 학습에 안 쓴 사진) 시험 결과 (11-12, 당시 모델): 사고 차를 위험으로 잡은 사진 6장, 애매로 넘긴 사진 5장, **놓친 사진 19장**. 놓친 원인 대부분이 2번 모델. 이후 모델로는 다시 재지 않았다.

## 가중치 받기 (GitHub Releases)

가중치(`.pt`)는 용량이 커서 git에 넣지 않는다. GitHub 릴리스에 첨부해 두고, 어느 릴리스의 어느 파일을 쓰는지만 `models/weights.json`에 적는다.
이 저장소는 비공개라 [GitHub CLI](https://cli.github.com) 설치와 `gh auth login`이 필요하다.

```bash
python get_weights.py fetch     # weights.json과 다른 가중치만 받아 models/ 아래에 채움
python get_weights.py check     # 지금 가진 가중치가 weights.json과 같은지 확인
```

- 릴리스 파일 이름은 폴더 이름을 앞에 붙인 것이다 (`2_state/state_d3_s1.pt` → `2_state-state_d3_s1.pt`).
- COCO 보조 모델은 직접 학습한 것이 아니라 릴리스에 없다. Ultralytics 공식 `yolo26s.pt`를 받아 `models/1_vehicle/yolo26s_coco.pt`로 저장하거나, `vision_config.yaml`에서 `coco: none`.
- 팀원 저장소(`share_model/`)는 `weights.py`로 같은 방식을 쓴다.

## 모델 바꾸기

- 새 `best.pt`를 해당 폴더에 덮어쓰거나, `vision_config.yaml`의 경로만 바꾸면 된다. 코드는 그대로. 새 릴리스로 올리면 `models/weights.json`도 같이 고친다.
- 2번 모델을 바꿀 때는 **자르기 방식(`pad` 0.15, 정사각형)과 입력 크기(224)가 학습 때와 같은지** 확인한다.
