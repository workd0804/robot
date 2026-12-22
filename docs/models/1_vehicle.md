# 1번 모델: 차량 탐지

사진 전체에서 차의 위치(박스)를 찾는다. 상태(정상·파손·전복)는 2번 모델이 판단한다.

| 항목 | 값 |
|---|---|
| 지금 쓰는 파일 | `models/1_vehicle/best_ov_v1.pt` (학습 이름 `visdrone_ov_v1`, models-v3부터) |
| 예전 파일 | `models/1_vehicle/best.pt` (`visdrone_v1-2`, models-v2까지. 되돌릴 때용) |
| 모델 | YOLO26s, 입력 960, 100 epoch(조기 종료 95), 학습 설정 `training/vehicle_detector/run_config/visdrone_ov_v1/` |
| 클래스 | `vehicle` 하나 (VisDrone의 car·van·truck·bus를 합침) |
| 학습 데이터 | VisDrone2019-DET (드론 시점 실제 도로, train 6,471장) + **2번 학습 데이터의 전복 사진 141장에 차 박스를 직접 달아 추가** (CVAT 검수) |
| 증강 | 회전 180°, 상하·좌우 반전 (위에서 본 시점이라 차 방향이 제각각) |
| 보조 모델 | Ultralytics 공식 COCO 모델(`yolo26s_coco.pt`, car·bus·truck만)을 같이 돌려 박스를 합침. 직접 학습한 것이 아니라 릴리스에 넣지 않음 |

## 성능

| 시험 | 예전 1번 (`best.pt`) | 지금 1번 (`best_ov_v1.pt`) |
|---|---|---|
| VisDrone val mAP50 / mAP50-95 | 0.862 / 0.580 | 0.859 / 0.579 |
| 전복 사진 val, 뒤집힌 차 찾음 | 3/18 | **15/18** |
| 전복 사진 test, 뒤집힌 차 찾음 | 4/13 | **11/13** |
| 위에서 본 180도 전복 (생성형 이미지 5장, 참고용) | 2/5 | **5/5** |

![학습 곡선](graphs/1_vehicle_results.png)
![PR 곡선](graphs/1_vehicle_pr.png)
![F1 곡선](graphs/1_vehicle_f1.png)
![혼동행렬](graphs/1_vehicle_confusion.png)

그래프는 VisDrone val 기준이다. **시연 카메라·누운 차에서의 성능을 뜻하지 않는다.**

## 알려진 한계

- **위에서 본 옆으로 누운(90도) 차를 놓치는 장면이 있다.** 학습 데이터에 위에서 본 옆모습 차가 거의 없다. COCO 보조 모델이 일부 메우지만(휴대폰 시험 영상에서 누운 차 박스 90% 이상), 시연 카메라 웹 시험에서 누운 모형을 못 잡은 경우가 있었다 (12-20, 미해결).
- 차가 아닌 것을 차로 잡는 경우가 예전보다 조금 늘었다: 사람 다리·흰 신발, 의자, 마커 없는 로봇.
- 화면을 채우는 큰 트럭은 박스가 쪼개지거나 부정확하고, 먼 작은 차는 놓친다.
- 시연 카메라 렌즈 왜곡(술통형, k1 ≈ -0.45)이 강해 화면 가장자리 차를 놓칠 수 있다. 영상을 펴서 넣는 방법은 시험 전.

## 라이선스

- VisDrone: 배포 페이지마다 비상업 조건 표기가 달라 확인 필요. 그래서 이 저장소와 릴리스는 비공개. 인용: Zhu et al., "Detection and Tracking Meet Drones Challenge", IEEE TPAMI, 2022.
- Ultralytics(YOLO26 코드·사전학습 가중치): AGPL-3.0.
