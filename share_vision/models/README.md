# models/

가중치(`.pt`)는 git에 넣지 않는다. GitHub 릴리스(**models-v4**)에 있고, 파일 목록과 해시는 `weights.json`.

```bash
cd share_vision
python get_weights.py fetch   # 비공개 저장소라 gh auth login 필요
python get_weights.py check
```

| 폴더 | 지금 쓰는 파일 | 되돌리기용 | 설명 |
|---|---|---|---|
| `1_vehicle/` | `best_ov_v1.pt` (+ `yolo26s_coco.pt` 직접 받기) | `best.pt` | [docs/models/1_vehicle.md](../../docs/models/1_vehicle.md) |
| `2_state/` | `state_d3_s1.pt` | `state_v3_notoy_s2.pt` | [docs/models/2_state.md](../../docs/models/2_state.md) |
| `3_fire/` | `best.pt` | — | [docs/models/3_fire.md](../../docs/models/3_fire.md) |

`yolo26s_coco.pt`는 Ultralytics 공식 `yolo26s.pt`(COCO)를 받아 이 이름으로 저장한 것이다. 안 쓰려면 `vision_config.yaml`의 `coco: none`.
