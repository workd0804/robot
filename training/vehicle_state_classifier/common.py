"""2번 모델(차량 상태 분류) 공통 함수.

학습용 이미지를 자를 때와 실제로 돌릴 때 **같은 자르기 함수**를 써야 한다.
자르는 방식이 다르면(여백, 정사각형 여부) 학습 때와 다른 이미지를 보게 되어 성능이 떨어진다.
"""
from __future__ import annotations

import numpy as np

# 클래스 이름 = 폴더 이름. Ultralytics는 폴더 이름을 알파벳순으로 번호를 매긴다
# (damaged=0, normal=1, overturned=2). 번호가 아니라 이름으로만 다룬다.
CLASSES = ("normal", "damaged", "overturned")
DANGER = ("damaged", "overturned")  # 놓치면 안 되는 클래스
UNCERTAIN = "uncertain"             # 학습 클래스가 아님. 규칙으로 판정 → 관제자 확인

# 기본값. 실제 값은 evaluate.py의 val 실험으로 정해 문서에 기록한다.
DEFAULT_PAD = 0.15        # 박스 긴 변 대비 여백 비율 (주변 잔해·도로를 조금 보게 함)
DEFAULT_CONF = 0.6        # 최고 확신도가 이보다 낮으면 애매
DEFAULT_MARGIN = 0.2      # 1등-2등 확신도 차이가 이보다 작으면 애매


def crop_square(img: np.ndarray, box_xyxy, pad: float = DEFAULT_PAD, fill: int = 114) -> np.ndarray:
    """박스 중심 기준으로 정사각형(긴 변 × (1+2*pad))을 잘라 낸다.

    - 정사각형으로 자르는 이유: 분류 모델은 입력을 정사각형으로 줄이므로,
      긴 차량을 그대로 넣으면 찌그러진다. 항공 시점은 차량 방향이 제각각이라 더 심하다.
    - 이미지 밖으로 나간 부분은 회색(114)으로 채운다 (Ultralytics 기본 채움 색).
    """
    h, w = img.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in box_xyxy]
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    side = max(x2 - x1, y2 - y1) * (1 + 2 * pad)
    side = max(int(round(side)), 2)
    sx1 = int(round(cx - side / 2))
    sy1 = int(round(cy - side / 2))
    sx2, sy2 = sx1 + side, sy1 + side

    out = np.full((side, side, img.shape[2]) if img.ndim == 3 else (side, side), fill, dtype=img.dtype)
    ix1, iy1 = max(sx1, 0), max(sy1, 0)
    ix2, iy2 = min(sx2, w), min(sy2, h)
    if ix2 > ix1 and iy2 > iy1:
        out[iy1 - sy1:iy2 - sy1, ix1 - sx1:ix2 - sx1] = img[iy1:iy2, ix1:ix2]
    return out


def probs_by_name(probs, names: dict) -> dict:
    """Ultralytics 결과의 확률 벡터를 {클래스 이름: 확률}로 바꾼다."""
    p = probs.data.cpu().numpy() if hasattr(probs, "data") else np.asarray(probs)
    return {names[i]: float(p[i]) for i in range(len(p))}


def decide(p: dict, conf: float = DEFAULT_CONF, margin: float = DEFAULT_MARGIN) -> str:
    """확률로 최종 판정. 애매하면 'uncertain'.

    애매 규칙 (문서 2.1):
      1) 최고 확신도 < conf, 또는
      2) 1등 - 2등 < margin
    """
    ranked = sorted(p.items(), key=lambda kv: kv[1], reverse=True)
    (top, p1), (_, p2) = ranked[0], ranked[1]
    if p1 < conf or (p1 - p2) < margin:
        return UNCERTAIN
    return top


def active_classes(names) -> tuple[str, ...]:
    """CLASSES 중 실제로 쓰는 것만 (순서 유지). 정상/전복 2클래스로 시작할 수 있게 한다 (2026-11-09).

    names: 클래스 이름 모음 (폴더 이름, 모델의 names 등)
    """
    act = tuple(c for c in CLASSES if c in set(names))
    if "normal" not in act or len(act) < 2:
        raise SystemExit(f"클래스가 {act} 뿐. 'normal'과 위험 클래스(damaged/overturned) 중 하나 이상이 필요")
    return act


def class_dirs_with_images(root) -> list[str]:
    from pathlib import Path
    root = Path(root)
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    return [c for c in CLASSES if (root / c).is_dir() and any(p.suffix.lower() in exts for p in (root / c).iterdir())]


def pick_device() -> str:
    import torch
    if torch.cuda.is_available():
        return "0"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"
