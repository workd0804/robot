"""3번 모델(화재 탐지) 공통 값과 함수."""
from __future__ import annotations

# 우리 쪽 클래스 번호는 이것으로 고정한다. D-Fire 원본 번호가 무엇이든 prepare_dataset.py가 이 번호로 바꾼다.
NAMES = {0: "fire", 1: "smoke"}

# D-Fire README에 적힌 전체 박스 수. 원본 클래스 번호를 자동으로 알아내는 데 쓴다 (fire 쪽이 더 많음).
DFIRE_BOXES = {"fire": 14692, "smoke": 11865}

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def pick_device() -> str:
    import torch
    if torch.cuda.is_available():
        return "0"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"
