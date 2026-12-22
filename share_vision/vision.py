"""펜스로봇 비전 모델 묶음 — 사진(또는 영상 프레임) 한 장 → 차량·상태·불/연기 결과 (픽셀 좌표).

    1번 차량 탐지 (VisDrone 학습 + COCO yolo26s 보조, 두 결과를 합침)
    → 차량마다 2번 상태 분류 (정상 / 파손 / 전복, 애매하면 'uncertain')
    → 3번 불·연기 탐지
    (영상) 1번 결과(두 모델을 합친 박스)에 추적기(BoT-SORT/ByteTrack)를 걸어, 같은 차는 프레임이 바뀌어도 같은 id

12-01 변경 (원본: vision_v2backup.py)
    - 2번 모델 v3 (state_v3_notoy_s2) + 새 판정 규칙(mode: risk): 위험 점수(파손+전복)로
      "확실한 정상 / 확실한 위험 / 애매(관제자 확인)" 세 구간. 기준값은 v3 val로 정함 (vision_config.yaml)
    - 관심 구역(ROI): 사고 위치를 알고 출동하는 구조. ROI 안의 차만 2번으로 판정하고,
      밖의 차는 탐지 결과만 남긴다 (state 'unchecked'). 배치 계산에서 장애물로 쓰이므로 지우지 않는다.
    - 멈춘 차 표시(영상·추적일 때): vehicles[].stopped = true / false / null(판단할 만큼 못 봄). 정보만 넘김.

12-06 변경 (원본: vision_v3a_backup.py)
    - ROI 자동(--roi auto, 영상·추적 필요): 멈춘 차 중 위험·애매 판정이 있는 차와 그 주변의 멈춘 차를 묶어
      원을 자동으로 잡는다. 결과에 roi_source("auto"/"manual"/null), roi_candidates(다른 후보 원들) 추가.

12-06 저녁 보완 (원본: vision_v3b_backup.py)
    - 카메라 움직임 보정(CameraMotion), 움직임 계산을 중간값 방식으로(vehicles[].move), 추적 번호 이어받기(root_id),
      위험 점수 평균(risk_avg), 자동 ROI 씨앗 완화·직전 ROI 유지. 결과에 camera_jump 추가. README 참고.
    - 순서 변경: 2번 판정 → 멈춤·자동 ROI (VisionModels.post). 사진 한 장(track=False) 결과는 예전과 같다.

12-06 밤 (원본: vision_v3c_backup.py)
    - 불·연기 거르기(FireFilter, 영상·추적일 때): 1초 넘게 같은 자리에서 잡힌 것만 fires에 남긴다.
      잠깐 잡히거나 지나가는 불빛(pending)은 fires_dropped, 차 박스 안의 작은 불(차 불빛 의심)은 fires_review.
      사진 한 장 결과는 예전과 같다 (fires에 전부). README 참고.

사고 범위 계산, 픽셀 → 도로 mm 좌표 변환은 여기 들어 있지 않다 (README 참고).

코드에서 쓰기:
    from vision import VisionModels, imread
    vm = VisionModels("vision_config.yaml")          # 장치 자동 선택: CUDA → mps → cpu
    result = vm.run(imread("사진.jpg"))               # dict (README "출력 형식"). id는 사진 안 순번
    for frame in 영상_프레임들:                         # 영상·카메라: 프레임 순서대로 track=True
        result = vm.run(frame, track=True)            # id = 프레임 사이 추적 번호
    vm.reset_track()                                  # 다른 영상으로 넘어갈 때

명령으로 확인하기:
    python vision.py --source 사진.jpg
    python vision.py --source 사진폴더 --name test1
    python vision.py --source 영상.mp4                # 영상은 모든 프레임 + 차량 추적이 기본 → 결과 영상(mp4) 하나
    python vision.py --source 영상.mp4 --show         # 처리하면서 창으로도 보기 (q 또는 Esc로 멈춤)
    python vision.py --source 0 --show                # 카메라(장치 번호 0) 실시간
    python vision.py --source 영상.mp4 --track off    # 추적 없이 (예전 방식, id는 프레임 안 순번)
    python vision.py --source 프레임폴더 --track on   # 연속 프레임을 뽑아 둔 폴더를 영상처럼 추적
    python vision.py --source 영상.mp4 --roi center   # 화면 중앙 원(반경은 설정)을 사고 구역으로 (드론이 사고 위에 떠 있을 때)
    python vision.py --source 영상.mp4 --roi 640,360,200   # 중심 x,y와 반경(px)을 직접
    python vision.py --source 영상.mp4 --roi pick     # 첫 장면에서 사고 중심 → 가장자리 순서로 두 번 클릭해 정함
    python vision.py --source 영상.mp4 --roi auto     # (12-06) 멈춘 사고 후보 차 주변을 자동으로 (처음 약 1초는 화면 전체)
    → runs/<name>/ 에 결과 그림과 results.jsonl
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VID_EXT = {".mp4", ".avi", ".mov", ".mkv"}
VEH_NAMES = {"car", "van", "truck", "bus", "vehicle", "cars"}  # COCO 모델에서 차량으로 쓸 클래스

NORMAL, DAMAGED, OVERTURNED, UNCERTAIN = "normal", "damaged", "overturned", "uncertain"
UNCHECKED = "unchecked"  # ROI 밖이라 2번 판정을 하지 않은 차 (12-01)
DANGER = (DAMAGED, OVERTURNED)


# ───────────── 입출력 (한글·공백 경로에서도 동작) ─────────────
def imread(p) -> np.ndarray | None:
    data = np.fromfile(str(p), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None


def imwrite(p, im) -> None:
    p = Path(p)
    ok, buf = cv2.imencode(p.suffix or ".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 92])
    if ok:
        buf.tofile(str(p))


def pick_device() -> str:
    import torch
    if torch.cuda.is_available():
        return "0"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


# ───────────── 2번 모델: 학습 때와 반드시 같아야 하는 부분 ─────────────
def crop_square(img: np.ndarray, box_xyxy, pad: float = 0.15, fill: int = 114) -> np.ndarray:
    """박스 중심 기준 정사각형(긴 변 × (1 + 2·pad))으로 자른다. 화면 밖은 회색(114).
    2번 학습 데이터를 만들 때 쓴 함수(vehicle_state_classifier/common.py)와 똑같다. 바꾸면 성능이 떨어진다."""
    h, w = img.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in box_xyxy]
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    side = max(int(round(max(x2 - x1, y2 - y1) * (1 + 2 * pad))), 2)
    sx1, sy1 = int(round(cx - side / 2)), int(round(cy - side / 2))
    sx2, sy2 = sx1 + side, sy1 + side
    out = np.full((side, side, img.shape[2]) if img.ndim == 3 else (side, side), fill, dtype=img.dtype)
    ix1, iy1, ix2, iy2 = max(sx1, 0), max(sy1, 0), min(sx2, w), min(sy2, h)
    if ix2 > ix1 and iy2 > iy1:
        out[iy1 - sy1:iy2 - sy1, ix1 - sx1:ix2 - sx1] = img[iy1:iy2, ix1:ix2]
    return out


def decide_state(p: dict | None, s: dict) -> tuple[str, str]:
    """확률 → 최종 상태와 그 이유(rule). s["mode"]가 "risk"이면 decide_state_risk (12-01 기본).

    아래는 예전 규칙(mode: classic, state_v2용).
      too_small    : 박스가 작아 분류하지 않음 → uncertain
      low_conf     : 최고 확률 < conf → uncertain
      small_margin : 1등 - 2등 < margin → uncertain (3클래스에서 conf 0.6이면 사실상 작동 안 함)
      risky_normal : 정상이 1등이어도 파손+전복 확률 합 ≥ risky_sum → uncertain
      top1         : 1등 클래스 그대로
    """
    if p is None:
        return UNCERTAIN, "too_small"
    if s.get("mode", "classic") == "risk":
        return decide_state_risk(p, s)
    ranked = sorted(p.items(), key=lambda kv: kv[1], reverse=True)
    (top, p1), (_, p2) = ranked[0], ranked[1]
    if p1 < s["conf"]:
        return UNCERTAIN, "low_conf"
    if p1 - p2 < s["margin"]:
        return UNCERTAIN, "small_margin"
    if top == NORMAL and sum(p.get(c, 0.0) for c in DANGER) >= s["risky_sum"]:
        return UNCERTAIN, "risky_normal"
    return top, "top1"


def decide_state_risk(p: dict, s: dict) -> tuple[str, str]:
    """(12-01) 위험 점수 r = 파손 + 전복 확률 하나로 세 구간을 나눈다.
      r <= normal_max  → normal                (auto_normal: 확실한 정상)
      r >= danger_min  → 파손·전복 중 큰 쪽     (auto_danger: 확실한 위험)
      그 사이          → uncertain             (review: 관제자 확인)
    기준값은 v3 val(위험 67, 정상 210)에서 "놓침 0, 오경보 0"이면서 자동 판정이 가장 많은 값으로 정했다.
    val이 작아서 실제로는 조금 틀릴 수 있다 (test 확인값은 2번 README)."""
    r = sum(p.get(c, 0.0) for c in DANGER)
    if r <= s["normal_max"]:
        return NORMAL, "auto_normal"
    if r >= s["danger_min"]:
        return (OVERTURNED if p.get(OVERTURNED, 0.0) > p.get(DAMAGED, 0.0) else DAMAGED), "auto_danger"
    return UNCERTAIN, "review"


# ───────────── 관심 구역(ROI) ─────────────
def parse_roi(text: str | None):
    """명령줄 --roi 값 → ROI 설정 dict 또는 None(설정 파일 따름).
    off / center / pick / "x,y,r"(px)."""
    if text is None:
        return None
    t = text.strip().lower()
    if t in ("off", "center", "pick", "auto"):
        return {"mode": t}
    try:
        x, y, r = (float(v) for v in t.split(","))
    except ValueError:
        raise SystemExit(f"--roi 형식 오류: {text!r} (off / center / pick / auto / x,y,반경px)")
    return {"mode": "fixed", "center": [x, y], "radius_px": r}


def resolve_roi(roi: dict | None, w: int, h: int):
    """ROI 설정 → (cx, cy, r) 픽셀 또는 None(꺼짐).
    center: 화면 중앙, 반경 = 짧은 변 × radius_frac (radius_px가 있으면 그 값)."""
    mode = roi.get("mode", "off") if roi else "off"
    if mode in ("off", False, None, "auto"):  # YAML에서 따옴표 없는 off는 False로 읽힘. auto는 AutoROI가 따로 계산
        return None
    r = roi.get("radius_px") or roi.get("radius_frac", 0.35) * min(w, h)
    if mode == "center":
        return (w / 2, h / 2, float(r))
    if mode == "fixed":
        cx, cy = roi["center"]
        return (float(cx), float(cy), float(r))
    raise SystemExit(f"ROI mode를 알 수 없음: {roi.get('mode')} (off / center / fixed)")


def box_in_roi(box, roi) -> bool:
    """박스의 어느 부분이라도 원 안에 들어오면 ROI 안 (사고 차가 걸쳐 있어도 놓치지 않게)."""
    if roi is None:
        return True
    cx, cy, r = roi
    x1, y1, x2, y2 = box
    dx, dy = max(x1 - cx, 0.0, cx - x2), max(y1 - cy, 0.0, cy - y2)
    return dx * dx + dy * dy <= r * r


def pick_roi(im) -> dict:
    """첫 장면을 띄우고 사고 중심 → 가장자리를 차례로 클릭. Enter/Space 확정, r 다시, Esc 취소."""
    pts, win = [], "ROI: click center, then edge (Enter=ok, r=reset, Esc=cancel)"
    def on(ev, x, y, *_):
        if ev == cv2.EVENT_LBUTTONDOWN and len(pts) < 2:
            pts.append((x, y))
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win, on)
    while True:
        vis = im.copy()
        for q in pts:
            cv2.circle(vis, q, 5, (0, 255, 255), -1)
        if len(pts) == 2:
            r = int(np.hypot(pts[1][0] - pts[0][0], pts[1][1] - pts[0][1]))
            cv2.circle(vis, pts[0], r, (0, 255, 255), 2)
        cv2.imshow(win, vis)
        k = cv2.waitKey(20) & 0xFF
        if k in (13, 32) and len(pts) == 2:
            break
        if k == ord("r"):
            pts.clear()
        if k == 27:
            cv2.destroyWindow(win)
            raise SystemExit("ROI 지정 취소")
    cv2.destroyWindow(win)
    r = float(np.hypot(pts[1][0] - pts[0][0], pts[1][1] - pts[0][1]))
    print(f"ROI: --roi {pts[0][0]},{pts[0][1]},{r:.0f}  (다음부터 이 값을 그대로 쓰면 됨)")
    return {"mode": "fixed", "center": list(pts[0]), "radius_px": r}


# ───────────── 카메라 움직임 (영상) ─────────────
class CameraMotion:
    """(12-06b) 연속 프레임 사이 카메라 움직임(이동·회전·확대)을 배경 특징점으로 추정한다.
    차 박스 안의 점은 빼고(차가 움직여도 카메라 움직임으로 착각하지 않게) 광류(LK) + RANSAC으로
    닮음 변환(2×3 행렬, 이전 화면 좌표 → 현재 화면 좌표)을 구한다.
    추정이 실패하거나 한 프레임에 너무 크게 바뀌면(빠른 확대·장면 전환) jump=True."""

    def __init__(self, width: int = 480, min_inliers: int = 30, jump_shift: float = 0.06, jump_scale: float = 0.08):
        self.w, self.min_in, self.jump_shift, self.jump_scale = width, min_inliers, jump_shift, jump_scale
        self.prev = None

    def update(self, im, boxes=()) -> tuple[np.ndarray | None, bool]:
        """→ (A, jump). A: 2×3 행렬(원래 해상도), 움직임이 거의 없으면 None."""
        h0, w0 = im.shape[:2]
        s = self.w / w0
        g = cv2.cvtColor(cv2.resize(im, (self.w, max(1, int(round(h0 * s))))), cv2.COLOR_BGR2GRAY)
        prev, self.prev = self.prev, g
        if prev is None or prev.shape != g.shape:
            return None, False
        mask = np.full(prev.shape, 255, np.uint8)
        for b in boxes:
            x1, y1, x2, y2 = (int(t * s) for t in b)
            mask[max(y1, 0):max(y2, 0), max(x1, 0):max(x2, 0)] = 0
        pts = cv2.goodFeaturesToTrack(prev, 400, 0.01, 8, mask=mask)
        if pts is None or len(pts) < self.min_in:
            return None, True
        nxt, st, _ = cv2.calcOpticalFlowPyrLK(prev, g, pts, None, winSize=(21, 21), maxLevel=4)
        ok = st.ravel() == 1
        if ok.sum() < self.min_in:
            return None, True
        A, inl = cv2.estimateAffinePartial2D(pts[ok], nxt[ok], method=cv2.RANSAC, ransacReprojThreshold=2.0)
        if A is None or inl is None or inl.sum() < self.min_in:
            return None, True
        A = A.astype(np.float64)
        A[:, 2] /= s
        scale = float(np.sqrt(abs(np.linalg.det(A[:, :2]))))
        shift = float(np.hypot(A[0, 2], A[1, 2]))
        if shift > self.jump_shift * w0 or abs(scale - 1) > self.jump_scale:
            return None, True
        if shift < 0.5 and abs(scale - 1) < 0.002:
            return None, False
        return A, False


def warp_pts(A, xy: np.ndarray) -> np.ndarray:
    return xy @ A[:, :2].T + A[:, 2]


def warp_box(A, b):
    p = warp_pts(A, np.array([[b[0], b[1]], [b[2], b[3]]], dtype=np.float64))
    return [float(p[:, 0].min()), float(p[:, 1].min()), float(p[:, 0].max()), float(p[:, 1].max())]


def risk_of(v) -> float | None:
    p = v.get("probs")
    return sum(p.get(c, 0.0) for c in DANGER) if p else None


# ───────────── 추적 기록: 멈춘 차, 번호 이어받기, 위험 점수 평균 (영상) ─────────────
class StopJudge:
    """추적 번호별 최근 frames 프레임 기록으로 멈춘 차를 판단한다.

    (12-06b 변경, 원본 vision_v3b_backup.py)
    - 움직임 = (앞쪽 1/3 프레임 중심의 중간값 ↔ 뒤쪽 1/3 중간값) 거리 / 박스 긴 변 중간값 → vehicles[].move.
      예전(최근 프레임과 가장 먼 점)은 사람이 가리거나 박스가 두 차를 오가며 흔들리면 멈춘 사고 차도 '움직임'으로 봤다.
      stopped = move < move_frac.
    - 카메라 움직임 보정(CameraMotion): 기록해 둔 위치를 매 프레임 카메라 움직임만큼 옮겨, 화면이 흘러도
      멈춘 차는 멈춘 차로 본다. 추정 실패·급격한 변화(jump)면 기록을 모두 지운다 (다시 frames 프레임 필요).
    - 번호 이어받기: 처음 보는 번호의 박스가 최근 relink_frames 안에 사라진 번호의 마지막 박스와
      IoU ≥ relink_iou 이면 그 기록을 이어받는다 (멈춘 차는 제자리라 잘 맞음). vehicles[].root_id = 처음 번호.
    - 위험 점수(파손+전복) 평균: 최근 frames 프레임 평균 → vehicles[].risk_avg (확률이 없는 프레임은 뺌).
    """

    def __init__(self, frames: int = 30, move_frac: float = 0.1, relink_frames: int = 60, relink_iou: float = 0.3,
                 camera: bool = True):
        self.frames, self.move_frac = frames, move_frac
        self.relink_frames, self.relink_iou = relink_frames, relink_iou
        self.cam = CameraMotion() if camera else None
        self.hist: dict[int, list] = {}     # id → [[cx, cy, size, risk|None], ...] (현재 화면 좌표)
        self.last: dict[int, tuple] = {}    # id → (마지막 박스(현재 화면 좌표), 마지막 본 프레임)
        self.root: dict[int, int] = {}
        self.t = 0
        self.A, self.jump = None, False     # 이번 프레임 카메라 움직임 (AutoROI도 씀)

    def reset(self) -> None:
        self.hist.clear(); self.last.clear()

    def update(self, im, vehicles: list[dict]) -> None:
        self.t += 1
        self.A, self.jump = (None, False)
        if self.cam is not None and im is not None:
            self.A, self.jump = self.cam.update(im, [v["box"] for v in vehicles])
        if self.jump:
            self.reset()
        elif self.A is not None:
            for h in self.hist.values():
                if h:
                    xy = warp_pts(self.A, np.array([[a[0], a[1]] for a in h], dtype=np.float64))
                    sc = float(np.sqrt(abs(np.linalg.det(self.A[:, :2]))))
                    for a, q in zip(h, xy):
                        a[0], a[1], a[2] = float(q[0]), float(q[1]), a[2] * sc
            self.last = {k: (warp_box(self.A, b), f) for k, (b, f) in self.last.items()}
        now = {v["id"] for v in vehicles}
        for k in [k for k, (_, f) in self.last.items() if self.t - f > self.relink_frames]:
            self.last.pop(k, None); self.hist.pop(k, None)
        for v in vehicles:
            vid = v["id"]
            if vid not in self.hist:  # 처음 보는 번호: 같은 자리에서 최근 사라진 번호가 있으면 이어받기
                best, bi = None, self.relink_iou
                for oid, (ob, _) in self.last.items():
                    if oid not in now and oid in self.hist:
                        s = iou(ob, v["box"])
                        if s >= bi:
                            best, bi = oid, s
                if best is not None:
                    self.hist[vid] = self.hist.pop(best)
                    self.last.pop(best, None)
                    self.root[vid] = self.root.get(best, best)
            v["root_id"] = self.root.get(vid, vid)
            x1, y1, x2, y2 = v["box"]
            h = self.hist.setdefault(vid, [])
            h.append([(x1 + x2) / 2, (y1 + y2) / 2, max(x2 - x1, y2 - y1), risk_of(v)])
            del h[:-self.frames]
            self.last[vid] = (list(v["box"]), self.t)
            rs = [a[3] for a in h if a[3] is not None]
            v["risk_avg"] = round(float(np.mean(rs)), 3) if rs else None
            if len(h) < self.frames:
                v["stopped"], v["move"] = None, None
                continue
            k = max(1, self.frames // 3)
            a0 = np.median(np.array([[a[0], a[1]] for a in h[:k]]), axis=0)
            a1 = np.median(np.array([[a[0], a[1]] for a in h[-k:]]), axis=0)
            size = float(np.median([a[2] for a in h]))
            move = float(np.hypot(*(a1 - a0))) / max(size, 1e-6)
            v["move"] = round(move, 3)
            v["stopped"] = bool(move < self.move_frac)


class AutoROI:
    """(12-06) 멈춘 차를 근거로 관심 구역을 자동으로 잡는다. (12-06b 수정, 원본 vision_v3b_backup.py)

    1. 씨앗: 확률이 있고 위험 점수 평균(risk_avg) > seed_min(state.normal_max) 이면서
       a) 움직임(move) < seed_move (멈췄거나 '확실히 움직이지는 않는' 차), 또는
       b) 아직 멈춤 판단 전(move 없음)이지만 2번이 확실한 위험(auto_danger)으로 본 차 (처음 1초·번호가 바뀐 직후용).
       확실히 움직이는 차(move ≥ seed_move)는 씨앗이 아니다. 위험 점수 평균 큰 순.
    2. 묶기: 씨앗과 박스 사이 거리 ≤ gap × (화면 속 차 긴 변 중간값)인 멈춘 차(stopped)를 한 단계만 붙인다.
    3. 원: 묶음 박스 전체를 덮는 원 × (1 + margin), 반경은 최소 min_radius × 차 긴 변 중간값.
    4. 후보가 여러 개면 위험 점수 평균이 가장 큰 것을 ROI로, 나머지는 roi_candidates.
       직전 ROI 안에 씨앗이 없더라도, 그 안에 위험 점수 평균 > seed_min 이고 분명히 달리지는 않는(move < keep_move) 차가 남아 있으면
       직전 ROI를 '지지'된 것으로 보고, 다른 후보가 switch 이상 높을 때만 옮긴다 (사고 차가 잠깐 씨앗 조건에서 빠져도 유지).
    5. 후보도 지지도 없으면 hold_frames 동안 직전 ROI를 유지한다.
    6. 카메라가 움직이면 직전 ROI도 같이 옮기고, 카메라가 급격히 바뀌면(jump) ROI를 지운다 → 화면 전체 판정(안전한 쪽).
    한계: 사고 차를 2번이 normal로 확신하면 씨앗이 되지 못한다. 정체 차량도 멈춰 있고 애매 판정이 흔해 위험 점수에 기댄다."""

    def __init__(self, gap: float = 1.0, margin: float = 0.5, min_radius: float = 1.5, hold_frames: int = 60,
                 switch: float = 0.15, seed_move: float = 0.25, keep_move: float = 0.5):
        self.gap, self.margin, self.min_radius, self.hold, self.switch = gap, margin, min_radius, hold_frames, switch
        self.seed_move, self.keep_move = seed_move, keep_move
        self.seed_min = 0.06  # VisionModels가 state.normal_max로 덮어씀
        self.last = None   # (cx, cy, r, score)
        self.age = 0

    @staticmethod
    def _gap(a, b) -> float:
        dx = max(a[0] - b[2], b[0] - a[2], 0.0)
        dy = max(a[1] - b[3], b[1] - a[3], 0.0)
        return float(np.hypot(dx, dy))

    @staticmethod
    def _score(v) -> float:
        r = v.get("risk_avg")
        return float(r) if r is not None else (risk_of(v) or 0.0)

    def _keeps(self, v) -> bool:
        """직전 ROI를 지지하는 차: 확률이 있고 위험 점수 평균 > seed_min, 그리고 '분명히 달리는' 차가 아님(move < keep_move).
        씨앗 조건(seed_move)보다 느슨하게 둬서, 사람·가림으로 박스가 흔들려도 한 번 잡은 사고 차를 놓지 않게 한다."""
        return (bool(v.get("probs")) and self._score(v) > self.seed_min
                and (v.get("move") is None or v["move"] < self.keep_move))

    def _is_seed(self, v) -> bool:
        if not v.get("probs") or self._score(v) <= self.seed_min:
            return False
        if v.get("move") is not None:
            return v["move"] < self.seed_move
        return v.get("rule") == "auto_danger"

    def update(self, vehicles: list[dict], A=None, jump: bool = False):
        if jump:
            self.last, self.age = None, 0
        elif A is not None and self.last is not None:
            cx, cy, r, sc = self.last
            q = warp_pts(A, np.array([[cx, cy]], dtype=np.float64))[0]
            self.last = (float(q[0]), float(q[1]), r * float(np.sqrt(abs(np.linalg.det(A[:, :2])))), sc)
        sizes = [max(v["box"][2] - v["box"][0], v["box"][3] - v["box"][1]) for v in vehicles]
        unit = float(np.median(sizes)) if sizes else 0.0
        stopped = [v for v in vehicles if v.get("stopped")]
        seeds = sorted((v for v in vehicles if self._is_seed(v)), key=lambda v: -self._score(v))
        cands, used = [], set()
        for sd in seeds:
            if id(sd) in used:
                continue
            group = [sd] + [o for o in stopped if o is not sd and id(o) not in used
                            and self._gap(sd["box"], o["box"]) <= self.gap * unit]
            used.update(id(v) for v in group)
            x1 = min(v["box"][0] for v in group); y1 = min(v["box"][1] for v in group)
            x2 = max(v["box"][2] for v in group); y2 = max(v["box"][3] for v in group)
            r = max(0.5 * np.hypot(x2 - x1, y2 - y1) * (1 + self.margin), self.min_radius * unit)
            cands.append(((x1 + x2) / 2, (y1 + y2) / 2, float(r), self._score(sd)))
        pick = cands[0] if cands else None
        if self.last is not None:
            lx, ly, lr, _ = self.last
            near = [c for c in cands if np.hypot(c[0] - lx, c[1] - ly) <= lr]
            support = [self._score(v) for v in vehicles if self._keeps(v) and box_in_roi(v["box"], (lx, ly, lr))]
            if near and near[0][3] >= pick[3] - self.switch:
                pick = near[0]
            elif not near and support and (pick is None or pick[3] < max(support) + self.switch):
                pick = (lx, ly, lr, max(support))  # 직전 ROI 유지 (안의 사고 후보가 잠깐 씨앗에서 빠짐)
        if pick is not None:
            self.last, self.age = pick, 0
            others = [c for c in cands if c is not pick]
        else:
            others = []
            if self.last is not None:
                self.age += 1
                if self.age > self.hold:
                    self.last = None
        return (self.last[:3] if self.last else None), [[round(t, 3) for t in c] for c in others]


# ───────────── 불·연기 거르기 (영상) ─────────────
class FireFilter:
    """(12-06c) 불·연기 박스를 최근 프레임 기록과 비교해 확정한다 (영상·추적일 때). 원본 vision_v3c_backup.py.

    박스 하나하나를 추적 번호로 잇지 않고, "최근 window_s초 동안 이 자리(박스를 pad만큼 넓힌 범위)에
    같은 종류 박스가 몇 프레임에서 있었나"로 판단한다. 불꽃은 모양이 계속 바뀌어 박스가 쪼개지거나 크기가 출렁이므로
    번호로 이으면 끊긴다 (handheld 화재 영상에서 확인).
    - confirmed: window_s초를 다 봤고, 그중 min_ratio 이상 프레임에서 같은 자리에 잡힘.
      달리는 차 불빛은 1초 동안 같은 자리에 머물지 않아 여기서 빠진다.
    - vehicle_light (불만): 같은 자리 기록의 절반 이상에서 박스가 차 박스 안(겹친 넓이 ≥ light_inside)이고
      차 넓이의 light_rel 미만 → 차 불빛(전조등·후미등·비상등) 의심. 버리지 않고 관제자 확인(fires_review).
    - pending: 그 외 (처음 window_s초, 깜빡이듯 가끔만, 또는 지나가는 불빛) → fires_dropped.
    카메라 움직임(A)이 있으면 기록을 같이 옮긴다. 카메라 급변(jump)에도 기록은 지우지 않는다
    (큰 불은 넓힌 범위 안에서 다시 맞고, 지우면 흔들리는 화면에서 진짜 불이 계속 대기 상태가 됨).
    한계: 같은 자리에 계속 있고 차 밖에 있는 가짜 불(방송 로고, 노란 노면 표시)은 거르지 못한다 → 추가 학습 필요."""

    def __init__(self, fps: float = 30.0, window_s: float = 1.0, min_ratio: float = 0.6, pad: float = 0.5,
                 light_inside: float = 0.8, light_rel: float = 0.15):
        self.W = max(3, int(round(window_s * fps)))
        self.min_ratio, self.pad = min_ratio, pad
        self.light_inside, self.light_rel = light_inside, light_rel
        self.hist: list[list] = []   # 프레임마다 [[cls, box, on_vehicle], ...] (현재 화면 좌표)
        self.t = 0

    def _on_vehicle(self, b, vehicles) -> bool:
        fa = max((b[2] - b[0]) * (b[3] - b[1]), 1e-6)
        for v in vehicles:
            q = v["box"]
            ix = max(0.0, min(b[2], q[2]) - max(b[0], q[0]))
            iy = max(0.0, min(b[3], q[3]) - max(b[1], q[1]))
            va = max((q[2] - q[0]) * (q[3] - q[1]), 1e-6)
            if ix * iy / fa >= self.light_inside and fa / va < self.light_rel:
                return True
        return False

    def _near(self, a, b) -> bool:
        """a를 사방으로 pad × (a 긴 변)만큼 넓힌 범위와 b가 겹치면 같은 자리."""
        m = self.pad * max(a[2] - a[0], a[3] - a[1])
        return not (b[2] < a[0] - m or b[0] > a[2] + m or b[3] < a[1] - m or b[1] > a[3] + m)

    def update(self, fires: list[dict], vehicles: list[dict], A=None, jump: bool = False) -> list[dict]:
        self.t += 1
        if A is not None and not jump:
            for fr in self.hist:
                for h in fr:
                    h[1] = warp_box(A, h[1])
        cur = [[f["cls"], list(f["box"]), f["cls"] == "fire" and self._on_vehicle(f["box"], vehicles)] for f in fires]
        self.hist.append(cur)
        del self.hist[:-self.W]
        for f, c in zip(fires, cur):
            hits, light = 0, 0
            for fr in self.hist:
                near = [h for h in fr if h[0] == c[0] and self._near(c[1], h[1])]
                if near:
                    hits += 1
                    light += any(h[2] for h in near)
            ratio = hits / self.W
            f["hit_ratio"] = round(ratio, 2)
            f["on_vehicle"] = bool(c[0] == "fire" and light >= max(1, hits) / 2)
            if f["on_vehicle"]:
                f["status"] = "vehicle_light"
            elif self.t >= self.W and ratio >= self.min_ratio:
                f["status"] = "confirmed"
            else:
                f["status"] = "pending"
        return fires


# ───────────── 박스 계산 ─────────────
def iou(a, b) -> float:
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def inside_ratio(a, b) -> float:
    """겹친 넓이 / 작은 박스 넓이. 1이면 작은 박스가 큰 박스 안에 완전히 들어감."""
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    small = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return inter / small if small > 0 else 0.0


def train_imgsz(model, default=640) -> int:
    return int((getattr(model, "ckpt", None) or {}).get("train_args", {}).get("imgsz", default))


# ───────────── 차량 추적 (영상) ─────────────
class VehicleTracker:
    """1번이 내놓은 박스(VisDrone + COCO 보조를 합친 것)에 Ultralytics 내장 추적기를 건다.

    model.track()은 모델 하나에만 걸리므로 쓰지 않고, 추적기만 꺼내 합친 박스를 넣는다.
    추적기는 박스 위치(칼만 필터 예측 + IoU)로 이전 프레임의 차와 짝을 짓는다. 학습은 필요 없다.
      - BoT-SORT(botsort.yaml, 기본): 카메라 흔들림 보정(GMC) 포함 → 드론처럼 카메라가 움직일 때 유리
      - ByteTrack(bytetrack.yaml): 더 가볍다. 고정 카메라면 이쪽도 충분할 수 있음 (미검증)
    박스 좌표는 추적기가 다듬은 값이 아니라 탐지 박스 그대로 쓴다 (2번 자르기가 학습 때와 같아야 하므로).
    """

    def __init__(self, tracker: str = "botsort.yaml", fps: float = 30.0, base: Path = HERE):
        from ultralytics.trackers.track import TRACKER_MAP
        from ultralytics.utils import IterableSimpleNamespace
        from ultralytics.utils.checks import check_yaml
        local = (base / tracker)
        path = local if local.exists() else Path(check_yaml(tracker))  # 직접 만든 yaml 또는 내장 이름
        cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
        if cfg.get("tracker_type") not in TRACKER_MAP:
            raise SystemExit(f"이 Ultralytics에서 쓸 수 없는 추적기: {cfg.get('tracker_type')} (가능: {sorted(TRACKER_MAP)})")
        cfg["with_reid"] = False  # 외모(ReID) 비교는 끔: model.track() 밖에서는 'auto' 특징을 못 받음
        args = IterableSimpleNamespace(**cfg)
        cls = TRACKER_MAP[cfg["tracker_type"]]
        try:
            self.tracker = cls(args=args, frame_rate=max(1, int(round(fps))))  # 버전에 따라 frame_rate를 받음
        except TypeError:
            self.tracker = cls(args=args)
        self.name, self.fps = cfg["tracker_type"], fps

    def update(self, im, vehicles: list[dict]) -> list[dict]:
        """vehicles의 id를 추적 번호로 바꿔 돌려준다. 추적이 아직 확정되지 않은 박스는 빠진다
        (새로 나타난 차는 보통 다음 프레임부터 나옴. Ultralytics model.track()과 같은 동작)."""
        from ultralytics.engine.results import Boxes
        data = np.array([[*v["box"], v["det_conf"], 0.0] for v in vehicles], dtype=np.float32).reshape(-1, 6)
        out = self.tracker.update(Boxes(data, im.shape[:2]), im)
        tracked = []
        for row in np.asarray(out).reshape(-1, 8):  # [x1, y1, x2, y2, track_id, score, cls, idx]
            v = dict(vehicles[int(row[7])])
            v["id"] = int(row[4])
            tracked.append(v)
        return sorted(tracked, key=lambda v: v["id"])


# ───────────── 모델 묶음 ─────────────
class VisionModels:
    def __init__(self, config=HERE / "vision_config.yaml", device: str | None = None, verbose: bool = True):
        from ultralytics import YOLO
        config = Path(config)
        self.cfg = yaml.safe_load(config.read_text(encoding="utf-8"))
        m = {k: (str((config.parent / v).resolve()) if v and str(v).lower() != "none" else None)
             for k, v in self.cfg["models"].items()}
        self.device = device or pick_device()
        for k in ("vehicle", "state", "fire"):
            if not m[k] or not Path(m[k]).exists():
                raise SystemExit(f"모델 파일이 없음: {m[k]}  (vision_config.yaml의 models.{k} 확인)")
        self.vehicle = []
        for k in ("vehicle", "coco"):
            if not m.get(k):
                continue
            mdl = YOLO(m[k])
            ids = [i for i, n in mdl.names.items() if str(n).lower() in VEH_NAMES] or list(mdl.names)
            self.vehicle.append((mdl, ids, train_imgsz(mdl)))
        self.state = YOLO(m["state"])
        # (12-20) 두 번째 의견 모델(선택): 1번째 2번 모델이 '확실한 정상'이라 해도 이 모델이 강하게 위험이라 하면 관제자 확인으로 올림
        self.state2 = YOLO(m["state2"]) if m.get("state2") and Path(m["state2"]).exists() else None
        if m.get("state2") and self.state2 is None:
            raise SystemExit(f"모델 파일이 없음: {m['state2']}  (vision_config.yaml의 models.state2 확인)")
        self.fire = YOLO(m["fire"])
        self.fire_imgsz = train_imgsz(self.fire)
        self.tracker: VehicleTracker | None = None
        self.stop: StopJudge | None = None
        self.auto_roi: AutoROI | None = None
        self.fire_filter: FireFilter | None = None
        self.roi_cfg = self.cfg.get("roi") or {"mode": "off"}
        self.config_dir = config.parent
        if verbose:
            print(f"장치: {self.device}")
            for mdl, ids, sz in self.vehicle:
                print(f"  차량 탐지: {Path(mdl.ckpt_path).name if getattr(mdl, 'ckpt_path', None) else ''} "
                      f"클래스 {[mdl.names[i] for i in ids]} imgsz {sz}")
            if self.state2 is not None:
                print(f"  두 번째 의견: {m['state2']} (확실한 정상인데 위험 점수 ≥ {self.cfg['state'].get('second_min', self.cfg['state'].get('danger_min', 0.78))} → 관제자 확인)")
            print(f"  상태 분류: {m['state']} (판정 규칙: {self.cfg['state'].get('mode', 'classic')})"
                  f"\n  화재 탐지: {m['fire']} imgsz {self.fire_imgsz}\n  관심 구역: {self.roi_cfg}")

    def set_roi(self, roi: dict | None) -> None:
        """관심 구역 바꾸기. {"mode": "off"} / {"mode": "center", "radius_frac": 0.35}
        / {"mode": "fixed", "center": [x, y], "radius_px": r}. None이면 그대로."""
        if roi is not None:
            base = dict(self.cfg.get("roi") or {})
            base.update(roi)
            self.roi_cfg = base

    # 1번
    def detect_vehicles(self, im) -> list[dict]:
        d = self.cfg["detect"]
        found = []
        for mdl, ids, imgsz in self.vehicle:
            r = mdl.predict(im, imgsz=imgsz, conf=d["vehicle_conf"], classes=ids, device=self.device, verbose=False)[0]
            for b, c, k in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy()):
                found.append((tuple(float(t) for t in b), float(c), str(mdl.names[int(k)]).lower()))
        found.sort(key=lambda t: -t[1])
        keep = []
        for b, c, name in found:  # 두 모델이 같은 차를 잡으면 확신도 높은 것 하나만
            if all(iou(b, k["box"]) <= d["merge_iou"] and inside_ratio(b, k["box"]) < d["merge_inside"] for k in keep):
                keep.append(dict(id=len(keep), box=[round(t, 1) for t in b], det_conf=round(c, 3), vtype=name))
        return keep

    # 2번
    def classify(self, im, vehicles: list[dict]) -> list[dict]:
        s = self.cfg["state"]
        crops, idx = [], []
        for v in vehicles:
            x1, y1, x2, y2 = v["box"]
            if not v.get("in_roi", True):  # ROI 밖: 판정하지 않음 (12-01)
                v["probs"], v["state"], v["rule"] = None, UNCHECKED, "out_of_roi"
            elif max(x2 - x1, y2 - y1) < self.cfg["detect"]["min_size"]:
                v["probs"], (v["state"], v["rule"]) = None, decide_state(None, s)
            else:
                crops.append(crop_square(im, v["box"], s["pad"]))
                idx.append(v)
        if crops:
            res = self.state.predict(crops, imgsz=s["imgsz"], device=self.device, verbose=False)
            for v, rr in zip(idx, res):
                p = rr.probs.data.cpu().numpy()
                v["probs"] = {rr.names[i]: round(float(p[i]), 3) for i in range(len(p))}
                v["state"], v["rule"] = decide_state(v["probs"], s)
            if self.state2 is not None:  # (12-20) 두 번째 의견: 위험으로는 못 바꾸고 관제자 확인으로만 올림
                thr = float(s.get("second_min", s.get("danger_min", 0.78)))
                res2 = self.state2.predict(crops, imgsz=s["imgsz"], device=self.device, verbose=False)
                for v, rr in zip(idx, res2):
                    p = rr.probs.data.cpu().numpy()
                    v["probs2"] = {rr.names[i]: round(float(p[i]), 3) for i in range(len(p))}
                    if v["rule"] == "auto_normal" and 1.0 - v["probs2"].get("normal", 1.0) >= thr:
                        v["state"], v["rule"] = UNCERTAIN, "review_2nd"
        return vehicles

    # 3번
    def detect_fire(self, im) -> list[dict]:
        r = self.fire.predict(im, imgsz=self.fire_imgsz, conf=self.cfg["detect"]["fire_conf"],
                              device=self.device, verbose=False)[0]
        return [dict(id=i, cls=str(r.names[int(k)]), conf=round(float(c), 3), box=[round(float(t), 1) for t in b])
                for i, (b, c, k) in enumerate(zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(),
                                                  r.boxes.cls.cpu().numpy()))]

    # 추적
    def reset_track(self, fps: float | None = None) -> None:
        """추적을 처음부터 다시 (다른 영상으로 넘어갈 때). 다음 run(track=True)에서 새 추적기를 만든다."""
        self.tracker = None
        self.stop = None
        self.auto_roi = None
        self.fire_filter = None
        self._fps = fps

    def run(self, im, track: bool = False) -> dict:
        """사진 한 장 → {"image_size", "vehicles", "fires", "tracked"} (픽셀 좌표).

        결과에 (12-01) "roi": [cx, cy, r] 또는 None, vehicles[].in_roi, vehicles[].stopped 추가.
        (12-06b) vehicles[].move, risk_avg, root_id, 결과에 camera_jump 추가 (영상·추적일 때).
        track=False: 사진 한 장씩 따로. vehicles[].id = 그 사진 안 순번.
        track=True : 영상 프레임을 순서대로 넣을 때. vehicles[].id = 프레임 사이 추적 번호 (같은 차 = 같은 번호).
                     프레임을 건너뛰지 말 것 (건너뛰면 차가 많이 움직여 번호가 바뀔 수 있음).
        """
        h, w = im.shape[:2]
        vehicles = self.detect_vehicles(im)
        if track:
            if self.tracker is None:
                t = self.cfg.get("track") or {}
                fps = getattr(self, "_fps", None) or t.get("fps", 30)
                self.tracker = VehicleTracker(t.get("tracker", "botsort.yaml"), fps, self.config_dir)
            vehicles = self.tracker.update(im, vehicles)
        auto = (self.roi_cfg or {}).get("mode") == "auto"
        roi = None if auto else resolve_roi(self.roi_cfg, w, h)
        for v in vehicles:
            v["in_roi"] = box_in_roi(v["box"], roi)
        vehicles = self.classify(im, vehicles)
        res = {"image_size": [w, h], "vehicles": vehicles, "fires": self.detect_fire(im), "tracked": bool(track),
               "roi": [round(t, 1) for t in roi] if roi else None, "roi_source": "manual" if roi else None,
               "roi_candidates": [], "camera_jump": False}
        return self.post(im, res) if track else self._no_track(res)

    @staticmethod
    def _no_track(res: dict) -> dict:
        for v in res["vehicles"]:
            v["stopped"], v["move"], v["risk_avg"], v["root_id"] = None, None, None, v["id"]
        return res

    def post(self, im, res: dict) -> dict:
        """(12-06b) 추적 결과에 멈춘 차·카메라 보정·자동 ROI를 붙인다 (run(track=True) 안에서 부름).
        2번 판정 뒤에 하므로 위험 점수 평균(risk_avg)을 쓸 수 있다."""
        vehicles = res["vehicles"]
        if self.stop is None:
            st = self.cfg.get("stop") or {}
            self.stop = StopJudge(st.get("frames", 30), st.get("move_frac", 0.1), st.get("relink_frames", 60),
                                  st.get("relink_iou", 0.3), st.get("camera_motion", True))
        self.stop.update(im, vehicles)
        res["camera_jump"] = bool(self.stop.jump)
        fc = self.cfg.get("fire_filter") or {}
        if fc.get("enabled", True):  # (12-06c) 불·연기: 확정된 것만 fires, 차 불빛 의심은 fires_review, 나머지는 fires_dropped
            if self.fire_filter is None:
                fps = getattr(self, "_fps", None) or (self.cfg.get("track") or {}).get("fps", 30)
                self.fire_filter = FireFilter(fps, fc.get("window_s", 1.0), fc.get("min_ratio", 0.6), fc.get("pad", 0.5),
                                              fc.get("light_inside", 0.8), fc.get("light_rel", 0.15))
            allf = self.fire_filter.update(res["fires"], vehicles, self.stop.A, self.stop.jump)
            res["fires"] = [f for f in allf if f["status"] == "confirmed"]
            res["fires_review"] = [f for f in allf if f["status"] == "vehicle_light"]
            res["fires_dropped"] = [f for f in allf if f["status"] == "pending"]
        if (self.roi_cfg or {}).get("mode") == "auto":  # 전부 판정한 뒤 멈춘 사고 후보로 ROI, 밖은 unchecked (확률은 남김)
            if self.auto_roi is None:
                a = (self.roi_cfg or {}).get("auto") or {}
                self.auto_roi = AutoROI(a.get("gap", 1.0), a.get("margin", 0.5), a.get("min_radius", 1.5),
                                        a.get("hold_frames", 60), a.get("switch", 0.15), a.get("seed_move", 0.25),
                                        a.get("keep_move", 0.5))
                self.auto_roi.seed_min = float(self.cfg["state"].get("normal_max", 0.06))
            roi, cands = self.auto_roi.update(vehicles, self.stop.A, self.stop.jump)
            for v in vehicles:
                v["in_roi"] = box_in_roi(v["box"], roi)
                if not v["in_roi"]:
                    v["state"], v["rule"] = UNCHECKED, "out_of_roi"
            res.update(roi=[round(t, 1) for t in roi] if roi else None, roi_source="auto" if roi else None,
                       roi_candidates=cands)
        return res


# ───────────── 확인용 그림 ─────────────
COL = {NORMAL: (80, 200, 80), DAMAGED: (0, 160, 255), OVERTURNED: (60, 60, 255), UNCERTAIN: (255, 255, 255),
       UNCHECKED: (130, 130, 130)}


def draw(im, result: dict):
    out = im.copy()
    t = max(1, int(max(im.shape[:2]) / 1000))
    for f in result["fires"]:
        x1, y1, x2, y2 = map(int, f["box"])
        col = (0, 80, 255) if f["cls"] == "fire" else (160, 160, 160)
        cv2.rectangle(out, (x1, y1), (x2, y2), col, 2 * t)
        cv2.putText(out, f"{f['cls']} {f['conf']:.2f}", (x1, y2 + 14 * t), cv2.FONT_HERSHEY_SIMPLEX, 0.45 * t, col, t)
    for key, tag, col in (("fires_review", "light?", (255, 0, 255)), ("fires_dropped", "", (90, 90, 90))):
        for f in result.get(key) or []:  # (12-06c) 차 불빛 의심(분홍) / 버린 것(어두운 회색, 점선 대신 얇게)
            x1, y1, x2, y2 = map(int, f["box"])
            cv2.rectangle(out, (x1, y1), (x2, y2), col, 1)
            label = tag or f.get("status", "")
            cv2.putText(out, f"{f['cls']} {label}", (x1, y2 + 12 * t), cv2.FONT_HERSHEY_SIMPLEX, 0.4 * t, col, 1)
    for c in result.get("roi_candidates") or []:  # 자동 ROI의 다른 후보: 얇은 주황 원
        cv2.circle(out, (int(c[0]), int(c[1])), int(c[2]), (0, 140, 255), max(1, t // 2), cv2.LINE_AA)
    if result.get("roi"):
        cx, cy, r = result["roi"]
        cv2.circle(out, (int(cx), int(cy)), int(r), (0, 255, 255), t, cv2.LINE_AA)
        if result.get("roi_source") == "auto":
            cv2.putText(out, "AUTO ROI", (int(cx - r * 0.7), int(cy - r) - 6), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5 * t, (0, 255, 255), t, cv2.LINE_AA)
    for v in result["vehicles"]:
        x1, y1, x2, y2 = map(int, v["box"])
        col = COL.get(v["state"], COL[UNCERTAIN])
        cv2.rectangle(out, (x1, y1), (x2, y2), col, (2 if v["state"] not in (NORMAL, UNCHECKED) else 1) * t)
        if v["state"] == UNCHECKED:
            continue  # ROI 밖은 글자 없이 회색 박스만
        p = sum(v["probs"].get(c, 0.0) for c in DANGER) if v["probs"] else 0
        stop = " S" if v.get("stopped") else ""
        txt = (f"{v['id']} ?{v['rule']} r{p:.2f}{stop}" if v["state"] == UNCERTAIN
               else f"{v['id']} {v['state']} r{p:.2f}{stop}")
        cv2.putText(out, txt, (x1, max(y1 - 3, 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.42 * t, col, t, cv2.LINE_AA)
    return out


def draw_panel(im, result: dict, t: float | None = None) -> np.ndarray:
    """왼쪽 위 상태 표시 (영상 결과용). OpenCV 글꼴이 한글을 못 써서 영어로 적는다."""
    vs, fs = result["vehicles"], result["fires"]
    n = {k: sum(v["state"] == k for v in vs) for k in (NORMAL, DAMAGED, OVERTURNED, UNCERTAIN, UNCHECKED)}
    n_fire, n_smoke = sum(f["cls"] == "fire" for f in fs), sum(f["cls"] != "fire" for f in fs)
    danger = n[DAMAGED] + n[OVERTURNED]
    head = f"Frame {result.get('frame', 0)}" + (f"  ({t:.2f} s)" if t is not None else "")
    lines = [
        (head, (255, 255, 255)),
        (f"Vehicles : {len(vs)}" + ("  [tracking]" if result.get("tracked") else "")
         + (f"  (in ROI {len(vs) - n[UNCHECKED]})" if result.get("roi") else ""), (255, 255, 255)),
        (f"Danger   : {danger}  (damaged {n[DAMAGED]}, overturned {n[OVERTURNED]})",
         (60, 60, 255) if danger else (255, 255, 255)),
        (f"Review   : {n[UNCERTAIN]}", (0, 220, 255) if n[UNCERTAIN] else (255, 255, 255)),
        (f"Stopped  : {sum(bool(v.get('stopped')) for v in vs if v['state'] != UNCHECKED)} (in ROI)",
         (255, 255, 255)),
        (f"Fire / Smoke : {n_fire} / {n_smoke}" + (f"  (light? {len(result['fires_review'])}, dropped {len(result['fires_dropped'])})"
                                                      if "fires_review" in result else ""),
         (0, 80, 255) if n_fire else (255, 255, 255)),
    ]
    sc = max(im.shape[1] / 1280, 0.5)
    fh, th = int(30 * sc), max(1, int(round(2 * sc)))
    w = int(max(cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.7 * sc, th)[0][0] for txt, _ in lines) + 20 * sc)
    out = im.copy()
    cv2.rectangle(out, (0, 0), (w, fh * len(lines) + int(12 * sc)), (0, 0, 0), -1)
    out = cv2.addWeighted(out, 0.55, im, 0.45, 0)
    for k, (txt, col) in enumerate(lines):
        cv2.putText(out, txt, (int(10 * sc), fh * (k + 1)), cv2.FONT_HERSHEY_SIMPLEX, 0.7 * sc, col, th, cv2.LINE_AA)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True, help="사진, 사진 폴더, 또는 영상")
    ap.add_argument("--config", default=str(HERE / "vision_config.yaml"))
    ap.add_argument("--name", default="run")
    ap.add_argument("--every", type=int, default=1, help="영상: N프레임마다 한 번 (추적과 함께 쓰면 번호가 끊기기 쉬움)")
    ap.add_argument("--track", choices=("auto", "on", "off"), default="auto",
                    help="차량 추적. auto: 영상만 켬 / on: 사진 폴더도 연속 프레임으로 보고 추적 / off: 끔")
    ap.add_argument("--device", default=None)
    ap.add_argument("--roi", default=None,
                    help="관심 구역. off / center(화면 중앙, 반경은 설정) / pick(첫 장면에서 클릭) / auto(멈춘 사고 후보 차 주변, 영상) / x,y,반경px. "
                         "안 주면 vision_config.yaml의 roi")
    ap.add_argument("--show", action="store_true", help="영상·카메라: 처리하면서 창으로 보기 (q/Esc로 멈춤)")
    ap.add_argument("--save-frames", action="store_true", help="영상: 결과 그림을 프레임마다 jpg로도 저장 (예전 방식)")
    a = ap.parse_args()

    vm = VisionModels(a.config, a.device)
    roi_arg = parse_roi(a.roi)
    if roi_arg and roi_arg["mode"] == "pick":
        src0 = Path(a.source)
        if a.source.isdigit() or src0.suffix.lower() in VID_EXT:
            cap0 = cv2.VideoCapture(int(a.source)) if a.source.isdigit() else cv2.VideoCapture(str(src0))
            ok, im0 = cap0.read()
            cap0.release()
        else:
            files0 = sorted(p for p in src0.glob("*") if p.suffix.lower() in IMG_EXT) if src0.is_dir() else [src0]
            im0 = imread(files0[0]) if files0 else None
            ok = im0 is not None
        if not ok:
            raise SystemExit("ROI를 찍을 첫 장면을 읽지 못함")
        roi_arg = pick_roi(im0)
    vm.set_roi(roi_arg)
    out = HERE / "runs" / a.name
    out.mkdir(parents=True, exist_ok=True)
    log = open(out / "results.jsonl", "w", encoding="utf-8")
    src = Path(a.source)

    def one(name, i, im, track=False):
        r = vm.run(im, track=track)
        r.update(file=name, frame=i)
        log.write(json.dumps(r, ensure_ascii=False) + "\n")
        n_d = sum(v["state"] in DANGER for v in r["vehicles"])
        n_u = sum(v["state"] == UNCERTAIN for v in r["vehicles"])
        n_in = sum(v["state"] != UNCHECKED for v in r["vehicles"])
        roi_txt = f", ROI 안 {n_in}" if r.get("roi") else ""
        print(f"  {name} #{i}: 차량 {len(r['vehicles'])}{roi_txt} (위험 {n_d}, 관제자 확인 {n_u}), 불·연기 {len(r['fires'])}")
        return r

    if src.is_dir() or src.suffix.lower() in IMG_EXT:
        files = sorted(p for p in src.glob("*") if p.suffix.lower() in IMG_EXT) if src.is_dir() else [src]
        track = a.track == "on" and len(files) > 1
        if track:
            print(f"추적 켬: 사진 {len(files)}장을 이름 순서대로 연속 프레임으로 봄 ({vm.cfg.get('track', {}).get('fps', 30)}fps 가정)")
        for i, p in enumerate(files):
            im = imread(p)
            if im is None:
                print(f"  읽기 실패: {p}")
                continue
            imwrite(out / p.name, draw(im, one(p.name, i if track else 0, im, track)))
    elif src.suffix.lower() in VID_EXT or a.source.isdigit():
        live = a.source.isdigit()
        cap = cv2.VideoCapture(int(a.source)) if live else cv2.VideoCapture(str(src))
        if not cap.isOpened():
            raise SystemExit(f"영상·카메라를 열 수 없음: {a.source}")
        stem = f"camera{a.source}" if live else src.stem
        fps = cap.get(cv2.CAP_PROP_FPS) or vm.cfg.get("track", {}).get("fps", 30)
        if fps <= 1 or fps > 240:  # 카메라는 0이나 이상한 값을 주기도 함
            fps = vm.cfg.get("track", {}).get("fps", 30)
        writer = None
        video_path = out / f"{stem}_result.mp4"
        track = a.track != "off"
        if track:
            vm.reset_track(fps / a.every)
            print(f"추적 켬: {vm.cfg.get('track', {}).get('tracker', 'botsort.yaml')}, 영상 {fps:.1f}fps"
                  + (f" → {a.every}프레임마다라 {fps / a.every:.1f}fps로 추적 (번호가 끊기기 쉬움)" if a.every > 1 else ""))
        i = 0
        while True:
            ok, im = cap.read()
            if not ok:
                break
            if i % a.every == 0:
                r = one(stem if live else src.name, i, im, track)
                vis = draw_panel(draw(im, r), r, None if live else i / fps)
                if writer is None:  # 결과 영상: 처리한 프레임만, 원래 속도로
                    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"),
                                             fps / a.every, (vis.shape[1], vis.shape[0]))
                writer.write(vis)
                if a.save_frames:
                    imwrite(out / f"{stem}_{i:06d}.jpg", vis)
                if a.show:
                    cv2.imshow("vision (q/Esc: stop)", vis)
                    if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                        print("  멈춤 (q/Esc)")
                        break
            i += 1
        cap.release()
        if writer is not None:
            writer.release()
            print(f"결과 영상: {video_path}")
        if a.show:
            cv2.destroyAllWindows()
    else:
        raise SystemExit(f"지원하지 않는 입력: {src}")
    log.close()
    print(f"저장: {out}")


if __name__ == "__main__":
    main()
