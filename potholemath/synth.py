"""연습용 합성 영상과 학습 조각을 만든다.

촬영을 나가기 전에 프로그램이 제대로 도는지 확인하려면 "정답을 아는 영상"이
필요하다. 여기서는 노면을 수식으로 그려 영상을 만든다.

    ground_brightness()   세상 좌표 (s, x) -> 그 자리의 밝기
    make_demo_video()     카메라를 앞으로 옮기며 그 함수를 사진으로 찍는다
    make_training_patches()  같은 함수로 24x24 학습 조각을 만든다

영상과 학습 조각이 같은 함수에서 나오므로 학습한 판정기를 바로 써 볼 수 있다.

주의: 이것은 어디까지나 연습용이다. 계획서 8장에 적은 대로 실제 촬영 데이터에서는
정확도와 넓이가 달라진다. 실제 영상에서는 run.py label 로 후보 조각을 꺼내
손으로 분류한 뒤 학습해야 한다.
"""

from __future__ import annotations

import datetime as dt
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import physics

# 손상으로 보는 것과 착각으로 보는 것 (계획서 그림 7)
DAMAGE_KINDS = ("pothole", "crack")
DECOY_KINDS = ("manhole", "leaves", "oil", "shadow", "paint", "border", "plain")

KIND_LABEL_KO = {
    "pothole": "포트홀", "crack": "균열",
    "manhole": "맨홀 뚜껑", "leaves": "낙엽", "oil": "기름 얼룩",
    "shadow": "그림자", "paint": "페인트 선", "border": "보행로 경계선",
    "plain": "성한 노면",
}

# 카메라 설정 (make_demo_video 와 아래 ROI 기본값이 맞물려 있다)
VIDEO_WIDTH = 480
VIDEO_HEIGHT = 360
FOCAL = 375.0            # 초점 거리 (픽셀)
CAM_HEIGHT = 1.4         # 카메라 높이 (m) - 손에 들고 걸을 때
HORIZON_ROW = 90.0       # 지평선이 오는 행
WALK_HALF_WIDTH = 1.0    # 보행 구간 반폭 (m) -> 전체 폭 2 m

# 위 설정으로 d = 2 m ~ 4.5 m 구간이 영상에서 차지하는 사다리꼴 (0~1 좌표).
#
# 두 가지를 생각해 정했다.
#  - 흰 경계선에서 넉넉히 떨어뜨려 좌우 0.65 m까지만 잡는다(선까지 0.30 m).
#    주변 평균 B는 k x k칸을 평균한 값이므로, 밝은 페인트 선의 밝기가 옆으로
#    k/2칸까지 번져 들어온다. 그 자리는 B가 커져 D = B - C 가 커지므로 길 양옆을
#    따라 긴 띠가 통째로 손상으로 세어진다(계획서 실험 1이 말하는 "페인트 선이
#    잘못 잡히는" 경우다). 그래서 선에서 k/2칸보다 멀리 떨어뜨려 잡아야 한다.
#    run.py roi 가 그 거리를 몇 m로 잡아야 하는지 알려 준다.
#  - 멀리까지 넣지 않는다. 8 m 앞은 칸 하나가 12 cm x 12 cm나 되어 넓이를 재기에
#    너무 거칠다. 어차피 걸어가면 같은 포트홀이 가까이에서 다시 찍히므로,
#    가까운 쪽만 보는 편이 넓이가 훨씬 정확하다.
DEMO_ROI = [
    [0.2472, 0.9805],
    [0.7549, 0.9805],
    [0.6142, 0.5758],
    [0.3879, 0.5758],
]
DEMO_REAL_WIDTH_M = 1.30
DEMO_REAL_LENGTH_M = 2.50


@dataclass
class Feature:
    """노면에 놓인 것 하나. s는 길 방향 거리(m), x는 좌우 위치(m)."""

    kind: str
    s: float
    x: float = 0.0
    size: float = 0.10          # 반지름 또는 폭 (m)
    depth: float = 0.30         # 얼마나 어두워지는가 (0~1)
    phase: float = 0.0          # 테두리가 울퉁불퉁한 모양을 바꾸는 값
    length: float = 0.0         # 균열 길이 (m)
    angle: float = 0.0          # 균열 방향 (라디안)
    water_cm: float = 0.0       # 고인 물의 깊이 (cm). 0보다 크면 수면이 생긴다

    @property
    def is_damage(self) -> bool:
        return self.kind in DAMAGE_KINDS

    @property
    def label(self) -> int:
        """학습에 쓰는 정답. 손상 +1, 착각 -1."""
        return 1 if self.is_damage else -1

    @property
    def reach(self) -> float:
        """이 특징이 영향을 주는 범위(m). 계산을 줄이는 데 쓴다."""
        if self.kind == "shadow":
            return self.size + 0.4
        if self.kind == "crack":
            return self.length + self.size + 0.1
        return self.size * 2.2 + 0.1


# ---------------------------------------------------------------------------
# 노면 밝기 함수
# ---------------------------------------------------------------------------

def _texture_noise(S: np.ndarray, X: np.ndarray) -> np.ndarray:
    """아스팔트 자갈결. 세상 좌표만으로 정해지므로 카메라가 움직여도 흐르지 않는다."""
    return (0.035 * np.sin(37.0 * S) * np.sin(41.0 * X)
            + 0.025 * np.sin(97.0 * S + 13.0 * X)
            + 0.018 * np.sin(211.0 * X - 59.0 * S)
            + 0.012 * np.sin(613.0 * S) * np.sin(601.0 * X))


def ground_brightness(S: np.ndarray, X: np.ndarray, features: list[Feature],
                      lighting: float = 1.0, incidence_deg: np.ndarray | None = None,
                      filter_deg: float | None = None,
                      wet_road: bool = False) -> np.ndarray:
    """세상 좌표 (s, x) 자리의 노면 밝기(0~1).

    보행 구간(|x| <= 1 m)은 녹색으로 칠해져 흑백 사진에서 조금 어둡고,
    그 바깥 아스팔트는 조금 밝다. 경계에는 흰 페인트 선이 있다.

    incidence_deg
        각 칸을 바라보는 입사각(수면의 법선 기준, 도). 이것을 주면 물이 고인
        포트홀(water_cm > 0)에 6장의 광학 계산을 적용한다. 주지 않으면 물이
        고였어도 그냥 마른 포트홀처럼 그린다.
    filter_deg
        편광 필터 투과축 각도. 90°면 수면 반사의 수평 진동 성분이 막힌다.
    wet_road
        비 온 뒤라 길 전체가 젖어 조금 어두워진 상태.
    """
    walkway = np.abs(X) <= WALK_HALF_WIDTH
    bright = np.where(walkway, 0.42, 0.56)

    edge = np.abs(np.abs(X) - WALK_HALF_WIDTH)
    bright = np.where(edge < 0.05, 0.93, bright)           # 흰 경계선

    bright = bright + _texture_noise(S, X)
    bright = bright * (0.92 + 0.08 * np.sin(0.35 * S))     # 완만한 조명 변화
    if wet_road:
        bright = bright * 0.88                             # 젖은 노면은 조금 어둡다

    for f in features:
        near = (np.abs(S - f.s) < f.reach)
        if f.kind != "shadow":
            near &= (np.abs(X - f.x) < f.reach)
        if not near.any():
            continue
        bright = _apply_feature(bright, S, X, f, near, incidence_deg, filter_deg)

    return np.clip(bright * lighting, 0.0, 1.0)


def _apply_feature(bright: np.ndarray, S: np.ndarray, X: np.ndarray,
                   f: Feature, near: np.ndarray,
                   incidence_deg: np.ndarray | None = None,
                   filter_deg: float | None = None) -> np.ndarray:
    ds = S[near] - f.s
    dx = X[near] - f.x
    out = bright[near]

    if f.kind == "pothole":
        # 테두리가 울퉁불퉁한 타원. 가운데가 가장 어둡다(그늘이 진다).
        theta = np.arctan2(ds, dx)
        wobble = 1.0 + 0.26 * np.sin(3 * theta + f.phase) + 0.14 * np.sin(5 * theta - f.phase)
        r = np.sqrt(ds ** 2 + dx ** 2) / np.maximum(f.size * wobble, 1e-6)
        inside = r < 1.0
        drop = f.depth * (1.0 - 0.55 * r[inside] ** 2)
        rough = 0.05 * np.sin(90 * ds[inside]) * np.sin(85 * dx[inside])
        out[inside] = out[inside] - drop + rough
        rim = (r >= 1.0) & (r < 1.18)                       # 둘레의 깨진 아스팔트
        out[rim] = out[rim] - f.depth * 0.22

        # 6-1. 물이 고이면 수면이 하늘을 정반사해 오히려 밝아진다.
        # 구멍 안쪽(r < 1)에만 수면이 생기고, 바닥 밝기는 위에서 그린 값을 쓴다.
        if f.water_cm > 0 and incidence_deg is not None:
            theta_in = np.asarray(incidence_deg)[near][inside]
            out[inside] = physics.puddle_brightness_many(
                out[inside], theta_in, filter_deg)

    elif f.kind == "crack":
        # 길쭉한 선. 점과 선분 사이 거리로 판정한다.
        ux, uy = math.cos(f.angle), math.sin(f.angle)
        along = np.clip(dx * ux + ds * uy, -f.length / 2, f.length / 2)
        dist = np.sqrt((dx - along * ux) ** 2 + (ds - along * uy) ** 2)
        wiggle = f.size * (1.0 + 0.5 * np.sin(14 * along + f.phase))
        on = dist < wiggle
        out[on] = out[on] - f.depth * (1.0 - dist[on] / np.maximum(wiggle[on], 1e-6))

    elif f.kind == "manhole":
        # 완전한 원이고 안쪽이 고르게 어둡다. 포트홀과 가장 헷갈린다.
        r = np.sqrt(ds ** 2 + dx ** 2) / f.size
        inside = r < 1.0
        out[inside] = out[inside] - f.depth
        rim = (r >= 0.9) & (r < 1.05)
        out[rim] = out[rim] + f.depth * 0.45                # 금속 테두리가 번쩍인다

    elif f.kind == "leaves":
        # 작은 조각 여러 개가 흩어져 있다.
        for i in range(9):
            a = f.phase + i * 2.2
            spread = 0.45 + 0.12 * (i % 3)
            cs = f.s + spread * f.size * math.cos(a)
            cx = f.x + spread * f.size * math.sin(a * 1.7)
            rr = np.sqrt((S[near] - cs) ** 2 + (X[near] - cx) ** 2)
            blob = rr < f.size * 0.3
            out[blob] = out[blob] - f.depth * 0.8

    elif f.kind == "oil":
        # 테두리가 뭉개진 얼룩. 어둡지만 깊이가 없고 경계가 흐리다.
        r2 = (ds ** 2 + dx ** 2) / (f.size ** 2)
        out = out - f.depth * np.exp(-1.6 * r2)

    elif f.kind == "shadow":
        # 길을 가로지르는 넓은 그림자 띠. 구간 안에서도 어둡게 잡힌다.
        t = np.abs(ds) / f.size
        out = out - f.depth * np.clip(1.0 - t ** 3, 0.0, 1.0)

    elif f.kind == "paint":
        # 흰 페인트. 주변보다 밝아지므로 D = B - C 가 음수가 되어 걸러진다.
        t = np.abs(ds) / f.size
        band = t < 1.0
        out[band] = out[band] + 0.38 * (1.0 - t[band] ** 2)

    bright = bright.copy()
    bright[near] = out
    return bright


def default_features(seed: int = 7, growth: float = 1.0,
                     wet: bool = False) -> list[Feature]:
    """연습용 영상에 놓을 것들. 손상 5개와 착각 7개를 섞는다.

    growth 는 손상만 커지게 하는 값이다. 1.0이 1주차이고, 주차마다 조금씩
    키워서 영상을 여러 개 만들면 11장 확장 방향 ④의 진행 추적을 연습해 볼 수 있다.
    착각(맨홀 뚜껑 · 그림자 등)은 커지지 않는다. 실제로 자라는 것은 손상뿐이다.

    wet 이 True면 포트홀에 물이 고인다(비 온 다음 날). 균열은 얕아서 물이
    고이지 않고, 맨홀 뚜껑처럼 솟은 것에도 고이지 않는다.
    """
    rng = np.random.default_rng(seed)
    feats = [
        Feature("pothole", s=3.2, x=-0.42, size=0.115, depth=0.33, phase=0.4),
        Feature("pothole", s=6.1, x=0.31, size=0.085, depth=0.30, phase=1.9),
        Feature("pothole", s=9.6, x=-0.12, size=0.150, depth=0.36, phase=2.7),
        Feature("pothole", s=15.4, x=0.52, size=0.100, depth=0.31, phase=0.9),
        Feature("crack", s=12.3, x=-0.30, size=0.028, depth=0.30,
                length=0.75, angle=0.42, phase=1.1),

        Feature("manhole", s=4.8, x=0.60, size=0.165, depth=0.26),
        Feature("shadow", s=7.6, x=0.0, size=0.40, depth=0.13),
        Feature("leaves", s=11.0, x=0.46, size=0.22, depth=0.24, phase=0.3),
        Feature("oil", s=13.6, x=-0.55, size=0.20, depth=0.17),
        Feature("paint", s=17.2, x=0.0, size=0.09),
        Feature("manhole", s=18.4, x=-0.50, size=0.120, depth=0.24),
        Feature("shadow", s=20.0, x=0.0, size=0.55, depth=0.11),
    ]
    for f in feats:                       # 자리를 조금씩 흔들어 둔다
        f.s += float(rng.normal(0, 0.08))
        if f.is_damage and growth != 1.0:
            f.size *= growth
            f.length *= growth
            f.depth = min(0.45, f.depth * (1.0 + 0.25 * (growth - 1.0)))
        if wet and f.kind == "pothole":
            # 넓은 구멍일수록 깊어 물도 깊게 고인다고 본다
            f.water_cm = float(round(20.0 * f.size + rng.uniform(1.0, 2.0), 1))
    return feats


# ---------------------------------------------------------------------------
# 연습용 영상
# ---------------------------------------------------------------------------

def _inverse_projection(width: int, height: int):
    """사진의 각 픽셀이 땅의 어느 자리를 보고 있는지 미리 구해 둔다.

    카메라 높이 h, 초점 거리 f, 지평선 행 r0 일 때

        앞으로의 거리  d = f h / (행 - r0)
        좌우 위치      x = (열 - 가운데) d / f

    (5-5의 원근 보정과 같은 생각을 반대 방향으로 쓴 것이다.)
    """
    rows = np.arange(height, dtype=np.float64)[:, None]
    cols = np.arange(width, dtype=np.float64)[None, :]
    below = rows - HORIZON_ROW
    with np.errstate(divide="ignore", invalid="ignore"):
        d = np.where(below > 4.0, FOCAL * CAM_HEIGHT / np.maximum(below, 1e-6), np.nan)
    x = (cols - width / 2.0) * d / FOCAL
    return (np.broadcast_to(d, (height, width)).copy(),
            np.broadcast_to(x, (height, width)).copy())


def incidence_map(d: np.ndarray, camera_height: float = CAM_HEIGHT) -> np.ndarray:
    """사진의 각 칸을 바라보는 입사각(수면의 법선 기준, 도).

    수면의 법선은 위를 향하므로, 앞으로 d만큼 떨어진 지점을 높이 h에서 볼 때
    입사각은 arctan(d / h) 다. 사진 아래쪽(가까운 쪽)은 작고 위쪽은 크다.

    카메라 높이 1.4 m 기준으로 브루스터 각 53°가 되는 지점은 약 1.9 m 앞이다.
    즉 분석 구간(2 ~ 4.5 m)의 가장 가까운 쪽이 거의 브루스터 각이다.
    """
    return np.degrees(np.arctan2(np.asarray(d, dtype=np.float64), camera_height))


def make_demo_video(path: str | Path, seconds: float = 16.0, fps: int = 15,
                    speed_mps: float = 1.2, features: list[Feature] | None = None,
                    seed: int = 7, growth: float = 1.0, wet: bool = False,
                    filter_deg: float | None = None, progress=print) -> Path:
    """노면을 걸어가며 찍은 것 같은 연습용 mp4를 만든다.

    wet=True 면 포트홀에 물이 고인다(6-1). filter_deg 를 주면 그 각도로 돌린
    편광 필터를 끼우고 찍은 것처럼 만든다(6-3). 90°면 수면 반사가 가장 많이 지워진다.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    feats = (features if features is not None
             else default_features(seed, growth, wet=wet))
    rng = np.random.default_rng(seed + 1)

    d, x0 = _inverse_projection(VIDEO_WIDTH, VIDEO_HEIGHT)
    sky_mask = ~np.isfinite(d)
    d_filled = np.where(sky_mask, 1e6, d)
    x0 = np.nan_to_num(x0, nan=0.0)
    theta_in = incidence_map(np.where(sky_mask, 1e3, d))

    n_frames = int(round(seconds * fps))
    writer = _open_writer(path, fps, VIDEO_WIDTH, VIDEO_HEIGHT)

    try:
        for n in range(n_frames):
            t = n / fps
            s0 = speed_mps * t
            sway = 0.05 * math.sin(2.1 * t)            # 걸을 때 좌우로 흔들림
            bob = 1.0 + 0.012 * math.sin(4.3 * t)      # 위아래 흔들림

            S = s0 + d_filled * bob
            X = x0 + sway

            visible = [f for f in feats if -1.0 <= f.s - s0 <= 11.0]
            gray = ground_brightness(S, X, visible,
                                     lighting=1.0 + 0.02 * math.sin(0.9 * t),
                                     incidence_deg=theta_in, filter_deg=filter_deg,
                                     wet_road=wet)
            gray[sky_mask] = 0.72                      # 지평선 위는 흐릿한 배경

            frame = _colorize(gray, X, sky_mask)
            frame = frame + rng.normal(0, 2.0, frame.shape)   # 카메라 잡음
            writer.write(np.clip(frame, 0, 255).astype(np.uint8))

            if progress and n % max(1, n_frames // 5) == 0:
                progress(f"    {n}/{n_frames} 프레임")
    finally:
        writer.release()

    progress(f"  연습용 영상: {path}  ({n_frames}프레임, {seconds:.0f}초, "
             f"{VIDEO_WIDTH}x{VIDEO_HEIGHT})")
    return path


def _colorize(gray: np.ndarray, X: np.ndarray, sky_mask: np.ndarray) -> np.ndarray:
    """흑백 밝기에 색을 입혀 BGR로. (보행로는 녹색, 바깥은 회색)"""
    walk = (np.abs(X) <= WALK_HALF_WIDTH) & ~sky_mask
    v = gray * 255.0
    b = v * np.where(walk, 0.82, 1.0)
    g = v * np.where(walk, 1.06, 1.0)
    r = v * np.where(walk, 0.80, 0.99)
    return np.dstack([b, g, r])          # OpenCV는 BGR 순서로 저장한다


class _FfmpegWriter:
    """OpenCV의 VideoWriter를 못 쓸 때 ffmpeg로 직접 저장한다."""

    def __init__(self, path: Path, fps: int, width: int, height: int):
        import subprocess
        from .video import _ffmpeg_exe
        exe = _ffmpeg_exe()
        if exe is None:
            raise RuntimeError("영상을 저장할 수 없다. pip install imageio-ffmpeg 가 필요하다.")
        self.proc = subprocess.Popen(
            [exe, "-y", "-hide_banner", "-loglevel", "error",
             "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}",
             "-r", str(fps), "-i", "-", "-an",
             "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path)],
            stdin=subprocess.PIPE)

    def write(self, frame):
        self.proc.stdin.write(np.ascontiguousarray(frame).tobytes())

    def release(self):
        if self.proc.stdin:
            self.proc.stdin.close()
        self.proc.wait()


def _open_writer(path: Path, fps: int, width: int, height: int):
    try:
        import cv2
        fourcc = getattr(cv2, "VideoWriter_fourcc", None) or cv2.VideoWriter.fourcc
        writer = cv2.VideoWriter(str(path), fourcc(*"mp4v"), fps, (width, height))
        if writer.isOpened():
            return writer
        writer.release()
    except (ImportError, AttributeError):
        pass
    return _FfmpegWriter(path, fps, width, height)


# ---------------------------------------------------------------------------
# 연습용 GPX
# ---------------------------------------------------------------------------

def make_demo_gpx(path: str | Path, video_path: str | Path | None = None,
                  start=(37.49520, 126.95140), bearing_deg: float = 78.0,
                  seconds: float = 16.0, speed_mps: float = 1.2,
                  step_sec: float = 1.0, progress=print) -> Path:
    """연습용 영상과 시각이 맞는 GPX 트랙을 만든다.

    영상 파일을 함께 주면 그 영상의 촬영 시각에 맞춰 시간을 적는다. 그래서
    gps.resolve 가 시각으로 맞추는 길을 그대로 시험해 볼 수 있다.
    """
    from . import gps as gps_mod
    from . import video as video_mod

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    base = dt.datetime.now(dt.timezone.utc) - dt.timedelta(seconds=seconds)
    if video_path is not None and Path(video_path).exists():
        info = video_mod.probe(video_path)
        if info.start_time is not None:
            base = info.start_time
            seconds = info.duration_sec or seconds

    rad = math.radians(bearing_deg)
    lines = ['<?xml version="1.0" encoding="UTF-8"?>',
             '<gpx version="1.1" creator="pothole_system(연습용)" '
             'xmlns="http://www.topografix.com/GPX/1/1">',
             "  <trk><name>연습용 통학로</name><trkseg>"]

    n = int(seconds / step_sec) + 1
    for i in range(n):
        t = i * step_sec
        travelled = speed_mps * t
        lat, lon = gps_mod.offset(start[0], start[1],
                                  north_m=travelled * math.cos(rad),
                                  east_m=travelled * math.sin(rad))
        when = (base + dt.timedelta(seconds=t)).strftime("%Y-%m-%dT%H:%M:%SZ")
        lines.append(f'    <trkpt lat="{lat:.7f}" lon="{lon:.7f}">'
                     f"<ele>24.0</ele><time>{when}</time></trkpt>")

    lines += ["  </trkseg></trk>", "</gpx>"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    progress(f"  연습용 GPX: {path}  ({n}점, {speed_mps * seconds:.0f} m)")
    return path


# ---------------------------------------------------------------------------
# 실험 3 · 실험 5용 연습 사진 (물이 고인 포트홀을 가까이에서 찍은 것처럼)
# ---------------------------------------------------------------------------

PHOTO_WIDTH = 240
PHOTO_HEIGHT = 180
PHOTO_M_PER_PX = 0.004       # 한 픽셀이 땅에서 4 mm. 240px = 약 96 cm


def puddle_photo(incidence_deg: float = 53.1, filter_deg: float | None = None,
                 water: bool = True, pothole_m: float = 0.16,
                 width: int = PHOTO_WIDTH, height: int = PHOTO_HEIGHT,
                 meters_per_px: float = PHOTO_M_PER_PX, seed: int = 5) -> np.ndarray:
    """물이 고인 포트홀을 가까이에서 찍은 사진 한 장(0~1 밝기 행렬).

    사진 한 장 안에서는 보는 각도가 거의 같다고 보고 입사각을 하나로 둔다.
    편광 필터를 끼운 효과는 filter_deg 로 준다.
    """
    gx = (np.arange(width) - width / 2.0) * meters_per_px
    gy = (np.arange(height) - height / 2.0) * meters_per_px
    X, S = np.meshgrid(gx, gy)

    feat = Feature("pothole", s=0.0, x=0.0, size=pothole_m, depth=0.33,
                   phase=0.7, water_cm=5.0 if water else 0.0)
    theta = np.full((height, width), float(incidence_deg))

    gray = ground_brightness(S, X, [feat], incidence_deg=theta,
                             filter_deg=filter_deg, wet_road=water)
    rng = np.random.default_rng(seed)
    return np.clip(gray + rng.normal(0, 0.008, gray.shape), 0.0, 1.0)


def _save_photo(path: Path, gray: np.ndarray) -> Path:
    from . import report
    return report.write_png(path, report.matrix_to_rgb(gray, 0.0, 1.0))


def make_polar_photos(out_dir: str | Path, incidence_deg: float = 53.1,
                      step_deg: float = 15.0, water: bool = True,
                      seed: int = 5, progress=print) -> list[tuple[float, Path]]:
    """실험 3용. 편광 필터를 step_deg 씩 돌려 가며 같은 웅덩이를 찍은 사진들.

    필터 없이 찍은 사진도 `nofilter.png` 로 함께 만든다(밝기 비율의 기준).
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    _save_photo(out_dir / "nofilter.png",
                puddle_photo(incidence_deg, None, water, seed=seed))

    made = []
    for angle in np.arange(0.0, 180.0, step_deg):
        path = out_dir / f"filter_{int(round(angle)):03d}.png"
        _save_photo(path, puddle_photo(incidence_deg, float(angle), water, seed=seed))
        made.append((float(angle), path))

    progress(f"  실험 3용 사진 {len(made) + 1}장: {out_dir} "
             f"(입사각 {incidence_deg:.1f}°, {step_deg:g}°씩)")
    return made


def make_compare_photos(out_dir: str | Path, tilts=(20.0, 37.0, 60.0),
                        filter_deg: float = 90.0, water: bool = True,
                        seed: int = 5, progress=print) -> list[dict]:
    """실험 5용. 필터 없음 · 있음 두 조건 x 촬영 각도 세 가지 = 여섯 장.

    촬영 각도는 "수평면에서 몇 도 내려다보는가"다. 수면의 법선은 위를 향하므로
    입사각은 (90° − 촬영 각도)가 된다. 37° 내려다보면 입사각이 53°,
    곧 브루스터 각이다(6-2).
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for tilt in tilts:
        incidence = 90.0 - float(tilt)
        for label, phi in (("필터없음", None), (f"필터{filter_deg:g}도", filter_deg)):
            name = f"tilt{tilt:g}_{'nofilter' if phi is None else f'filter{phi:g}'}.png"
            path = _save_photo(out_dir / name,
                               puddle_photo(incidence, phi, water, seed=seed))
            rows.append({"tilt_deg": float(tilt), "incidence_deg": incidence,
                         "filter_deg": phi, "label": f"{tilt:g}° · {label}",
                         "path": path})

    # 비교 기준: 마른 포트홀 (물이 고이기 전)
    dry = _save_photo(out_dir / "dry.png",
                      puddle_photo(53.1, None, water=False, seed=seed))
    rows.insert(0, {"tilt_deg": 37.0, "incidence_deg": 53.1, "filter_deg": None,
                    "label": "마른 포트홀 (기준)", "path": dry})

    progress(f"  실험 5용 사진 {len(rows)}장: {out_dir}")
    return rows


# ---------------------------------------------------------------------------
# 학습 조각
# ---------------------------------------------------------------------------

def make_training_patches(n_per_kind: int = 90, patch: int = 24,
                          meters_per_cell: float = 0.015, seed: int = 11,
                          vectorize: bool = True):
    """24x24 학습 조각과 정답을 만든다. (X, t, kinds)를 돌려준다.

    영상과 같은 ground_brightness 를 쓰므로 여기서 학습한 판정기를 연습용
    영상에 바로 쓸 수 있다.

    손상은 두 가지(포트홀 · 균열)이고 착각은 일곱 가지여서 그냥 같은 수씩 만들면
    착각이 3.5배 많아진다. 그러면 전부 "착각"이라고 답하기만 해도 정확도가
    높게 나와서, 판정기가 손상을 놓치는 쪽으로 치우친다. 그래서 손상 조각을
    더 많이 만들어 양쪽 개수를 맞춘다.
    """
    from .classify import features as to_features

    rng = np.random.default_rng(seed)
    rows, labels, kinds = [], [], []
    per_damage = max(1, round(n_per_kind * len(DECOY_KINDS) / len(DAMAGE_KINDS)))

    for kind in DAMAGE_KINDS + DECOY_KINDS:
        for _ in range(per_damage if kind in DAMAGE_KINDS else n_per_kind):
            # 같은 포트홀도 가까이 찍히면 조각 안에서 크고, 멀리 찍히면 작다.
            # 분석 격자에서 칸 하나는 가까운 행 약 1.3 cm, 먼 행 약 3 cm이므로
            # 그 범위를 덮도록 배율을 흔든다.
            scale = float(rng.uniform(0.75, 2.0))
            mpc = meters_per_cell * scale
            gy = (np.arange(patch) - (patch - 1) / 2.0) * mpc
            S, X = np.meshgrid(gy, gy, indexing="ij")

            # 조각 안에서 중심이 조금 비켜 있게
            off_s = float(rng.uniform(-0.25, 0.25)) * patch * mpc
            off_x = float(rng.uniform(-0.25, 0.25)) * patch * mpc
            # 보행로 안 어느 자리에서 찍혔는지
            if kind == "border":
                # 흰 경계선이 조각 한가운데를 지나가게 둔다. 선의 어두운 쪽이
                # 주변보다 어두워 손상 후보로 잡히므로 반드시 배워야 하는 착각이다.
                x_base = float(rng.choice([-1.0, 1.0])) + float(rng.uniform(-0.06, 0.06))
            else:
                x_base = float(rng.uniform(-0.85, 0.85))
            s_base = float(rng.uniform(0.0, 20.0))

            feat = _random_feature(kind, rng, s_base + off_s, x_base + off_x,
                                   patch * mpc)
            gray = ground_brightness(s_base + S, x_base + X,
                                     [] if feat is None else [feat],
                                     lighting=float(rng.uniform(0.9, 1.1)))
            gray = gray + rng.normal(0, 0.012, gray.shape)

            clean = np.clip(gray, 0, 1)
            rows.append(to_features(clean) if vectorize else clean)
            labels.append(1.0 if kind in DAMAGE_KINDS else -1.0)
            kinds.append(kind)

    if not vectorize:
        return rows, np.array(labels), kinds          # 24x24 조각 그대로
    X_out = np.vstack([r[None, :] for r in rows])
    return X_out, np.array(labels), kinds


def _random_feature(kind: str, rng, s: float, x: float, span: float) -> Feature | None:
    """조각 하나에 넣을 특징을 아무렇게나 하나 만든다.

    "plain"(성한 노면)과 "border"(보행로 경계선)는 노면 자체가 그대로 보이면
    되므로 아무것도 넣지 않는다.
    """
    if kind in ("plain", "border"):
        return None
    size = {
        "pothole": rng.uniform(0.25, 0.48),
        "crack": rng.uniform(0.05, 0.10),
        "manhole": rng.uniform(0.30, 0.55),
        "leaves": rng.uniform(0.35, 0.65),
        "oil": rng.uniform(0.35, 0.70),
        "shadow": rng.uniform(0.45, 1.10),
        "paint": rng.uniform(0.12, 0.25),
    }[kind] * span
    depth = {
        "pothole": rng.uniform(0.22, 0.40),
        "crack": rng.uniform(0.20, 0.34),
        "manhole": rng.uniform(0.18, 0.32),
        "leaves": rng.uniform(0.16, 0.28),
        "oil": rng.uniform(0.12, 0.22),
        "shadow": rng.uniform(0.10, 0.18),
        "paint": 0.0,
    }[kind]
    return Feature(kind=kind, s=s, x=x, size=float(size), depth=float(depth),
                   phase=float(rng.uniform(0, 6.28)),
                   length=float(rng.uniform(0.5, 1.1) * span),
                   angle=float(rng.uniform(0, math.pi)))


def patch_gallery(kinds_wanted=None, per_kind: int = 4, patch: int = 24,
                  seed: int = 3) -> list[tuple[str, np.ndarray]]:
    """그림 8처럼 보여 줄 조각 예시 목록 [(종류, 24x24 행렬), ...]."""
    rng = np.random.default_rng(seed)
    wanted = kinds_wanted or (DAMAGE_KINDS + DECOY_KINDS)
    out = []
    mpc = 0.015
    grid = (np.arange(patch) - (patch - 1) / 2.0) * mpc
    S, X = np.meshgrid(grid, grid, indexing="ij")
    for kind in wanted:
        for _ in range(per_kind):
            feat = _random_feature(kind, rng, 0.0, 0.0, patch * mpc)
            x_base = (1.0 if kind == "border" else 0.0) + float(rng.uniform(-0.06, 0.06))
            gray = ground_brightness(S, X + x_base, [] if feat is None else [feat])
            out.append((kind, np.clip(gray, 0, 1)))
    return out
