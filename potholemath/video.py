"""영상에서 프레임 단위로 이미지를 가져온다.

한 번 촬영한 영상에는 같은 포트홀이 수십 장 들어 있다. 전부 쓸 필요는 없으므로
일정한 시간 간격(기본 0.5초)으로 뽑아 쓴다. 걷는 속도가 1.2 m/s 정도이므로
0.5초면 약 60 cm마다 한 장이고, 포트홀 하나가 두세 장에 걸쳐 찍힌다.

영상을 읽는 일은 수학 탐구의 대상이 아니므로 OpenCV(없으면 ffmpeg)에 맡긴다.
읽어 온 프레임을 행렬로 바꾸는 5-1부터가 직접 계산하는 부분이다.
"""

from __future__ import annotations

import datetime as dt
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np

from . import mp4meta


@dataclass
class Frame:
    """영상에서 뽑아낸 한 장."""

    index: int            # 영상에서 몇 번째 프레임인지
    time_sec: float       # 영상 시작부터 몇 초인지
    rgb: np.ndarray       # 높이 x 너비 x 3, 0~255


@dataclass
class VideoInfo:
    path: Path
    width: int
    height: int
    fps: float
    frame_count: int
    duration_sec: float
    start_time: dt.datetime | None     # 촬영을 시작한 시각 (UTC)
    start_time_source: str             # 그 시각을 어디서 읽었는지
    backend: str

    def describe(self) -> str:
        when = self.start_time.isoformat() if self.start_time else "알 수 없음"
        return (f"{self.path.name}  {self.width}x{self.height}  {self.fps:.2f}fps  "
                f"{self.duration_sec:.1f}초  촬영 시각 {when} ({self.start_time_source})")


def _have_cv2():
    try:
        import cv2
        return cv2
    except ImportError:
        return None


def _ffmpeg_exe() -> str | None:
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        pass
    import shutil
    return shutil.which("ffmpeg")


def probe(path: str | Path) -> VideoInfo:
    """영상의 크기 · 길이 · 촬영 시각을 알아본다."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"영상을 찾을 수 없다: {path}")

    cv2 = _have_cv2()
    width = height = frame_count = 0
    fps = 0.0
    backend = "none"

    if cv2 is not None:
        cap = cv2.VideoCapture(str(path))
        if cap.isOpened():
            backend = "opencv"
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = float(cap.get(cv2.CAP_PROP_FPS)) or 0.0
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()

    if backend == "none":
        if _ffmpeg_exe() is None:
            raise RuntimeError(
                "영상을 읽을 수 없다. 다음 중 하나를 설치해야 한다:\n"
                "  pip install opencv-python-headless\n"
                "  pip install imageio-ffmpeg")
        backend = "ffmpeg"
        width, height, fps, frame_count = _ffmpeg_probe(path)

    meta = mp4meta.read(path)
    duration = (frame_count / fps) if (fps and frame_count) else (meta.duration_sec or 0.0)

    if meta.creation_time is not None:
        start, source = meta.creation_time, "mp4 메타데이터(mvhd)"
    else:
        start, source = mp4meta.file_mtime(path) - dt.timedelta(seconds=duration), "파일 수정 시각(추정)"

    return VideoInfo(path=path, width=width, height=height, fps=fps or 30.0,
                     frame_count=frame_count, duration_sec=duration,
                     start_time=start, start_time_source=source, backend=backend)


def _ffmpeg_probe(path: Path) -> tuple[int, int, float, int]:
    """ffmpeg 로 크기와 fps를 알아본다(OpenCV가 없을 때)."""
    exe = _ffmpeg_exe()
    out = subprocess.run([exe, "-hide_banner", "-i", str(path)],
                         capture_output=True, text=True, errors="replace").stderr
    import re
    size = re.search(r"(\d{2,5})x(\d{2,5})", out)
    rate = re.search(r"([\d.]+) fps", out)
    dur = re.search(r"Duration: (\d+):(\d+):([\d.]+)", out)
    width = int(size.group(1)) if size else 0
    height = int(size.group(2)) if size else 0
    fps = float(rate.group(1)) if rate else 30.0
    seconds = 0.0
    if dur:
        seconds = int(dur.group(1)) * 3600 + int(dur.group(2)) * 60 + float(dur.group(3))
    return width, height, fps, int(round(seconds * fps))


def iter_frames(path: str | Path, every_sec: float = 0.5,
                max_frames: int | None = None,
                start_sec: float = 0.0,
                end_sec: float | None = None) -> Iterator[Frame]:
    """영상을 처음부터 끝까지 읽으며 every_sec 간격으로 프레임을 내놓는다.

    건너뛰기(seek)를 쓰지 않고 차례로 읽는다. 폰으로 찍은 영상은 건너뛰기가
    정확하지 않은 경우가 많아, 시간이 밀려 GPS 좌표와 어긋날 수 있다.
    """
    info = probe(path)
    cv2 = _have_cv2()
    if info.backend == "opencv" and cv2 is not None:
        yield from _iter_opencv(cv2, Path(path), info, every_sec, max_frames, start_sec, end_sec)
    else:
        yield from _iter_ffmpeg(Path(path), info, every_sec, max_frames, start_sec, end_sec)


def _iter_opencv(cv2, path: Path, info: VideoInfo, every_sec: float,
                 max_frames: int | None, start_sec: float, end_sec: float | None):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"영상을 열 수 없다: {path}")

    fps = info.fps or 30.0
    next_sample = start_sec
    taken = 0
    index = -1
    try:
        while True:
            ok, frame_bgr = cap.read()
            if not ok:
                break
            index += 1
            t = index / fps
            if end_sec is not None and t > end_sec:
                break
            if t + 1e-9 < next_sample:
                continue
            next_sample = t + every_sec
            yield Frame(index=index, time_sec=t,
                        rgb=cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
            taken += 1
            if max_frames is not None and taken >= max_frames:
                break
    finally:
        cap.release()


def _iter_ffmpeg(path: Path, info: VideoInfo, every_sec: float,
                 max_frames: int | None, start_sec: float, end_sec: float | None):
    """ffmpeg 로 프레임을 받아 온다(OpenCV가 없을 때)."""
    exe = _ffmpeg_exe()
    w, h = info.width, info.height
    if not (w and h):
        raise RuntimeError("영상 크기를 알 수 없다.")

    rate = 1.0 / every_sec if every_sec > 0 else info.fps
    cmd = [exe, "-hide_banner", "-loglevel", "error"]
    if start_sec:
        cmd += ["-ss", str(start_sec)]
    if end_sec is not None:
        cmd += ["-to", str(end_sec)]
    cmd += ["-i", str(path), "-vf", f"fps={rate}",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]

    frame_bytes = w * h * 3
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    taken = 0
    try:
        while True:
            buf = proc.stdout.read(frame_bytes)
            if not buf or len(buf) < frame_bytes:
                break
            t = start_sec + taken * every_sec
            yield Frame(index=int(round(t * info.fps)), time_sec=t,
                        rgb=np.frombuffer(buf, dtype=np.uint8).reshape(h, w, 3))
            taken += 1
            if max_frames is not None and taken >= max_frames:
                break
    finally:
        if proc.stdout:
            proc.stdout.close()
        proc.terminate()


IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")


def load_image(path: str | Path) -> np.ndarray:
    """사진 한 장을 RGB 배열로 읽는다 (실험 3 · 실험 5용).

    편광 필터 실험은 영상이 아니라 사진 여러 장으로 하므로 따로 필요하다.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"사진을 찾을 수 없다: {path}")

    cv2 = _have_cv2()
    if cv2 is not None:
        import numpy as _np
        buf = _np.fromfile(str(path), dtype=_np.uint8)   # 한글 경로도 읽히게
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if img is not None:
            return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    exe = _ffmpeg_exe()
    if exe is None:
        raise RuntimeError(f"사진을 읽을 수 없다: {path}\n"
                           "  pip install opencv-python-headless 가 필요하다.")
    out = subprocess.run([exe, "-hide_banner", "-loglevel", "error", "-i", str(path),
                          "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         capture_output=True)
    w, h, _, _ = _ffmpeg_probe(path)
    if not (w and h) or len(out.stdout) < w * h * 3:
        raise RuntimeError(f"사진을 읽을 수 없다: {path}")
    return np.frombuffer(out.stdout[:w * h * 3], dtype=np.uint8).reshape(h, w, 3)


def list_images(folder: str | Path) -> list[Path]:
    """폴더 안의 사진 파일을 이름 순서로."""
    folder = Path(folder)
    return sorted(p for p in folder.iterdir()
                  if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)


def first_frame(path: str | Path, at_sec: float = 0.0) -> Frame:
    """보행 구간 꼭짓점을 정할 때 쓸 한 장만 가져온다."""
    for frame in iter_frames(path, every_sec=1.0, max_frames=1, start_sec=at_sec):
        return frame
    raise RuntimeError(f"{at_sec}초에서 프레임을 읽지 못했다: {path}")
