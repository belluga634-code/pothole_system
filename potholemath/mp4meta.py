"""mp4 파일 안에 적혀 있는 촬영 시각과 좌표를 읽는다.

mp4는 "박스"라고 부르는 상자들이 겹겹이 들어 있는 구조다. 상자 하나는

    [길이 4바이트][이름 4바이트][내용 ...]

으로 되어 있다. 필요한 것은 두 곳이다.

    moov/mvhd            촬영을 시작한 시각 (1904-01-01부터 몇 초인지)
    moov/udta/(c)xyz     촬영 지점의 위도와 경도 (아이폰 · 안드로이드가 적어 둔다)

바깥 라이브러리 없이 직접 읽는다.
"""

from __future__ import annotations

import datetime as dt
import re
import struct
from dataclasses import dataclass
from pathlib import Path

# mp4의 시각 기준점은 1904-01-01 00:00:00 UTC 다.
_EPOCH_1904 = dt.datetime(1904, 1, 1, tzinfo=dt.timezone.utc)

# 상자 안에 또 상자가 들어 있는 것들만 파고든다.
_CONTAINERS = {b"moov", b"udta", b"trak", b"mdia", b"meta", b"ilst"}

# ISO 6709 좌표 문자열: "+37.5665+126.9780+045.000/"
_ISO6709 = re.compile(rb"([+-]\d{1,3}(?:\.\d+)?)([+-]\d{1,3}(?:\.\d+)?)([+-]\d+(?:\.\d+)?)?")


@dataclass
class Mp4Meta:
    """mp4에서 읽어낸 정보."""

    creation_time: dt.datetime | None = None   # 촬영 시작 시각
    duration_sec: float | None = None          # 영상 길이
    latitude: float | None = None
    longitude: float | None = None
    altitude: float | None = None

    @property
    def has_location(self) -> bool:
        return self.latitude is not None and self.longitude is not None


def _walk(fh, end: int, path: str = "", depth: int = 0):
    """상자를 차례로 훑어 (경로, 이름, 내용 시작 위치, 내용 길이)를 내놓는다."""
    while fh.tell() + 8 <= end and depth < 8:
        start = fh.tell()
        header = fh.read(8)
        if len(header) < 8:
            return
        size = struct.unpack(">I", header[:4])[0]
        name = header[4:8]

        if size == 1:                            # 64비트 길이
            ext = fh.read(8)
            if len(ext) < 8:
                return
            size = struct.unpack(">Q", ext)[0]
            body_start = start + 16
        elif size == 0:                          # 파일 끝까지
            size = end - start
            body_start = start + 8
        else:
            body_start = start + 8

        if size < 8:
            return
        body_len = start + size - body_start
        here = f"{path}/{name.decode('latin-1')}"

        yield here, name, body_start, body_len

        if name in _CONTAINERS:
            fh.seek(body_start)
            if name == b"meta":                  # meta 는 4바이트 머리가 더 붙는다
                fh.read(4)
            yield from _walk(fh, body_start + body_len, here, depth + 1)

        fh.seek(start + size)


def _parse_mvhd(body: bytes) -> tuple[dt.datetime | None, float | None]:
    """mvhd 상자에서 (촬영 시각, 영상 길이 초)."""
    if not body:
        return None, None
    version = body[0]
    try:
        if version == 1:
            created, _modified, timescale, duration = struct.unpack(">QQIQ", body[4:36])
        else:
            created, _modified, timescale, duration = struct.unpack(">IIII", body[4:20])
    except struct.error:
        return None, None

    when = None
    if created > 0:
        try:
            when = _EPOCH_1904 + dt.timedelta(seconds=int(created))
        except OverflowError:
            when = None
    length = (duration / timescale) if timescale else None
    return when, length


def _parse_xyz(body: bytes) -> tuple[float | None, float | None, float | None]:
    """(c)xyz 상자에서 (위도, 경도, 고도)."""
    match = _ISO6709.search(body)
    if not match:
        return None, None, None
    lat = float(match.group(1))
    lon = float(match.group(2))
    alt = float(match.group(3)) if match.group(3) else None
    if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
        return None, None, None
    return lat, lon, alt


def read(path: str | Path) -> Mp4Meta:
    """mp4(또는 mov) 파일에서 촬영 시각과 좌표를 읽는다. 없으면 None으로 둔다."""
    path = Path(path)
    meta = Mp4Meta()
    if not path.exists():
        return meta

    size = path.stat().st_size
    try:
        with path.open("rb") as fh:
            for here, name, body_start, body_len in _walk(fh, size):
                if body_len <= 0 or body_len > 4_000_000:
                    continue
                if name == b"mvhd" and meta.creation_time is None:
                    fh.seek(body_start)
                    when, length = _parse_mvhd(fh.read(min(body_len, 128)))
                    meta.creation_time = when
                    meta.duration_sec = length
                elif name in (b"\xa9xyz", b"xyz ", b"loci") and not meta.has_location:
                    fh.seek(body_start)
                    lat, lon, alt = _parse_xyz(fh.read(min(body_len, 256)))
                    if lat is not None:
                        meta.latitude, meta.longitude, meta.altitude = lat, lon, alt
    except (OSError, struct.error):
        return meta

    return meta


def file_mtime(path: str | Path) -> dt.datetime:
    """파일을 마지막으로 고친 시각. mp4에 시각이 없을 때 쓰는 마지막 수단이다."""
    ts = Path(path).stat().st_mtime
    return dt.datetime.fromtimestamp(ts, tz=dt.timezone.utc)
