"""프레임마다 "여기가 어디인가"를 붙인다.

GPS를 넣는 방법은 네 가지를 모두 지원하고, 있는 것을 자동으로 고른다.

  1. GPX 트랙 파일        스마트폰 기록 앱(GPS Logger, Strava 등)의 .gpx
                          영상 시각과 맞춰 프레임마다 좌표를 보간한다. 가장 정확하다.
  2. CSV 파일             time,lat,lon  또는  t_sec,lat,lon  또는  name,lat,lon
  3. 영상에 내장된 좌표    mp4의 (c)xyz. 보통 촬영 시작 지점 한 점뿐이다.
  4. 손으로 적은 구간      시작 좌표와 끝 좌표만 주면 그 사이를 고르게 나눈다.
                          계획서 7장의 "400 m를 20 m 간격 20지점" 방식.

어느 방법이든 Locator.at(영상 시작부터 몇 초) -> (위도, 경도) 로 쓴다.
"""

from __future__ import annotations

import csv
import datetime as dt
import math
import re
import xml.etree.ElementTree as ET
from bisect import bisect_left
from dataclasses import dataclass
from pathlib import Path

from . import mp4meta

EARTH_RADIUS_M = 6_371_000.0


# ---------------------------------------------------------------------------
# 두 지점 사이의 거리
# ---------------------------------------------------------------------------

def haversine(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """두 좌표 사이의 거리(m).

    >>> round(haversine(37.5665, 126.9780, 37.5665, 126.9790), 1)
    88.1
    """
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = p2 - p1
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * EARTH_RADIUS_M * math.asin(math.sqrt(a))


def bearing(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """첫 점에서 둘째 점을 바라보는 방향(도). 북쪽이 0, 시계 방향.

    >>> round(bearing(37.5665, 126.9780, 37.5665, 126.9790), 1)   # 정동쪽
    90.0
    """
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dl = math.radians(lon2 - lon1)
    y = math.sin(dl) * math.cos(p2)
    x = math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl)
    return math.degrees(math.atan2(y, x)) % 360.0


def offset(lat: float, lon: float, north_m: float, east_m: float) -> tuple[float, float]:
    """어떤 지점에서 북쪽으로 north_m, 동쪽으로 east_m 떨어진 좌표."""
    dlat = north_m / EARTH_RADIUS_M * 180.0 / math.pi
    dlon = east_m / (EARTH_RADIUS_M * math.cos(math.radians(lat))) * 180.0 / math.pi
    return lat + dlat, lon + dlon


# ---------------------------------------------------------------------------
# 좌표 묶음
# ---------------------------------------------------------------------------

@dataclass
class Fix:
    """한 시각의 좌표."""

    t: float                    # 기준 시각으로부터의 초
    lat: float
    lon: float
    ele: float | None = None
    when: dt.datetime | None = None
    name: str = ""


@dataclass
class Locator:
    """영상 시각(초)을 좌표로 바꿔 주는 것."""

    fixes: list[Fix]
    source: str
    offset_sec: float = 0.0     # 영상 시각에 더해서 트랙 시각과 맞출 값

    def __post_init__(self):
        self.fixes = sorted(self.fixes, key=lambda f: f.t)
        self._times = [f.t for f in self.fixes]

    @property
    def is_empty(self) -> bool:
        return not self.fixes

    @property
    def is_single_point(self) -> bool:
        return len(self.fixes) == 1

    def at(self, video_sec: float) -> tuple[float, float] | None:
        """영상 시작부터 video_sec 초 지점의 좌표를 보간해 돌려준다."""
        if not self.fixes:
            return None
        if len(self.fixes) == 1:
            f = self.fixes[0]
            return f.lat, f.lon

        t = video_sec + self.offset_sec
        if t <= self._times[0]:
            f = self.fixes[0]
            return f.lat, f.lon
        if t >= self._times[-1]:
            f = self.fixes[-1]
            return f.lat, f.lon

        k = bisect_left(self._times, t)
        a, b = self.fixes[k - 1], self.fixes[k]
        span = b.t - a.t
        if span <= 0:
            return a.lat, a.lon
        u = (t - a.t) / span                 # 두 점 사이를 직선으로 잇고 비율만큼 간다
        return a.lat + (b.lat - a.lat) * u, a.lon + (b.lon - a.lon) * u

    def heading_at(self, video_sec: float, window_sec: float = 2.0) -> float | None:
        """그 시각에 걸어가고 있던 방향(도). 점이 하나뿐이면 알 수 없다.

        한 걸음 사이의 좌표 차이는 GPS 오차에 묻히므로, 앞뒤 window_sec 초의
        위치를 이어서 방향을 잡는다.
        """
        if len(self.fixes) < 2:
            return None
        before = self.at(video_sec - window_sec)
        after = self.at(video_sec + window_sec)
        if before is None or after is None:
            return None
        if haversine(before[0], before[1], after[0], after[1]) < 0.5:
            first, last = self.fixes[0], self.fixes[-1]   # 거의 멈춰 있었다
            if haversine(first.lat, first.lon, last.lat, last.lon) < 0.5:
                return None
            return bearing(first.lat, first.lon, last.lat, last.lon)
        return bearing(before[0], before[1], after[0], after[1])

    def project(self, video_sec: float, forward_m: float,
                lateral_m: float) -> tuple[float, float] | None:
        """그 시각의 내 위치에서 앞으로 forward_m, 오른쪽으로 lateral_m 떨어진 좌표.

        사진에 찍힌 포트홀은 카메라보다 몇 m 앞에 있다. 그 자리를 지도에 찍으려면
        걸어가던 방향으로 그만큼 밀어 주어야 한다.
        """
        here = self.at(video_sec)
        if here is None:
            return None
        head = self.heading_at(video_sec)
        if head is None:
            return here                      # 방향을 모르면 내 자리를 그대로 쓴다
        rad = math.radians(head)
        north = forward_m * math.cos(rad) - lateral_m * math.sin(rad)
        east = forward_m * math.sin(rad) + lateral_m * math.cos(rad)
        return offset(here[0], here[1], north, east)

    def track(self) -> list[tuple[float, float]]:
        """지도에 경로를 그릴 때 쓸 좌표 목록."""
        return [(f.lat, f.lon) for f in self.fixes]

    def total_distance_m(self) -> float:
        return sum(haversine(self.fixes[i].lat, self.fixes[i].lon,
                             self.fixes[i + 1].lat, self.fixes[i + 1].lon)
                   for i in range(len(self.fixes) - 1))

    def describe(self) -> str:
        if self.is_empty:
            return "좌표 없음 - 지도 표시를 건너뛴다"
        if self.is_single_point:
            f = self.fixes[0]
            return f"{self.source}: 한 점 ({f.lat:.6f}, {f.lon:.6f})"
        return (f"{self.source}: {len(self.fixes)}점, "
                f"{self.total_distance_m():.0f} m, 시각 보정 {self.offset_sec:+.1f}초")


def empty() -> Locator:
    return Locator(fixes=[], source="없음")


# ---------------------------------------------------------------------------
# 1. GPX 트랙 파일
# ---------------------------------------------------------------------------

def _parse_time(text: str) -> dt.datetime | None:
    text = (text or "").strip()
    if not text:
        return None
    text = text.replace("Z", "+00:00")
    try:
        parsed = dt.datetime.fromisoformat(text)
    except ValueError:
        for fmt in ("%Y-%m-%dT%H:%M:%S.%f%z", "%Y-%m-%dT%H:%M:%S%z",
                    "%Y-%m-%d %H:%M:%S", "%Y/%m/%d %H:%M:%S"):
            try:
                parsed = dt.datetime.strptime(text, fmt)
                break
            except ValueError:
                continue
        else:
            return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=dt.timezone.utc)
    return parsed.astimezone(dt.timezone.utc)


def from_gpx(path: str | Path) -> Locator:
    """GPX 파일에서 좌표를 읽는다. 시각은 UTC 기준 절대 시각으로 둔다."""
    path = Path(path)
    tree = ET.parse(path)
    fixes: list[Fix] = []

    for el in tree.iter():
        tag = el.tag.rsplit("}", 1)[-1]
        if tag not in ("trkpt", "rtept", "wpt"):
            continue
        try:
            lat = float(el.attrib["lat"])
            lon = float(el.attrib["lon"])
        except (KeyError, ValueError):
            continue

        when = None
        ele = None
        name = ""
        for child in el:
            ctag = child.tag.rsplit("}", 1)[-1]
            if ctag == "time":
                when = _parse_time(child.text or "")
            elif ctag == "ele":
                try:
                    ele = float(child.text or "")
                except ValueError:
                    pass
            elif ctag == "name":
                name = (child.text or "").strip()
        fixes.append(Fix(t=0.0, lat=lat, lon=lon, ele=ele, when=when, name=name))

    if not fixes:
        raise ValueError(f"GPX 안에 좌표가 없다: {path}")

    stamped = [f for f in fixes if f.when is not None]
    if stamped:
        base = min(f.when for f in stamped)
        for f in fixes:
            f.t = (f.when - base).total_seconds() if f.when else 0.0
        return Locator(fixes=fixes, source=f"GPX {path.name}")

    # 시각이 없으면 점들이 고르게 찍혔다고 보고 번호를 시각처럼 쓴다.
    for i, f in enumerate(fixes):
        f.t = float(i)
    return Locator(fixes=fixes, source=f"GPX {path.name}(시각 없음)")


def gpx_base_time(path: str | Path) -> dt.datetime | None:
    """GPX의 첫 점이 찍힌 절대 시각(영상 시각과 맞출 때 쓴다)."""
    try:
        tree = ET.parse(Path(path))
    except (ET.ParseError, OSError):
        return None
    times = []
    for el in tree.iter():
        if el.tag.rsplit("}", 1)[-1] == "time":
            when = _parse_time(el.text or "")
            if when:
                times.append(when)
    return min(times) if times else None


# ---------------------------------------------------------------------------
# 2. CSV 파일
# ---------------------------------------------------------------------------

_LAT_KEYS = ("lat", "latitude", "위도")
_LON_KEYS = ("lon", "lng", "long", "longitude", "경도")
_TIME_KEYS = ("time", "timestamp", "datetime", "시각", "시간")
_TSEC_KEYS = ("t_sec", "tsec", "sec", "seconds", "video_sec", "초")
_NAME_KEYS = ("name", "point", "지점", "지점명", "label")


def _pick(row: dict, keys) -> str | None:
    lowered = {(k or "").strip().lower(): v for k, v in row.items()}
    for key in keys:
        if key in lowered and (lowered[key] or "").strip():
            return lowered[key].strip()
    return None


def from_csv(path: str | Path) -> Locator:
    """CSV에서 좌표를 읽는다.

    쓸 수 있는 열 이름
        위도   lat / latitude / 위도
        경도   lon / lng / longitude / 경도
        시각   time / timestamp (절대 시각)  또는  t_sec / 초 (영상 시작부터의 초)
        이름   name / 지점 (없어도 된다)

    시각 열이 아예 없으면 적어 둔 순서대로 고르게 지나간다고 본다
    (계획서 7장의 20지점 방식).
    """
    path = Path(path)
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise ValueError(f"CSV가 비어 있다: {path}")

    fixes: list[Fix] = []
    mode = "order"
    for i, row in enumerate(rows):
        lat_s, lon_s = _pick(row, _LAT_KEYS), _pick(row, _LON_KEYS)
        if lat_s is None or lon_s is None:
            continue
        try:
            lat, lon = float(lat_s), float(lon_s)
        except ValueError:
            continue

        when = _parse_time(_pick(row, _TIME_KEYS) or "")
        tsec = _pick(row, _TSEC_KEYS)
        if when is not None:
            mode = "absolute"
            t = 0.0
        elif tsec is not None:
            mode = "relative"
            t = float(tsec)
        else:
            t = float(i)

        fixes.append(Fix(t=t, lat=lat, lon=lon, when=when,
                         name=_pick(row, _NAME_KEYS) or ""))

    if not fixes:
        raise ValueError(f"CSV에서 위도/경도 열을 찾지 못했다: {path}\n"
                         f"열 이름은 lat,lon 또는 위도,경도 로 적어야 한다.")

    if mode == "absolute":
        base = min(f.when for f in fixes if f.when)
        for f in fixes:
            f.t = (f.when - base).total_seconds() if f.when else 0.0
    return Locator(fixes=fixes, source=f"CSV {path.name}({mode})")


def csv_base_time(path: str | Path) -> dt.datetime | None:
    try:
        loc = from_csv(path)
    except (ValueError, OSError):
        return None
    times = [f.when for f in loc.fixes if f.when]
    return min(times) if times else None


# ---------------------------------------------------------------------------
# 3. 영상에 내장된 좌표
# ---------------------------------------------------------------------------

def from_video(path: str | Path) -> Locator:
    """mp4의 (c)xyz에 적힌 촬영 지점 좌표. 보통 한 점뿐이다."""
    meta = mp4meta.read(path)
    if not meta.has_location:
        return empty()
    return Locator(fixes=[Fix(t=0.0, lat=meta.latitude, lon=meta.longitude,
                              ele=meta.altitude, when=meta.creation_time)],
                   source="영상 내장 좌표(mp4 (c)xyz)")


# ---------------------------------------------------------------------------
# 4. 손으로 적은 구간
# ---------------------------------------------------------------------------

_COORD_PAIR = re.compile(r"^\s*([+-]?\d+(?:\.\d+)?)\s*[, ]\s*([+-]?\d+(?:\.\d+)?)\s*$")


def parse_coord(text: str) -> tuple[float, float]:
    """"37.5665,126.9780" 같은 문자열을 (위도, 경도)로."""
    m = _COORD_PAIR.match(text)
    if not m:
        raise ValueError(f'좌표는 "위도,경도" 로 적어야 한다: {text!r}')
    lat, lon = float(m.group(1)), float(m.group(2))
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        raise ValueError(f"좌표 범위가 이상하다: {lat}, {lon}")
    return lat, lon


def from_endpoints(start: tuple[float, float], end: tuple[float, float],
                   duration_sec: float, n_points: int = 21) -> Locator:
    """시작 좌표와 끝 좌표만으로, 그 사이를 일정한 속도로 걸었다고 보는 경로.

    계획서 7장처럼 교문에서 버스 정류장까지 400 m를 한 번에 찍었다면
    두 끝 좌표만 지도에서 읽어 적으면 된다.
    """
    if n_points < 2:
        raise ValueError("점은 두 개 이상이어야 한다")
    fixes = []
    for i in range(n_points):
        u = i / (n_points - 1)
        fixes.append(Fix(t=u * duration_sec,
                         lat=start[0] + (end[0] - start[0]) * u,
                         lon=start[1] + (end[1] - start[1]) * u,
                         name=f"{i + 1}번"))
    return Locator(fixes=fixes, source="손으로 적은 시작·끝 좌표")


def constant(lat: float, lon: float, label: str = "손으로 적은 한 지점") -> Locator:
    return Locator(fixes=[Fix(t=0.0, lat=lat, lon=lon)], source=label)


# ---------------------------------------------------------------------------
# 있는 것을 자동으로 고른다
# ---------------------------------------------------------------------------

def resolve(video_path: str | Path, duration_sec: float,
            video_start: dt.datetime | None = None,
            gpx: str | Path | None = None,
            csv_path: str | Path | None = None,
            start_coord: str | None = None,
            end_coord: str | None = None,
            offset_sec: float | None = None,
            align: str = "auto") -> Locator:
    """쓸 수 있는 GPS 정보를 찾아 Locator 하나로 만든다.

    고르는 순서: GPX > CSV > 손으로 적은 좌표 > 영상 내장 좌표 > 없음

    align
        "auto"   영상에 적힌 촬영 시각으로 맞추고, 그래도 어긋나 보이면 시작끼리 맞춘다
        "start"  무조건 트랙 시작과 영상 시작을 맞춘다(시계가 안 맞는 폰에 쓴다)
        "clock"  무조건 촬영 시각 그대로 쓴다
    """
    if gpx:
        loc = from_gpx(gpx)
        base = gpx_base_time(gpx)
    elif csv_path:
        loc = from_csv(csv_path)
        base = csv_base_time(csv_path)
    elif start_coord and end_coord:
        return from_endpoints(parse_coord(start_coord), parse_coord(end_coord), duration_sec)
    elif start_coord:
        lat, lon = parse_coord(start_coord)
        return constant(lat, lon)
    else:
        return from_video(video_path)

    if offset_sec is not None:
        loc.offset_sec = float(offset_sec)
        loc.source += f" (시각 보정 {offset_sec:+.1f}초, 직접 지정)"
        return loc

    # 트랙 시각이 절대 시각이면 영상 촬영 시각과 맞춰야 한다.
    if base is not None and video_start is not None and align in ("auto", "clock"):
        shift = (video_start - base).total_seconds()
        span = loc.fixes[-1].t - loc.fixes[0].t
        reasonable = -86400 <= shift <= 86400 and shift + duration_sec >= -60 and shift <= span + 60
        if align == "clock" or reasonable:
            loc.offset_sec = shift
            return loc
        loc.source += " (촬영 시각이 트랙과 너무 어긋나 시작끼리 맞췄다)"

    loc.offset_sec = loc.fixes[0].t          # 시작끼리 맞춘다
    return loc
