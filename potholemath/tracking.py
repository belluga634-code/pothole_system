"""11장 확장 방향 ④. 손상 진행 추적 - 직선의 기울기.

같은 지점을 매주 같은 위치와 높이에서 찍어 손상 넓이 A를 기록하면 A를 주차 t에
대한 함수로 볼 수 있다. 두 측정점을 잇는 직선의 기울기가 일주일에 늘어난 넓이다.

판정 규칙 (계획서 그대로)
    넓이가 0.1㎡ 이상이거나 주당 증가량(기울기)이 0.02㎡ 이상이면 우선 신고 대상.
"""

from __future__ import annotations

import csv
import html
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import gps, report


@dataclass
class Visit:
    """한 지점을 한 번 측정한 기록."""

    session: str
    week: float
    area_m2: float
    lat: float | None
    lon: float | None
    detection_id: str
    crop_png: str = ""


@dataclass
class Spot:
    """여러 주에 걸쳐 같은 곳으로 묶인 한 지점."""

    name: str
    lat: float | None
    lon: float | None
    visits: list[Visit] = field(default_factory=list)
    slope: float = 0.0
    latest_area: float = 0.0
    max_area: float = 0.0
    risk: str = "기록"
    reason: str = ""

    def series(self) -> list[tuple[float, float]]:
        """주차별 넓이 (주차 순서대로).

        한 주에 같은 지점이 여러 번 잡히면(한 영상에 두세 조각으로 나뉘어 찍히면)
        그중 가장 큰 값을 그 주의 넓이로 삼는다. 넓이를 더하면 같은 구멍을
        두 번 세게 된다.
        """
        by_week: dict[float, float] = {}
        for v in self.visits:
            by_week[v.week] = max(by_week.get(v.week, 0.0), v.area_m2)
        return sorted(by_week.items())


def fit_slope(points: list[tuple[float, float]]) -> float:
    """주차 t와 넓이 A의 관계를 직선으로 보고 기울기를 구한다(㎡/주).

    측정이 두 번이면 두 점을 잇는 직선의 기울기 그대로다.

    >>> round(fit_slope([(1, 0.12), (4, 0.21)]), 4)    # 계획서 11장 확장 방향 ④ 예시
    0.03

    세 번 이상이면 모든 점에 가장 가까운 직선의 기울기를 쓴다(최소제곱).
    기울기 공식은 평균을 써서 다음과 같다.

        기울기 = Σ(t - t평균)(A - A평균) / Σ(t - t평균)²
    """
    if len(points) < 2:
        return 0.0
    t = np.array([p[0] for p in points], dtype=np.float64)
    a = np.array([p[1] for p in points], dtype=np.float64)
    if len(points) == 2:
        dt = t[1] - t[0]
        return float((a[1] - a[0]) / dt) if dt else 0.0
    tm, am = t.mean(), a.mean()
    denom = float(((t - tm) ** 2).sum())
    if denom == 0:
        return 0.0
    return float(((t - tm) * (a - am)).sum() / denom)


def load_sessions(paths, weeks: dict[str, float] | None = None) -> list[Visit]:
    """여러 주차의 detections.csv 를 읽어 측정 기록 목록으로 만든다.

    주차 번호는 weeks 로 지정하거나, 지정하지 않으면 파일을 적은 순서대로 1, 2, ...
    """
    visits: list[Visit] = []
    for order, path in enumerate(paths, start=1):
        path = Path(path)
        if path.is_dir():
            path = path / "detections.csv"
        with path.open("r", encoding="utf-8-sig", newline="") as fh:
            rows = list(csv.DictReader(fh))
        for row in rows:
            session = row.get("session") or path.parent.name
            week = (weeks or {}).get(session)
            if week is None:
                week = (weeks or {}).get(str(order), float(order))
            try:
                lat = float(row["lat"]) if row.get("lat") else None
                lon = float(row["lon"]) if row.get("lon") else None
            except ValueError:
                lat = lon = None
            visits.append(Visit(
                session=session,
                week=float(week),
                area_m2=float(row.get("area_m2") or 0.0),
                lat=lat, lon=lon,
                detection_id=row.get("id", ""),
                crop_png=row.get("crop_png", ""),
            ))
    return visits


def group_spots_at(visits: list[Visit], points, max_m: float = 15.0) -> list[Spot]:
    """미리 정해 둔 지점에 측정을 하나씩 배정한다 (계획서 7장의 방식).

    교문과 버스 정류장 사이 400 m를 20 m 간격 20지점으로 나누어 두면, 주마다
    GPS가 조금씩 어긋나도 같은 지점으로 묶인다. 좌표만으로 묶는 것보다
    훨씬 튼튼해서 여러 주를 비교할 때 좋다.

    points 는 gps.from_csv 로 읽은 Locator 의 fixes (name, lat, lon).
    """
    spots = [Spot(name=(p.name or f"지점 {i + 1}"), lat=p.lat, lon=p.lon)
             for i, p in enumerate(points)]
    leftover: list[Visit] = []

    for v in visits:
        if v.lat is None:
            leftover.append(v)
            continue
        best, best_d = None, max_m
        for spot in spots:
            d = gps.haversine(spot.lat, spot.lon, v.lat, v.lon)
            if d <= best_d:
                best, best_d = spot, d
        if best is None:
            leftover.append(v)
        else:
            best.visits.append(v)

    used = [s for s in spots if s.visits]
    if leftover:
        used += group_spots(leftover, radius_m=2.0)
    return used


def group_spots(visits: list[Visit], radius_m: float = 2.0) -> list[Spot]:
    """좌표가 가까운 측정끼리 같은 지점으로 묶는다.

    radius_m 은 "이만큼 가까우면 같은 포트홀"로 보는 거리다. 포트홀 하나가
    보통 30 cm쯤이므로 2 m면 넉넉하다. 다만 주마다 GPS가 통째로 어긋나면
    같은 포트홀이 다른 지점으로 갈라질 수 있다. 그럴 때는 반지름을 키우는 대신
    group_spots_at 으로 미리 정한 지점에 배정하는 편이 낫다.
    """
    spots: list[Spot] = []
    for v in sorted(visits, key=lambda x: (x.week, -x.area_m2)):
        if v.lat is None or v.lon is None:
            spots.append(Spot(name="", lat=None, lon=None, visits=[v]))
            continue
        target = None
        best = radius_m
        for spot in spots:
            if spot.lat is None:
                continue
            d = gps.haversine(spot.lat, spot.lon, v.lat, v.lon)
            if d <= best:
                best, target = d, spot
        if target is None:
            spots.append(Spot(name="", lat=v.lat, lon=v.lon, visits=[v]))
        else:
            target.visits.append(v)
            lats = [x.lat for x in target.visits if x.lat is not None]
            lons = [x.lon for x in target.visits if x.lon is not None]
            target.lat, target.lon = float(np.mean(lats)), float(np.mean(lons))

    spots.sort(key=lambda s: max((v.area_m2 for v in s.visits), default=0.0), reverse=True)
    for i, spot in enumerate(spots, start=1):
        spot.name = f"지점 {i}"
    return spots


def classify_spots(spots: list[Spot], priority_area: float = 0.10,
                   priority_slope: float = 0.02) -> list[Spot]:
    """판정 규칙으로 우선 신고 대상을 가린다."""
    for spot in spots:
        series = spot.series()
        spot.slope = fit_slope(series)
        spot.latest_area = series[-1][1] if series else 0.0
        spot.max_area = max((a for _, a in series), default=0.0)

        reasons = []
        if spot.latest_area >= priority_area:
            reasons.append(f"넓이 {spot.latest_area:.3f}㎡ ≥ {priority_area}㎡")
        if spot.slope >= priority_slope:
            reasons.append(f"주당 증가량 {spot.slope:+.3f}㎡/주 ≥ {priority_slope}㎡/주")

        if reasons:
            spot.risk = "우선신고"
        elif spot.latest_area >= priority_area * 0.3:
            spot.risk = "주의"
        else:
            spot.risk = "기록"
        spot.reason = ", ".join(reasons) or f"넓이 {spot.latest_area:.3f}㎡"
    return spots


def write_tracking_csv(path: str | Path, spots: list[Spot]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    weeks = sorted({v.week for s in spots for v in s.visits})
    fields = (["지점", "위도", "경도", "측정 횟수"]
              + [f"{w:g}주 넓이(㎡)" for w in weeks]
              + ["최근 넓이(㎡)", "최대 넓이(㎡)", "기울기(㎡/주)", "위험도", "판정 근거"])
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for spot in spots:
            series = dict(spot.series())
            row = {
                "지점": spot.name,
                "위도": f"{spot.lat:.6f}" if spot.lat is not None else "",
                "경도": f"{spot.lon:.6f}" if spot.lon is not None else "",
                "측정 횟수": len(series),
                "최근 넓이(㎡)": round(spot.latest_area, 4),
                "최대 넓이(㎡)": round(spot.max_area, 4),
                "기울기(㎡/주)": round(spot.slope, 4),
                "위험도": spot.risk,
                "판정 근거": spot.reason,
            }
            for w in weeks:
                row[f"{w:g}주 넓이(㎡)"] = round(series[w], 4) if w in series else ""
            writer.writerow(row)
    return path


def _sparkline(series: list[tuple[float, float]], slope: float,
               width: int = 180, height: int = 52, y_max: float | None = None) -> str:
    """주별 넓이 변화를 작은 그래프로 그린다(그림 11 모양)."""
    if not series:
        return ""
    xs = [p[0] for p in series]
    ys = [p[1] for p in series]
    x_lo, x_hi = min(xs), max(xs)
    y_hi = y_max if y_max else max(max(ys), 0.02)
    pad = 6

    def px(t):
        if x_hi == x_lo:
            return width / 2
        return pad + (t - x_lo) / (x_hi - x_lo) * (width - 2 * pad)

    def py(a):
        return height - pad - (a / y_hi) * (height - 2 * pad)

    pts = " ".join(f"{px(t):.1f},{py(a):.1f}" for t, a in series)
    color = "#d62828" if slope >= 0.02 else "#3a6ea5"
    dots = "".join(f'<circle cx="{px(t):.1f}" cy="{py(a):.1f}" r="2.6" fill="{color}"/>'
                   for t, a in series)
    base = py(0.10)
    guide = (f'<line x1="{pad}" y1="{base:.1f}" x2="{width - pad}" y2="{base:.1f}" '
             f'stroke="#d62828" stroke-dasharray="3 3" stroke-width="1" opacity="0.5"/>'
             if 0.10 <= y_hi else "")
    return (f'<svg width="{width}" height="{height}" viewBox="0 0 {width} {height}" '
            f'role="img" aria-label="주별 손상 넓이">'
            f'<rect width="{width}" height="{height}" fill="#fafaf8" rx="6"/>'
            f'{guide}'
            f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="2" '
            f'stroke-linejoin="round"/>{dots}</svg>')


def write_tracking_html(path: str | Path, spots: list[Spot], title: str = "") -> Path:
    """지점별 진행 상황을 지도와 작은 그래프로 보여 주는 html."""
    path = Path(path)
    title = title or "통학로 노면 손상 진행 추적"
    weeks = sorted({v.week for s in spots for v in s.visits})
    y_max = max((s.max_area for s in spots), default=0.1) * 1.15

    rows = []
    for spot in spots:
        series = spot.series()
        by_week = {w: a for w, a in series}
        cells = "".join(
            f'<td>{by_week[w]:.3f}</td>' if w in by_week else "<td>-</td>" for w in weeks)
        color = report.RISK_COLORS.get(spot.risk, "#888")
        rows.append(
            f'<tr data-name="{html.escape(spot.name)}">'
            f'<td>{html.escape(spot.name)}</td>'
            f'<td><span class="pill" style="background:{color}">{html.escape(spot.risk)}</span></td>'
            f"{cells}"
            f'<td><b>{spot.slope:+.3f}</b></td>'
            f'<td>{_sparkline(series, spot.slope, y_max=y_max)}</td>'
            f'<td style="white-space:normal">{html.escape(spot.reason)}</td>'
            "</tr>")

    header = "".join(f"<th>{w:g}주</th>" for w in weeks)
    located = [s for s in spots if s.lat is not None]

    parts = [
        "<title>" + html.escape(title) + "</title>",
        f'<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css">',
        "<style>" + report._PAGE_CSS + """
        svg { display: block; }
        td b { font-variant-numeric: tabular-nums; }
        </style>""",
        '<div class="wrap">',
        "<h1>" + html.escape(title) + "</h1>",
        '<div class="sub">같은 지점을 매주 찍어 넓이 A를 주차 t의 함수로 보았다. '
        '두 측정점을 잇는 직선의 기울기가 일주일에 늘어난 넓이다.<br>'
        '판정 규칙: 넓이가 0.1㎡ 이상이거나 주당 증가량이 0.02㎡ 이상이면 우선 신고 대상.</div>',
        '<div class="cards">',
        f'<div class="card"><div class="n">{len(spots)}</div><div class="l">추적한 지점</div></div>',
        f'<div class="card"><div class="n">{sum(1 for s in spots if s.risk == "우선신고")}</div>'
        f'<div class="l">우선 신고 대상</div></div>',
        f'<div class="card"><div class="n">{len(weeks)}</div><div class="l">측정한 주차</div></div>',
        f'<div class="card"><div class="n">'
        f'{max((s.slope for s in spots), default=0.0):+.3f}</div>'
        f'<div class="l">가장 빠른 증가 (㎡/주)</div></div>',
        "</div>",
    ]
    if located:
        parts.append('<div id="map"></div>')
        parts.append('<div class="legend">표식 크기는 최근 넓이, 색은 위험도다.</div>')

    parts.append("<h2>지점별 기록</h2>")
    parts.append('<div class="tablebox"><table><thead><tr><th>지점</th><th>위험도</th>'
                 + header + "<th>기울기<br>(㎡/주)</th><th>변화</th><th>판정 근거</th>"
                 "</tr></thead><tbody>" + "".join(rows) + "</tbody></table></div>")
    parts.append('<div class="note">프로그램이 만든 참고 자료다. 보수 여부는 담당 기관이 '
                 '판단하며 신고는 공식 창구로만 한다.</div>')
    parts.append("</div>")

    if located:
        data = [{"name": s.name, "lat": s.lat, "lon": s.lon, "risk": s.risk,
                 "color": report.RISK_COLORS.get(s.risk, "#888"),
                 "area": round(s.latest_area, 4), "slope": round(s.slope, 4),
                 "reason": s.reason,
                 "n": len(s.visits)} for s in located]
        parts.append('<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>')
        parts.append("<script>var SPOTS = " + json.dumps(data, ensure_ascii=False) + ";")
        parts.append(_TRACK_JS + "</script>")

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(parts), encoding="utf-8")
    return path


_TRACK_JS = """
var map = L.map('map');
L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png',
  {maxZoom: 20, attribution: '&copy; OpenStreetMap'}).addTo(map);

var byName = {};
SPOTS.forEach(function (s) {
  var marker = L.circleMarker([s.lat, s.lon], {
    radius: Math.max(8, Math.min(24, 8 + Math.sqrt(s.area) * 40)),
    color: '#fff', weight: 2, fillColor: s.color, fillOpacity: 0.85
  }).addTo(map);
  marker.bindPopup('<div class="pop"><b>' + s.name + '</b> · ' + s.risk +
    '<br>최근 넓이 ' + s.area.toFixed(3) + ' ㎡' +
    '<br>기울기 ' + (s.slope >= 0 ? '+' : '') + s.slope.toFixed(3) + ' ㎡/주' +
    '<br>측정 ' + s.n + '회<br>' + s.reason + '</div>');
  byName[s.name] = marker;
});

var pts = SPOTS.map(function (s) { return [s.lat, s.lon]; });
if (pts.length === 1) { map.setView(pts[0], 18); }
else { map.fitBounds(L.latLngBounds(pts).pad(0.3)); }

document.querySelectorAll('tbody tr').forEach(function (row) {
  row.addEventListener('click', function () {
    var m = byName[row.dataset.name];
    if (m) { map.setView(m.getLatLng(), 19); m.openPopup(); }
  });
});
"""
