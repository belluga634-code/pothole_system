"""증거 사진과 노면 손상 지도를 만든다.

사진 저장은 PNG 규격을 직접 써서 만든다(표준 라이브러리 zlib만 쓴다).
지도는 Leaflet과 OpenStreetMap 타일을 쓰는 html 파일 하나로 만들고, 사진은
그 안에 직접 박아 넣는다. 그래서 html 파일만 열어도 사진이 함께 보인다.

중요: 여기서 저장하는 사진은 모두 분석 격자(기본 가로 200칸)에서 만든 것이다.
원본 영상 프레임은 저장하지 않는다. 계획서 9장의 "사람 얼굴이나 번호판이
식별되지 않는 낮은 해상도로만 저장한다"를 지키기 위한 것이다.
"""

from __future__ import annotations

import base64
import csv as csvmod
import html
import json
import struct
import zlib
from pathlib import Path

import numpy as np

# 위험도 색. 앞의 셋은 넓이 기준(계획서 7장), "물고임"은 6-5의 밝은 곳 후보다.
# 물이 고이는 지점은 넓이와 상관없이 우선 신고 대상이라 따로 색을 준다.
RISK_COLORS = {
    "우선신고": "#d62828",
    "주의": "#f77f00",
    "기록": "#fcbf49",
    "물고임": "#1d70b8",
}


# ---------------------------------------------------------------------------
# PNG 저장 (라이브러리 없이)
# ---------------------------------------------------------------------------

def _chunk(kind: bytes, data: bytes) -> bytes:
    return (struct.pack(">I", len(data)) + kind + data
            + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF))


def png_bytes(image: np.ndarray) -> bytes:
    """uint8 배열(높이x너비 또는 높이x너비x3)을 PNG 바이트로 만든다."""
    arr = np.ascontiguousarray(image)
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    if arr.ndim == 2:
        color_type = 0
    elif arr.ndim == 3 and arr.shape[2] == 3:
        color_type = 2
    else:
        raise ValueError(f"PNG로 만들 수 없는 모양: {arr.shape}")

    h, w = arr.shape[:2]
    raw = b"".join(b"\x00" + arr[i].tobytes() for i in range(h))
    header = struct.pack(">IIBBBBB", w, h, 8, color_type, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n"
            + _chunk(b"IHDR", header)
            + _chunk(b"IDAT", zlib.compress(raw, 6))
            + _chunk(b"IEND", b""))


def write_png(path: str | Path, image: np.ndarray) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(png_bytes(image))
    return path


def data_uri(image: np.ndarray) -> str:
    """html 안에 그대로 박아 넣을 수 있는 형태로."""
    return "data:image/png;base64," + base64.b64encode(png_bytes(image)).decode("ascii")


# ---------------------------------------------------------------------------
# 행렬을 볼 수 있는 그림으로
# ---------------------------------------------------------------------------

def matrix_to_rgb(matrix: np.ndarray, vmin: float | None = None,
                  vmax: float | None = None) -> np.ndarray:
    """0~1 밝기 행렬을 흑백 RGB 그림으로."""
    m = np.asarray(matrix, dtype=np.float64)
    lo = float(m.min()) if vmin is None else vmin
    hi = float(m.max()) if vmax is None else vmax
    if hi - lo < 1e-9:
        hi = lo + 1.0
    scaled = np.clip((m - lo) / (hi - lo), 0, 1)
    gray = (scaled * 255).astype(np.uint8)
    return np.dstack([gray, gray, gray])


def heat_to_rgb(matrix: np.ndarray) -> np.ndarray:
    """음수는 파랑, 양수는 빨강으로 칠한다(차이 행렬 D를 볼 때).

    D > 0 인 곳이 "주변보다 어두운 곳"이므로 빨간 곳이 손상 후보다.
    """
    m = np.asarray(matrix, dtype=np.float64)
    scale = max(float(np.abs(m).max()), 1e-9)
    u = np.clip(m / scale, -1, 1)
    r = np.where(u > 0, 255, (255 * (1 + u))).astype(np.uint8)
    g = (255 * (1 - np.abs(u))).astype(np.uint8)
    b = np.where(u < 0, 255, (255 * (1 - u))).astype(np.uint8)
    return np.dstack([r, g, b])


def upscale(image: np.ndarray, factor: int) -> np.ndarray:
    """칸을 그대로 네모로 키운다. 정보가 늘지 않으므로 해상도 제한에 어긋나지 않는다."""
    if factor <= 1:
        return image
    return np.repeat(np.repeat(image, factor, axis=0), factor, axis=1)


def tint(image: np.ndarray, mask: np.ndarray, color, alpha: float = 0.5) -> np.ndarray:
    """mask가 1인 칸을 색으로 덮어 칠한다."""
    out = image.astype(np.float64).copy()
    sel = np.asarray(mask).astype(bool)
    col = np.array(color, dtype=np.float64)
    out[sel] = out[sel] * (1 - alpha) + col * alpha
    return np.clip(out, 0, 255).astype(np.uint8)


def draw_rect(image: np.ndarray, row0: int, col0: int, row1: int, col1: int,
              color=(255, 60, 60), thickness: int = 1) -> np.ndarray:
    """테두리 상자를 그린다. row1, col1은 포함한다."""
    out = image.copy()
    h, w = out.shape[:2]
    r0, c0 = max(0, row0), max(0, col0)
    r1, c1 = min(h - 1, row1), min(w - 1, col1)
    if r1 < r0 or c1 < c0:
        return out
    for t in range(thickness):
        if r0 + t <= r1:
            out[r0 + t, c0:c1 + 1] = color
        if r1 - t >= r0:
            out[r1 - t, c0:c1 + 1] = color
        if c0 + t <= c1:
            out[r0:r1 + 1, c0 + t] = color
        if c1 - t >= c0:
            out[r0:r1 + 1, c1 - t] = color
    return out


def draw_region_outline(image: np.ndarray, region, color=(80, 200, 120)) -> np.ndarray:
    """보행 구간 테두리(사다리꼴)를 그린다."""
    out = image.copy()
    h, w = out.shape[:2]
    verts = region.vertices
    for i in range(len(verts)):
        (x0, y0), (x1, y1) = verts[i], verts[(i + 1) % len(verts)]
        steps = int(max(abs(x1 - x0), abs(y1 - y0)) * 2) + 2
        for s in range(steps + 1):
            u = s / steps
            x = int(round(x0 + (x1 - x0) * u))
            y = int(round(y0 + (y1 - y0) * u))
            if 0 <= y < h and 0 <= x < w:
                out[y, x] = color
    return out


# ---------------------------------------------------------------------------
# 결과 표
# ---------------------------------------------------------------------------

DETECTION_FIELDS = [
    "id", "session", "video", "kind", "frame_index", "time_sec", "timestamp",
    "lat", "lon", "risk", "area_m2", "area_row_m2", "area_simple_m2", "frame_ratio",
    "cells", "z_score", "center_row", "center_col", "forward_m", "lateral_m",
    "incidence_deg", "polarization",
    "row_min", "col_min", "row_max", "col_max",
    "fill", "aspect", "seen_in_frames", "crop_png", "frame_png",
]


def write_detections_csv(path: str | Path, detections: list[dict]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csvmod.DictWriter(fh, fieldnames=DETECTION_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for d in detections:
            writer.writerow(d)
    return path


def write_sweep_csv(path: str | Path, rows: list[dict]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csvmod.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return path


# ---------------------------------------------------------------------------
# 지도 html
# ---------------------------------------------------------------------------

_PAGE_CSS = """
:root { color-scheme: light; }
* { box-sizing: border-box; }
body { margin: 0; font-family: "Malgun Gothic", "맑은 고딕", system-ui, sans-serif;
       background: #f6f5f2; color: #1d1d1f; }
.wrap { max-width: 1180px; margin: 0 auto; padding: 24px 16px 64px; }
h1 { font-size: 24px; margin: 0 0 4px; }
.sub { color: #6b6b6b; font-size: 13px; margin-bottom: 20px; line-height: 1.7; }
.cards { display: flex; flex-wrap: wrap; gap: 10px; margin-bottom: 18px; }
.card { background: #fff; border: 1px solid #e3e1dc; border-radius: 10px;
        padding: 12px 16px; min-width: 130px; }
.card .n { font-size: 22px; font-weight: 700; }
.card .l { font-size: 12px; color: #6b6b6b; margin-top: 2px; }
#map { height: 460px; border-radius: 12px; border: 1px solid #e3e1dc; margin-bottom: 8px; }
.legend { font-size: 12px; color: #4a4a4a; margin-bottom: 24px; }
.legend b { display: inline-block; width: 10px; height: 10px; border-radius: 50%;
            margin: 0 4px 0 12px; }
h2 { font-size: 17px; margin: 28px 0 10px; }
.tablebox { overflow-x: auto; background: #fff; border: 1px solid #e3e1dc; border-radius: 10px; }
table { border-collapse: collapse; width: 100%; font-size: 13px; min-width: 760px; }
th, td { padding: 8px 10px; text-align: left; border-bottom: 1px solid #efedea;
         white-space: nowrap; }
th { background: #fafaf8; font-weight: 600; font-size: 12px; color: #555; }
tbody tr { cursor: pointer; }
tbody tr:hover { background: #fdfbf4; }
.pill { display: inline-block; padding: 2px 8px; border-radius: 99px;
        font-size: 11px; font-weight: 700; color: #fff; }
.gallery { display: grid; grid-template-columns: repeat(auto-fill, minmax(180px, 1fr));
           gap: 14px; }
.shot { background: #fff; border: 1px solid #e3e1dc; border-radius: 10px;
        overflow: hidden; }
.shot img { display: block; width: 100%; image-rendering: pixelated; }
.shot .cap { padding: 8px 10px; font-size: 12px; line-height: 1.6; }
.pop img { image-rendering: pixelated; border-radius: 6px; display: block;
           margin-bottom: 6px; }
.pop { font-size: 12px; line-height: 1.7; font-family: inherit; }
.note { font-size: 12px; color: #6b6b6b; line-height: 1.8; margin-top: 28px;
        border-top: 1px solid #e3e1dc; padding-top: 16px; }
@media (max-width: 520px) { #map { height: 340px; } h1 { font-size: 20px; } }
"""

_LEAFLET_CSS = "https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"
_LEAFLET_JS = "https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"


def _pill(risk: str) -> str:
    color = RISK_COLORS.get(risk, "#888")
    return f'<span class="pill" style="background:{color}">{html.escape(risk)}</span>'


def write_map_html(path: str | Path, title: str, summary_lines: list[str],
                   detections: list[dict], track: list[tuple[float, float]],
                   stats: list[tuple[str, str]], notes: list[str]) -> Path:
    """노면 손상 지도 html을 만든다.

    detections 의 각 항목에는 지도에 쓸 lat, lon 과 보여 줄 crop_uri 가 들어 있다.
    좌표가 하나도 없으면 지도 없이 사진 목록만 만든다.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    located = [d for d in detections if d.get("lat") not in (None, "") and d.get("lon") not in (None, "")]

    parts: list[str] = []
    parts.append("<title>" + html.escape(title) + "</title>")
    parts.append(f'<link rel="stylesheet" href="{_LEAFLET_CSS}">')
    parts.append("<style>" + _PAGE_CSS + "</style>")
    parts.append('<div class="wrap">')
    parts.append("<h1>" + html.escape(title) + "</h1>")
    parts.append('<div class="sub">' + "<br>".join(html.escape(s) for s in summary_lines) + "</div>")

    parts.append('<div class="cards">')
    for value, label in stats:
        parts.append(f'<div class="card"><div class="n">{html.escape(value)}</div>'
                     f'<div class="l">{html.escape(label)}</div></div>')
    parts.append("</div>")

    if located:
        parts.append('<div id="map"></div>')
        parts.append('<div class="legend">위험도: ')
        for risk, color in RISK_COLORS.items():
            parts.append(f'<b style="background:{color}"></b>{html.escape(risk)}')
        parts.append(" &nbsp;·&nbsp; 표식을 누르면 그 지점의 사진과 넓이가 나온다.</div>")
    else:
        parts.append('<div class="legend">좌표가 없어 지도를 만들지 못했다. '
                     'GPX 파일이나 시작·끝 좌표를 함께 주면 지도가 나온다.</div>')

    # 표
    parts.append("<h2>손상 목록</h2>")
    parts.append('<div class="tablebox"><table><thead><tr>'
                 "<th>번호</th><th>위험도</th><th>넓이(㎡)</th><th>칸 수</th>"
                 "<th>영상 시각</th><th>위도</th><th>경도</th>"
                 "<th>입사각</th><th>판정값 z</th>"
                 "</tr></thead><tbody>")
    for d in detections:
        lat = d.get("lat")
        lon = d.get("lon")
        inc = d.get("incidence_deg")
        parts.append(
            f'<tr data-id="{html.escape(str(d["id"]))}">'
            f'<td>{html.escape(str(d["id"]))}</td>'
            f'<td>{_pill(str(d.get("risk", "")))}</td>'
            f'<td>{d.get("area_m2", 0):.3f}</td>'
            f'<td>{d.get("cells", 0)}</td>'
            f'<td>{d.get("time_sec", 0):.1f}초</td>'
            f'<td>{(f"{lat:.6f}" if isinstance(lat, float) else "-")}</td>'
            f'<td>{(f"{lon:.6f}" if isinstance(lon, float) else "-")}</td>'
            f'<td>{(f"{inc:.0f}°" if isinstance(inc, (int, float)) else "-")}</td>'
            f'<td>{d.get("z_score", 0):.3f}</td>'
            "</tr>")
    parts.append("</tbody></table></div>")

    # 사진 목록
    parts.append("<h2>증거 사진</h2>")
    parts.append('<div class="gallery">')
    for d in detections:
        uri = d.get("crop_uri") or d.get("frame_uri") or ""
        cap = (f'{html.escape(str(d["id"]))} · {d.get("area_m2", 0):.3f}㎡ · '
               f'{d.get("time_sec", 0):.1f}초')
        if isinstance(d.get("lat"), float):
            cap += f'<br>{d["lat"]:.6f}, {d["lon"]:.6f}'
        parts.append(f'<div class="shot"><img src="{uri}" alt="손상 {html.escape(str(d["id"]))}">'
                     f'<div class="cap">{cap}</div></div>')
    parts.append("</div>")

    if notes:
        parts.append('<div class="note">' + "<br>".join(html.escape(n) for n in notes) + "</div>")
    parts.append("</div>")

    # 지도 스크립트
    if located:
        markers = [{
            "id": str(d["id"]),
            "lat": d["lat"],
            "lon": d["lon"],
            "risk": str(d.get("risk", "")),
            "color": RISK_COLORS.get(str(d.get("risk", "")), "#888"),
            "kind": str(d.get("kind", "")),
            "area": round(float(d.get("area_m2", 0.0)), 4),
            "cells": int(d.get("cells", 0)),
            "t": round(float(d.get("time_sec", 0.0)), 1),
            "z": round(float(d.get("z_score", 0.0)), 3),
            "inc": float(d.get("incidence_deg") or 0.0),
            "pol": float(d.get("polarization") or 0.0),
            "img": d.get("crop_uri", ""),
            "frame": d.get("frame_uri", ""),
            "stamp": str(d.get("timestamp", "")),
        } for d in located]

        parts.append(f'<script src="{_LEAFLET_JS}"></script>')
        parts.append("<script>")
        parts.append("var MARKERS = " + json.dumps(markers, ensure_ascii=False) + ";")
        parts.append("var TRACK = " + json.dumps([[a, b] for a, b in track]) + ";")
        parts.append(_MAP_JS)
        parts.append("</script>")

    path.write_text("\n".join(parts), encoding="utf-8")
    return path


def _line_chart_svg(series: list[dict], x_label: str, y_label: str,
                    width: int = 620, height: int = 300,
                    x_ticks: list[float] | None = None) -> str:
    """꺾은선·점 그래프를 SVG로 직접 그린다 (바깥 라이브러리 없이).

    series 의 각 항목은 {"name", "color", "points": [(x, y), ...],
    "dash": bool, "dots": bool} 이다.
    """
    pad_l, pad_r, pad_t, pad_b = 52, 16, 34, 40
    xs = [p[0] for s in series for p in s["points"]]
    ys = [p[1] for s in series for p in s["points"]]
    if not xs:
        return ""
    x_lo, x_hi = min(xs), max(xs)
    y_lo, y_hi = min(min(ys), 0.0), max(ys)
    if x_hi == x_lo:
        x_hi = x_lo + 1
    if y_hi == y_lo:
        y_hi = y_lo + 1
    y_hi *= 1.1

    def px(x):
        return pad_l + (x - x_lo) / (x_hi - x_lo) * (width - pad_l - pad_r)

    def py(y):
        return height - pad_b - (y - y_lo) / (y_hi - y_lo) * (height - pad_t - pad_b)

    out = [f'<svg width="100%" viewBox="0 0 {width} {height}" role="img" '
           f'aria-label="{html.escape(y_label)}" style="max-width:{width}px">',
           f'<rect width="{width}" height="{height}" fill="#fff" rx="8"/>']

    for i in range(5):                                   # 가로 눈금
        y = y_lo + (y_hi - y_lo) * i / 4
        out.append(f'<line x1="{pad_l}" y1="{py(y):.1f}" x2="{width - pad_r}" '
                   f'y2="{py(y):.1f}" stroke="#eee"/>')
        out.append(f'<text x="{pad_l - 8}" y="{py(y) + 4:.1f}" font-size="11" '
                   f'fill="#777" text-anchor="end">{y:.2f}</text>')

    for x in (x_ticks or [x_lo + (x_hi - x_lo) * i / 6 for i in range(7)]):
        out.append(f'<text x="{px(x):.1f}" y="{height - pad_b + 16}" font-size="11" '
                   f'fill="#777" text-anchor="middle">{x:g}</text>')

    for s in series:
        pts = " ".join(f"{px(x):.1f},{py(y):.1f}" for x, y in s["points"])
        dash = ' stroke-dasharray="5 4"' if s.get("dash") else ""
        out.append(f'<polyline points="{pts}" fill="none" stroke="{s["color"]}" '
                   f'stroke-width="2"{dash}/>')
        if s.get("dots"):
            for x, y in s["points"]:
                out.append(f'<circle cx="{px(x):.1f}" cy="{py(y):.1f}" r="3.2" '
                           f'fill="{s["color"]}"/>')

    out.append(f'<text x="{width / 2:.0f}" y="{height - 6}" font-size="12" '
               f'fill="#555" text-anchor="middle">{html.escape(x_label)}</text>')
    # 세로 글씨는 한글이 읽기 어려워 세로축 이름도 가로로 왼쪽 위에 적는다
    out.append(f'<text x="8" y="14" font-size="12" fill="#555">'
               f'{html.escape(y_label)}</text>')

    legend_x = max(pad_l + 8, 20 + len(y_label) * 13)
    for s in series:
        out.append(f'<rect x="{legend_x}" y="4" width="10" height="10" '
                   f'fill="{s["color"]}" rx="2"/>')
        out.append(f'<text x="{legend_x + 15}" y="13" font-size="11" '
                   f'fill="#444">{html.escape(s["name"])}</text>')
        legend_x += 24 + len(s["name"]) * 8
    out.append("</svg>")
    return "".join(out)


def write_simple_html(path: str | Path, title: str, intro: list[str],
                      blocks: list[str], notes: list[str] | None = None) -> Path:
    """표와 그래프만 들어가는 간단한 보고서 html (실험 3 · 4 · 5용)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    parts = ["<title>" + html.escape(title) + "</title>",
             "<style>" + _PAGE_CSS + """
             svg { display: block; margin: 8px 0 20px; }
             .box { background:#fff; border:1px solid #e3e1dc; border-radius:10px;
                    padding:14px 16px; margin-bottom:18px; }
             .box h3 { margin:0 0 8px; font-size:15px; }
             </style>""",
             '<div class="wrap">',
             "<h1>" + html.escape(title) + "</h1>",
             '<div class="sub">' + "<br>".join(intro) + "</div>"]
    parts += blocks
    if notes:
        parts.append('<div class="note">' + "<br>".join(html.escape(n) for n in notes)
                     + "</div>")
    parts.append("</div>")
    path.write_text("\n".join(parts), encoding="utf-8")
    return path


def table_html(headers: list[str], rows: list[list[str]], title: str = "") -> str:
    """표 하나를 html 조각으로."""
    out = []
    if title:
        out.append(f"<h2>{html.escape(title)}</h2>")
    out.append('<div class="tablebox"><table><thead><tr>'
               + "".join(f"<th>{html.escape(h)}</th>" for h in headers)
               + "</tr></thead><tbody>")
    for row in rows:
        out.append("<tr>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>")
    out.append("</tbody></table></div>")
    return "".join(out)


_MAP_JS = """
var map = L.map('map');
L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', {
  maxZoom: 20, attribution: '&copy; OpenStreetMap'
}).addTo(map);

if (TRACK.length > 1) {
  L.polyline(TRACK, {color: '#3a6ea5', weight: 3, opacity: 0.65}).addTo(map);
}

var byId = {};
MARKERS.forEach(function (m) {
  var radius = Math.max(7, Math.min(22, 7 + Math.sqrt(m.area) * 40));
  var marker = L.circleMarker([m.lat, m.lon], {
    radius: radius, color: '#fff', weight: 2,
    fillColor: m.color, fillOpacity: 0.85
  }).addTo(map);

  var pop = '<div class="pop">';
  if (m.img) { pop += '<img src="' + m.img + '" width="150">'; }
  pop += '<b>' + m.id + '</b> · ' + m.risk + '<br>';
  pop += '넓이 ' + m.area.toFixed(3) + ' ㎡ (' + m.cells + '칸)<br>';
  pop += '영상 ' + m.t + '초';
  if (m.stamp) { pop += '<br>' + m.stamp; }
  pop += '<br>' + m.lat.toFixed(6) + ', ' + m.lon.toFixed(6);
  if (m.inc) {
    pop += '<br>입사각 ' + m.inc.toFixed(0) + '° · 반사광 편광도 ' + m.pol.toFixed(2);
    if (m.kind === '물고임') {
      pop += '<br><i>' + (m.pol > 0.6
        ? '브루스터 각에 가까워 편광 필터로 지울 수 있다'
        : '브루스터 각에서 멀어 필터로도 다 지워지지 않는다') + '</i>';
    }
  }
  pop += '<br>판정값 z = ' + m.z;
  pop += '<br><a href="https://www.google.com/maps?q=' + m.lat + ',' + m.lon +
         '" target="_blank" rel="noopener">지도에서 이 지점 보기</a>';
  pop += '</div>';
  marker.bindPopup(pop, {maxWidth: 260});
  byId[m.id] = marker;
});

var all = MARKERS.map(function (m) { return [m.lat, m.lon]; }).concat(TRACK);
if (all.length === 1) { map.setView(all[0], 18); }
else { map.fitBounds(L.latLngBounds(all).pad(0.25)); }

document.querySelectorAll('tbody tr').forEach(function (row) {
  row.addEventListener('click', function () {
    var marker = byId[row.dataset.id];
    if (!marker) { return; }
    map.setView(marker.getLatLng(), 19);
    marker.openPopup();
    document.getElementById('map').scrollIntoView({behavior: 'smooth', block: 'center'});
  });
});
"""
