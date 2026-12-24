"""5-4. 보행 구간 판정 - 직선의 방정식과 부등식의 영역.

보행로를 비스듬히 찍으면 직사각형 구간이 사진에서 사다리꼴로 보인다.
네 꼭짓점을 읽고 각 변을 직선의 방정식으로 구한 뒤 부등식 네 개를 연립하면
구간이 정확히 정해진다. 이 탐구에서 수학이 가장 결정적으로 쓰이는 부분이다.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

import numpy as np


def line_through(p: tuple[float, float], q: tuple[float, float]) -> tuple[float, float, float]:
    """두 점을 지나는 직선 ax + by + c = 0 의 계수 (a, b, c).

    기울기를 쓰지 않으므로 세로 직선(x = 상수)도 그대로 다룰 수 있다.

    >>> line_through((1, 1), (3, 6))        # 계획서 5-4 왼쪽 변
    (5.0, -2.0, -3.0)
    >>> line_through((9, 1), (7, 6))        # 계획서 5-4 오른쪽 변
    (5.0, 2.0, -47.0)
    """
    (x1, y1), (x2, y2) = p, q
    a = float(y2 - y1)
    b = float(x1 - x2)
    c = -(a * x1 + b * y1)
    if a == 0.0 and b == 0.0:
        raise ValueError(f"두 점이 같아서 직선을 정할 수 없다: {p}, {q}")
    return a, b, c


def order_vertices(points) -> list[tuple[float, float]]:
    """네 꼭짓점을 사다리꼴 둘레를 따라가는 순서로 정렬한다.

    사용자가 꼭짓점을 어떤 순서로 적어도 같은 구간이 나오게 하려고,
    무게중심에서 본 각도 순으로 늘어놓는다.
    """
    pts = [(float(x), float(y)) for x, y in points]
    cx = sum(p[0] for p in pts) / len(pts)
    cy = sum(p[1] for p in pts) / len(pts)
    return sorted(pts, key=lambda p: np.arctan2(p[1] - cy, p[0] - cx))


def _pretty(coef: tuple[float, float, float]) -> str:
    """부등식을 보고서에 적을 수 있게 정수 계수로 정리해 문자열로 만든다."""
    a, b, c = coef
    fmt = None
    try:
        fr = [Fraction(v).limit_denominator(20) for v in (a, b, c)]
        lcm = 1
        for f in fr:
            lcm = lcm * f.denominator // int(np.gcd(lcm, f.denominator))
        ints = [int(f * lcm) for f in fr]
        g = 0
        for v in ints:
            g = int(np.gcd(g, abs(v)))
        if g > 1:
            ints = [v // g for v in ints]
        if max(abs(v) for v in ints) <= 2000:      # 정수가 너무 커지면 읽기 어렵다
            a, b, c = ints
            fmt = lambda v: str(int(v))
    except (ValueError, ZeroDivisionError, OverflowError):
        pass

    if fmt is None:
        # 꼭짓점이 딱 떨어지지 않을 때는 x의 계수가 1이 되게 맞춰 소수로 적는다.
        scale = max(abs(a), abs(b))
        if scale > 0:
            a, b, c = a / scale, b / scale, c / scale
        fmt = lambda v: f"{v:.3f}"

    out = f"{fmt(a)}x"
    out += f" {'+' if b >= 0 else '-'} {fmt(abs(b))}y"
    out += f" {'+' if c >= 0 else '-'} {fmt(abs(c))}"
    return out + " >= 0"


@dataclass
class Perspective:
    """사다리꼴의 두 변이 만나는 점(소실점)으로 알아낸 원근 정보.

    계획서 11장 확장 방향 ③ "행마다 칸 폭을 보정하는 5-5의 방법을 원근 변환
    전체로 넓혀 사진 한 장으로 더 정확한 넓이를 구한다"를 실제로 해 본 것이다.
    """

    horizon_row: float          # 두 변이 만나는 행 (지평선)
    scale: float                # 거리 = scale / (행 - 지평선 행)
    near_m: float               # 구간의 가까운 끝까지의 거리
    far_m: float                # 먼 끝까지의 거리
    forward_m: np.ndarray       # 행마다 "카메라에서 몇 m 앞인지"
    row_depth_m: np.ndarray     # 행마다 "한 행이 땅에서 몇 m인지"
    cell_width_m: np.ndarray    # 행마다 "칸 하나의 폭" (계획서 5-5 그대로)
    cell_area_m2: np.ndarray    # 행마다 "칸 하나의 넓이" = 폭 x 길이

    def describe(self) -> str:
        return (f"소실점 {self.horizon_row:.1f}행 · 구간은 {self.near_m:.2f} m 앞에서 "
                f"{self.far_m:.2f} m 앞까지 · 칸 하나의 넓이가 "
                f"{self.cell_area_m2[self.cell_area_m2 > 0].min() * 1e4:.2f}~"
                f"{self.cell_area_m2.max() * 1e4:.2f} ㎠")


@dataclass
class RoadRegion:
    """부등식 네 개로 정해지는 보행 구간.

    lines 의 각 원소 (a, b, c)는 "ax + by + c >= 0 이면 구간 안쪽"이 되도록
    부호를 맞춰 둔 것이다. 그래서 판정은 네 식이 모두 0 이상인지만 보면 된다.
    """

    vertices: list[tuple[float, float]]
    lines: list[tuple[float, float, float]]

    @classmethod
    def from_vertices(cls, points) -> "RoadRegion":
        """네 꼭짓점 (x, y) = (열, 행) 으로 구간을 만든다."""
        verts = order_vertices(points)
        if len(verts) != 4:
            raise ValueError(f"꼭짓점은 네 개여야 한다: {len(verts)}개 받음")

        cx = sum(p[0] for p in verts) / 4.0
        cy = sum(p[1] for p in verts) / 4.0

        lines = []
        for i in range(4):
            a, b, c = line_through(verts[i], verts[(i + 1) % 4])
            if a * cx + b * cy + c < 0:      # 무게중심이 음수면 부호를 뒤집는다
                a, b, c = -a, -b, -c
            lines.append((a, b, c))
        return cls(vertices=verts, lines=lines)

    @classmethod
    def from_normalized(cls, points, width: int, height: int) -> "RoadRegion":
        """0~1로 적은 꼭짓점을 실제 칸 좌표로 바꿔 구간을 만든다.

        0~1로 적어 두면 분석 격자 크기(width x height)를 바꿔도 설정을
        그대로 쓸 수 있다.
        """
        scaled = [(u * (width - 1), v * (height - 1)) for u, v in points]
        return cls.from_vertices(scaled)

    # --- 판정 ---------------------------------------------------------------

    def contains(self, x: float, y: float) -> bool:
        """점 (x, y)가 구간 안인지 네 부등식으로 판정한다.

        >>> R = RoadRegion.from_vertices([(1, 1), (9, 1), (7, 6), (3, 6)])
        >>> R.contains(5, 3), R.contains(8.5, 4)      # 계획서 5-4 판정 예시
        (True, False)
        """
        return all(a * x + b * y + c >= 0 for a, b, c in self.lines)

    def mask(self, height: int, width: int) -> np.ndarray:
        """구간 안 칸 전체를 나타내는 집합 Z (1이면 구간 안).

        계획서 5-4처럼 칸의 격자점 좌표 (j, i)를 그대로 부등식에 넣는다.
        """
        xs = np.arange(width, dtype=np.float64)[None, :]
        ys = np.arange(height, dtype=np.float64)[:, None]
        inside = np.ones((height, width), dtype=bool)
        for a, b, c in self.lines:
            inside &= (a * xs + b * ys + c) >= 0
        return inside.astype(np.uint8)

    # --- 행마다의 폭 (5-5에서 원근 보정에 쓴다) -----------------------------

    def row_bounds(self, y: float) -> tuple[float, float] | None:
        """y행에서 구간이 차지하는 열의 범위 (왼쪽 x, 오른쪽 x).

        가로 변(a = 0)은 그 행이 구간 높이 안에 있는지만 판정하고,
        세로로 기울어진 두 변이 x의 아래끝과 위끝을 정한다.

        >>> R = RoadRegion.from_vertices([(1, 1), (9, 1), (7, 6), (3, 6)])
        >>> R.row_bounds(1)                       # 폭 (44 - 4y)/5 = 8
        (1.0, 9.0)
        >>> R.row_bounds(6)                       # 폭 (44 - 24)/5 = 4
        (3.0, 7.0)
        """
        lo, hi = -np.inf, np.inf
        for a, b, c in self.lines:
            if abs(a) < 1e-12:                   # 가로 변: y만으로 결정
                if b * y + c < 0:
                    return None                  # 이 행은 구간 밖
                continue
            x_on_line = -(b * y + c) / a
            if a > 0:
                lo = max(lo, x_on_line)          # 왼쪽 경계
            else:
                hi = min(hi, x_on_line)          # 오른쪽 경계
        if not np.isfinite(lo) or not np.isfinite(hi) or hi < lo:
            return None
        return float(lo), float(hi)

    def row_span(self, y: float) -> float:
        """y행에서 구간의 폭을 칸 수로 돌려준다. 구간 밖이면 0."""
        bounds = self.row_bounds(y)
        return 0.0 if bounds is None else bounds[1] - bounds[0]

    def row_spans(self, height: int) -> np.ndarray:
        """모든 행의 폭(칸 수)을 한 번에."""
        return np.array([self.row_span(float(i)) for i in range(height)])

    def row_center(self, y: float) -> float | None:
        """y행에서 구간의 한가운데 열."""
        bounds = self.row_bounds(y)
        return None if bounds is None else (bounds[0] + bounds[1]) / 2.0

    def lateral_m(self, y: float, x: float, real_width_m: float) -> float:
        """구간 안의 점 (x, y)가 길 한가운데에서 좌우로 몇 m 떨어져 있는지.

        그 행의 폭(칸 수)에 대한 비율로 구하므로 원근이 자동으로 보정된다.
        오른쪽이 양수다.
        """
        bounds = self.row_bounds(y)
        if bounds is None or bounds[1] - bounds[0] <= 0:
            return 0.0
        center = (bounds[0] + bounds[1]) / 2.0
        return (x - center) / (bounds[1] - bounds[0]) * real_width_m

    def vanishing_point(self) -> tuple[float, float] | None:
        """비스듬한 두 변이 만나는 점(소실점). 두 직선의 방정식을 연립해 구한다.

        나란한 두 줄이 사진에서는 한 점으로 모여 보인다. 그 점이 소실점이고,
        그 행이 곧 지평선이다. 연립방정식을 풀면 바로 나온다.

        >>> R = RoadRegion.from_vertices([(1, 1), (9, 1), (7, 6), (3, 6)])
        >>> x, y = R.vanishing_point()        # 5x-2y-3=0 과 5x+2y-47=0 의 교점
        >>> round(x, 3), round(y, 3)
        (5.0, 11.0)
        """
        sides = [line for line in self.lines if abs(line[0]) > 1e-9]
        if len(sides) != 2:
            return None
        (a1, b1, c1), (a2, b2, c2) = sides
        det = a1 * b2 - a2 * b1
        if abs(det) < 1e-9:
            return None                  # 두 변이 나란하다 = 바로 위에서 내려찍은 사진
        x = (b1 * c2 - b2 * c1) / det
        y = (c1 * a2 - c2 * a1) / det
        return x, y

    def perspective(self, height: int, real_width_m: float,
                    real_length_m: float) -> Perspective | None:
        """소실점으로 행마다의 거리와 칸 하나의 넓이를 구한다.

        나란한 두 줄이 소실점으로 모이는 모양에서, 사진의 행 r과 실제 거리 d는

            d = scale / (r - 지평선 행)

        꼴로 이어진다는 것이 나온다(멀수록 지평선에 가까워진다). 미지수는
        scale 하나뿐이므로, 줄자로 잰 구간 길이 L 하나만 있으면 정해진다.

            d(먼 끝) - d(가까운 끝) = L

        이렇게 하면 "구간의 가까운 끝이 나에게서 몇 m 앞인지"까지 저절로 나와서,
        사진에 찍힌 포트홀이 실제로 어디 있는지 지도에 찍을 수 있다.

        한 행이 땅에서 차지하는 길이는 거리 d가 행에 따라 변하는 정도이고,

            한 행의 길이 = scale / (r - 지평선 행)^2

        칸 하나의 넓이는 (그 행 칸 하나의 폭) x (그 행의 길이)다.
        5-5는 칸이 정사각형이라고 보아 폭의 제곱을 썼는데, 실제로는 세로가
        가로보다 더 빨리 늘어난다. 그 차이를 여기서 바로잡는다.

        바로 위에서 내려찍어 두 변이 나란하면 소실점이 없으므로 None을 돌려준다
        (그때는 원근이 없으니 5-5의 방법이 그대로 맞다).
        """
        vp = self.vanishing_point()
        if vp is None:
            return None
        horizon = vp[1]

        rows_in = [v[1] for v in self.vertices]
        r_near, r_far = max(rows_in), min(rows_in)       # 사진 아래쪽이 가까운 쪽
        if not (horizon < r_far < r_near):
            return None                                   # 지평선이 구간 위에 있어야 한다

        inv_far = 1.0 / (r_far - horizon)
        inv_near = 1.0 / (r_near - horizon)
        if inv_far - inv_near <= 1e-12:
            return None
        scale = real_length_m / (inv_far - inv_near)

        rows = np.arange(height, dtype=np.float64)
        below = rows - horizon
        with np.errstate(divide="ignore", invalid="ignore"):
            forward = np.where(below > 1e-6, scale / np.maximum(below, 1e-9), 0.0)
            depth = np.where(below > 1e-6, scale / np.maximum(below, 1e-9) ** 2, 0.0)

        spans = self.row_spans(height)
        inside = spans > 0
        width = np.where(inside, real_width_m / np.maximum(spans, 1e-9), 0.0)

        forward = np.where(inside, forward, 0.0)
        depth = np.where(inside, depth, 0.0)
        return Perspective(
            horizon_row=float(horizon), scale=float(scale),
            near_m=float(scale * inv_near), far_m=float(scale * inv_far),
            forward_m=forward, row_depth_m=depth,
            cell_width_m=width, cell_area_m2=width * depth)

    def row_forward_m(self, height: int, real_length_m: float) -> np.ndarray:
        """행마다 "구간의 가까운 끝에서 몇 m 앞인지"를 구한다.

        5-5와 같은 생각이다. 행의 폭(칸 수)이 좁을수록 그 행의 칸 하나가
        나타내는 땅이 넓으므로, 세로 방향으로도 같은 비율만큼 넓다고 본다.
        그 값을 가까운 행부터 차례로 더해 가면 각 행까지의 거리가 나온다.
        전부 더한 값이 줄자로 잰 구간 길이와 같아지도록 맞춰 둔다.

        이 값이 있으면 "사진 어느 행에 찍힌 손상이 나에게서 몇 m 앞인지"를
        알 수 있고, 그래야 카메라 위치가 아니라 포트홀 위치를 지도에 찍을 수 있다.
        """
        spans = self.row_spans(height)
        inside = spans > 0
        depth = np.where(inside, 1.0 / np.maximum(spans, 1e-9), 0.0)

        forward = np.zeros(height, dtype=np.float64)
        running = 0.0
        for i in range(height - 1, -1, -1):        # 아래(가까운 쪽)부터 위로
            if not inside[i]:
                continue
            forward[i] = running
            running += depth[i]

        if running > 0:
            forward *= real_length_m / running
        return forward

    # --- 보고서용 ----------------------------------------------------------

    def describe(self) -> list[str]:
        """네 부등식을 사람이 읽을 수 있는 문자열로.

        >>> R = RoadRegion.from_vertices([(1, 1), (9, 1), (7, 6), (3, 6)])
        >>> for s in R.describe(): print(s)
        0x + 1y - 1 >= 0
        -5x - 2y + 47 >= 0
        0x - 1y + 6 >= 0
        5x - 2y - 3 >= 0

        계획서 5-4의 네 식(y >= 1, y <= 6, 5x - 2y - 3 >= 0, 5x + 2y - 47 <= 0)과
        같은 식이다. 모두 ">= 0" 꼴로 부호를 맞춰 두어서 판정이 한 가지로 끝난다.
        """
        return [_pretty(coef) for coef in self.lines]

    def to_normalized(self, width: int, height: int) -> list[list[float]]:
        """꼭짓점을 0~1 좌표로 되돌린다(설정 파일에 저장할 때)."""
        return [[x / (width - 1), y / (height - 1)] for x, y in self.vertices]
