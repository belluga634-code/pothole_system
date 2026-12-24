"""5-5. 손상 넓이 재기 - 집합의 원소의 개수와 직선의 방정식.

구간의 실제 넓이 S는 줄자로 한 번 재 두면 된다. 손상 칸의 비율 r에 S를 곱하면
손상의 실제 넓이를 어림할 수 있다. 그런데 원근 때문에 멀리 있는 칸 하나는
가까운 칸보다 더 넓은 땅을 나타낸다. 5-4에서 구한 두 직선으로 행마다 구간의
칸 수를 구하면, 행마다 칸 하나의 실제 폭을 계산해 이 차이를 보정할 수 있다.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .region import RoadRegion


def count_in(mask: np.ndarray) -> int:
    """집합의 원소의 개수 n(X). 1인 칸이 몇 개인지 센다."""
    return int(np.count_nonzero(mask))


def intersect(Z: np.ndarray, M: np.ndarray) -> np.ndarray:
    """교집합 Z ∩ M. 구간 안에서 잡힌 손상 후보만 남는다.

    구간 밖에서 잡힌 그림자 경계는 이 단계에서 자연스럽게 걸러진다.
    """
    return (Z.astype(bool) & M.astype(bool)).astype(np.uint8)


def damage_ratio(Z: np.ndarray, M: np.ndarray) -> float:
    """손상 비율 r = n(Z ∩ M) / n(Z)."""
    n_z = count_in(Z)
    if n_z == 0:
        return 0.0
    return count_in(intersect(Z, M)) / n_z


def row_cell_area_simple(region: RoadRegion, height: int, real_width_m: float) -> np.ndarray:
    """행마다 칸 하나의 넓이(정규화 전). (그 행 칸 하나의 실제 폭)^2.

    계획서 5-5의 계산을 그대로 따른다.

        y행의 구간 폭(칸 수) = (오른쪽 변의 x) - (왼쪽 변의 x)
        y행 칸 하나의 실제 폭 = (구간의 실제 폭) / (그 행의 칸 수)

    칸은 땅 위에서 정사각형이라고 보아 넓이를 (폭)^2 으로 둔다. 그러면 멀리
    있는 행의 칸이 가까운 행보다 넓다는 성질이 그대로 반영된다.

    >>> from .region import RoadRegion
    >>> R = RoadRegion.from_vertices([(1, 1), (9, 1), (7, 6), (3, 6)])
    >>> w = np.sqrt(row_cell_area_simple(R, 8, 2.0))
    >>> round(float(w[1]), 3), round(float(w[6]), 3)   # 계획서: y=1이면 0.25m, y=6이면 0.5m
    (0.25, 0.5)
    """
    spans = region.row_spans(height)
    cell_width = np.where(spans > 0, real_width_m / np.maximum(spans, 1e-9), 0.0)
    return cell_width ** 2


def normalize_cell_area(raw_row_area: np.ndarray, Z: np.ndarray,
                        real_width_m: float, real_length_m: float) -> np.ndarray:
    """행별 칸 넓이를 "구간 전체 합 = S"가 되도록 맞춘다."""
    S = real_width_m * real_length_m
    total = float((raw_row_area[:, None] * Z.astype(bool)).sum())
    if total <= 0:
        return np.zeros_like(raw_row_area)
    return raw_row_area * (S / total)


def cell_area_table(region: RoadRegion, height: int, Z: np.ndarray,
                    real_width_m: float, real_length_m: float,
                    method: str = "auto") -> tuple[np.ndarray, str]:
    """행마다 칸 하나의 넓이(㎡)를 구한다. (넓이 배열, 쓴 방법 이름)

    method
        "row"        계획서 5-5 그대로. 칸을 정사각형으로 보고 (폭)^2 을 쓴 뒤
                     구간 전체 합이 S가 되도록 맞춘다.
        "vanishing"  소실점으로 세로 길이까지 따로 구한다(11장 확장 방향 ③).
        "auto"       소실점이 있으면 "vanishing", 없으면 "row".
    """
    if method in ("auto", "vanishing"):
        persp = region.perspective(height, real_width_m, real_length_m)
        if persp is not None:
            return persp.cell_area_m2, "vanishing"
        if method == "vanishing":
            raise ValueError("두 변이 나란해서 소실점이 없다. method='row' 를 써야 한다.")

    raw = row_cell_area_simple(region, height, real_width_m)
    return normalize_cell_area(raw, Z, real_width_m, real_length_m), "row"


@dataclass
class AreaResult:
    """넓이 측정 결과. 계획서 실험 2는 이 세 값을 줄자로 잰 값과 비교한다."""

    n_zone: int                    # n(Z)
    n_damage: int                  # n(Z ∩ M)
    ratio: float                   # r
    region_area_m2: float          # S (줄자로 잰 값)
    simple_area_m2: float          # 단순 어림  r x S
    row_area_m2: float             # 5-5 행별 폭 보정 (칸을 정사각형으로 봄)
    corrected_area_m2: float       # 소실점까지 쓴 보정 (쓸 수 없으면 row와 같다)
    method: str = "row"
    cell_area_by_row: np.ndarray = field(default=None, repr=False)
    row_table: list[dict] = field(default_factory=list, repr=False)

    def summary(self) -> str:
        return (f"n(Z)={self.n_zone}  n(Z∩M)={self.n_damage}  r={self.ratio:.4f}  "
                f"단순={self.simple_area_m2:.3f}㎡  "
                f"5-5={self.row_area_m2:.3f}㎡  "
                f"소실점={self.corrected_area_m2:.3f}㎡")


def measure(Z: np.ndarray, M: np.ndarray, region: RoadRegion,
            real_width_m: float, real_length_m: float) -> AreaResult:
    """손상 넓이를 세 가지 방법으로 구한다(실험 2용).

    Z  구간 안 칸 전체 (RoadRegion.mask)
    M  손상 후보 칸 전체 (matrixops.damage_mask)
    """
    height = Z.shape[0]
    ZM = intersect(Z, M)

    n_z = count_in(Z)
    n_zm = count_in(ZM)
    r = (n_zm / n_z) if n_z else 0.0
    S = real_width_m * real_length_m

    row_cells = normalize_cell_area(
        row_cell_area_simple(region, height, real_width_m), Z, real_width_m, real_length_m)
    best_cells, method = cell_area_table(region, height, Z, real_width_m,
                                         real_length_m, "auto")

    damage_by_row = ZM.sum(axis=1)
    zone_by_row = Z.sum(axis=1)

    rows = []
    for i in range(height):
        if zone_by_row[i] == 0:
            continue
        rows.append({
            "row": i,
            "span_cells": float(region.row_span(float(i))),
            "cell_width_m": float(real_width_m / region.row_span(float(i))),
            "cell_area_row_m2": float(row_cells[i]),
            "cell_area_m2": float(best_cells[i]),
            "zone_cells": int(zone_by_row[i]),
            "damage_cells": int(damage_by_row[i]),
            "damage_area_m2": float(damage_by_row[i] * best_cells[i]),
        })

    return AreaResult(
        n_zone=n_z,
        n_damage=n_zm,
        ratio=r,
        region_area_m2=S,
        simple_area_m2=r * S,
        row_area_m2=float((damage_by_row * row_cells).sum()),
        corrected_area_m2=float((damage_by_row * best_cells).sum()),
        method=method,
        cell_area_by_row=best_cells,
        row_table=rows,
    )


def cells_area(cells_by_row: dict[int, int], cell_area: np.ndarray) -> float:
    """손상 하나(덩어리)의 넓이. 행마다 (칸 수 x 그 행 칸 하나의 넓이)를 더한다."""
    return float(sum(n * cell_area[i] for i, n in cells_by_row.items() if i < len(cell_area)))
