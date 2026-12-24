"""손상 후보 칸들을 "덩어리" 하나하나로 나눈다.

5-3까지 하면 1인 칸이 흩어져 있는 지도 M을 얻는다. 그런데 신고는 "구멍 하나"
단위로 해야 하므로, 붙어 있는 1끼리 묶어 덩어리(연결 성분)로 나눈다.
수학적으로는 집합 Z ∩ M을 서로 겹치지 않는 부분집합으로 쪼개는 일이다
(원소의 개수 n(Z ∩ M)은 각 덩어리 원소 개수의 합이 된다).

바깥 라이브러리를 쓰지 않고 깊이 우선 탐색으로 직접 묶는다.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import numpy as np

# 8방향(위아래 양옆 + 대각선)으로 붙어 있으면 같은 덩어리로 본다.
_NEIGHBORS = [(-1, -1), (-1, 0), (-1, 1),
              (0, -1), (0, 1),
              (1, -1), (1, 0), (1, 1)]


@dataclass
class Blob:
    """손상 후보 덩어리 하나."""

    label: int
    cells: list[tuple[int, int]] = field(repr=False)   # (행, 열) 목록
    n_cells: int = 0
    row_min: int = 0
    row_max: int = 0
    col_min: int = 0
    col_max: int = 0
    center_row: float = 0.0
    center_col: float = 0.0
    cells_by_row: dict[int, int] = field(default_factory=dict, repr=False)

    @property
    def bbox(self) -> tuple[int, int, int, int]:
        """(행 시작, 열 시작, 행 끝, 열 끝). 끝은 포함한다."""
        return self.row_min, self.col_min, self.row_max, self.col_max

    @property
    def width(self) -> int:
        return self.col_max - self.col_min + 1

    @property
    def height(self) -> int:
        return self.row_max - self.row_min + 1

    @property
    def fill(self) -> float:
        """덩어리가 자기 테두리 상자를 얼마나 꽉 채우는지(0~1).

        맨홀 뚜껑처럼 둥글고 꽉 찬 것과 길게 갈라진 균열을 가르는 데 쓴다.
        """
        box = self.width * self.height
        return self.n_cells / box if box else 0.0

    @property
    def aspect(self) -> float:
        """가로세로 비. 1보다 크면 가로로 길다."""
        return self.width / self.height if self.height else 0.0


def find_blobs(mask: np.ndarray, min_cells: int = 12) -> list[Blob]:
    """1인 칸들을 붙어 있는 것끼리 묶어 덩어리 목록으로 돌려준다.

    min_cells 보다 작은 덩어리는 버린다. 한두 칸짜리는 거의 전부
    카메라 잡음이거나 자갈 그림자다.

    >>> m = np.array([[1, 1, 0, 0],
    ...               [1, 1, 0, 1],
    ...               [0, 0, 0, 1]], dtype=np.uint8)
    >>> blobs = find_blobs(m, min_cells=2)
    >>> [b.n_cells for b in blobs]
    [4, 2]
    """
    binary = np.ascontiguousarray(mask.astype(bool))
    h, w = binary.shape
    seen = np.zeros((h, w), dtype=bool)

    blobs: list[Blob] = []
    label = 0

    for i0 in range(h):
        for j0 in range(w):
            if not binary[i0, j0] or seen[i0, j0]:
                continue

            label += 1
            stack = [(i0, j0)]
            seen[i0, j0] = True
            cells: list[tuple[int, int]] = []

            while stack:                          # 깊이 우선 탐색
                i, j = stack.pop()
                cells.append((i, j))
                for di, dj in _NEIGHBORS:
                    ni, nj = i + di, j + dj
                    if 0 <= ni < h and 0 <= nj < w and binary[ni, nj] and not seen[ni, nj]:
                        seen[ni, nj] = True
                        stack.append((ni, nj))

            if len(cells) < min_cells:
                continue

            rows = [c[0] for c in cells]
            cols = [c[1] for c in cells]
            blobs.append(Blob(
                label=label,
                cells=cells,
                n_cells=len(cells),
                row_min=min(rows), row_max=max(rows),
                col_min=min(cols), col_max=max(cols),
                center_row=float(np.mean(rows)),
                center_col=float(np.mean(cols)),
                cells_by_row=dict(Counter(rows)),
            ))

    blobs.sort(key=lambda b: b.n_cells, reverse=True)
    return blobs


def blob_mask(blob: Blob, height: int, width: int) -> np.ndarray:
    """덩어리 하나만 1로 둔 지도를 만든다(증거 사진에 칠할 때 쓴다)."""
    out = np.zeros((height, width), dtype=np.uint8)
    for i, j in blob.cells:
        out[i, j] = 1
    return out


def close_small_holes(mask: np.ndarray, passes: int = 1) -> np.ndarray:
    """1인 칸 사이에 난 한 칸짜리 틈을 메운다.

    한 포트홀이 밝은 자갈 때문에 두세 덩어리로 쪼개져 "작은 구멍 여러 개"로
    세지는 것을 막는다. 주변 8칸 중 5칸 이상이 1이면 그 칸도 1로 본다.
    (5-2의 주변 평균을 0/1 지도에 한 번 더 쓰는 것과 같다.)
    """
    out = mask.astype(np.uint8).copy()
    h, w = out.shape
    for _ in range(passes):
        padded = np.pad(out, 1, mode="constant")
        neighbor_sum = np.zeros((h, w), dtype=np.int16)
        for di, dj in _NEIGHBORS:
            neighbor_sum += padded[1 + di:1 + di + h, 1 + dj:1 + dj + w]
        out = ((out == 1) | (neighbor_sum >= 5)).astype(np.uint8)
    return out
