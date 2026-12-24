"""5-1 ~ 5-3. 사진을 행렬로 보고 "주변보다 움푹 팬 곳"을 수로 찾는다.

AI 라이브러리는 쓰지 않는다. 쓰는 연산은 계획서에 적은 것과 같다.

    행렬의 덧셈      C1 + C2 + ... + C9
    행렬의 실수배    (1/9) x (합)
    행렬의 뺄셈      D = B - C
    부등식          d_ij > theta 인 칸만 1
"""

from __future__ import annotations

import numpy as np

# 흑백 변환 가중치 (ITU-R BT.601). R, G, B 순서.
_GRAY_WEIGHTS = np.array([0.299, 0.587, 0.114], dtype=np.float64)


def box_downscale(a: np.ndarray, width: int, height: int) -> np.ndarray:
    """2차원 배열을 height행 width열로 줄인다.

    단순히 몇 칸씩 건너뛰어 뽑으면 작은 포트홀이 통째로 사라질 수 있다.
    그래서 목표 칸 하나에 해당하는 원래 픽셀들의 평균을 쓴다(면적 평균).
    """
    h, w = a.shape[:2]
    if (h, w) == (height, width):
        return a.astype(np.float64)
    if height > h or width > w:
        raise ValueError(f"줄이는 변환만 지원한다: {(h, w)} -> {(height, width)}")

    row_of = (np.arange(h) * height) // h          # 원래 i행이 들어갈 목표 행
    col_of = (np.arange(w) * width) // w           # 원래 j열이 들어갈 목표 열
    flat_index = (row_of[:, None] * width + col_of[None, :]).ravel()

    total = np.bincount(flat_index, weights=a.astype(np.float64).ravel(),
                        minlength=height * width)
    count = np.bincount(flat_index, minlength=height * width)
    return (total / np.maximum(count, 1)).reshape(height, width)


def to_gray_matrix(frame_rgb: np.ndarray, width: int, height: int) -> np.ndarray:
    """5-1. RGB 프레임을 0(검정)~1(흰색) 밝기 행렬로 바꾼다.

    돌려주는 것은 height행 width열 행렬이고, i행 j열 성분 a_ij가 한 칸의 밝기다.
    해상도를 여기서 한 번만 낮추므로 이후 모든 계산과 저장은 이 낮은 해상도로만
    이루어진다(계획서 9장 - 사람 얼굴이나 번호판이 남지 않게 하는 조건).
    """
    arr = np.asarray(frame_rgb)
    if arr.ndim == 3:
        gray = arr[:, :, :3].astype(np.float64) @ _GRAY_WEIGHTS
    elif arr.ndim == 2:
        gray = arr.astype(np.float64)
    else:
        raise ValueError(f"프레임 모양이 이상하다: {arr.shape}")

    if gray.max() > 1.5:        # 0~255로 들어온 경우
        gray = gray / 255.0
    return np.clip(box_downscale(gray, width, height), 0.0, 1.0)


def shifted(C: np.ndarray, dy: int, dx: int) -> np.ndarray:
    """사진 행렬 C를 아래로 dy칸, 오른쪽으로 dx칸 옮긴 행렬.

    바깥으로 밀려난 자리는 가장자리 값을 그대로 늘려 채운다. 0으로 채우면
    사진 테두리가 전부 "주변보다 어두운 곳"으로 잘못 잡힌다.
    """
    r = max(abs(dy), abs(dx))
    h, w = C.shape
    P = np.pad(C, r, mode="edge")
    return P[r - dy:r - dy + h, r - dx:r - dx + w]


def local_mean(C: np.ndarray, k: int = 15) -> np.ndarray:
    """5-2. 주변 평균 행렬 B = (1/k^2)(C_1 + C_2 + ... + C_k^2).

    계획서에 적은 방법 그대로다. 사진 행렬을 위아래 양옆으로 한 칸씩 옮긴 행렬을
    모두 더한 뒤 1/(칸 수)배 하면, 모든 칸의 주변 평균이 한 번에 구해진다.
    k = 3이면 옮긴 행렬이 9개여서 (1/9)(C_1 + ... + C_9)이 된다.

    주차 감지처럼 "비어 있는 사진"을 기준으로 삼을 수 없기 때문에
    (포트홀은 처음부터 노면에 있다) 각 칸을 자기 주변과 비교하는 것이다.
    """
    if k < 1 or k % 2 == 0:
        raise ValueError(f"k는 1 이상의 홀수여야 한다: {k}")
    if k == 1:
        return C.astype(np.float64).copy()

    r = k // 2
    h, w = C.shape
    P = np.pad(C.astype(np.float64), r, mode="edge")

    total = np.zeros((h, w), dtype=np.float64)
    for dy in range(k):                      # 옮긴 행렬 k*k개를 모두 더한다
        for dx in range(k):
            total += P[dy:dy + h, dx:dx + w]
    return total * (1.0 / (k * k))           # 실수배


def difference(B: np.ndarray, C: np.ndarray) -> np.ndarray:
    """5-3. 차이 행렬 D = B - C.

    d_ij는 그 칸이 주변보다 얼마나 어두운지를 나타낸다. 주차 감지와 달리
    절댓값을 취하지 않는다. 흰 페인트나 종이처럼 주변보다 밝아진 칸
    (d_ij < 0)은 구멍이 아니기 때문이다.
    """
    return B - C


def damage_mask(D: np.ndarray, theta: float = 0.15) -> np.ndarray:
    """5-3. 손상 후보 지도 m_ij = 1 (d_ij > theta), 0 (d_ij <= theta)."""
    return (D > theta).astype(np.uint8)


def water_mask(D: np.ndarray, theta2: float = 0.15) -> np.ndarray:
    """6-5. 물 고임 후보 지도. 주변보다 아주 밝은 칸만 1로 바꾼다.

        c_ij - b_ij > theta2,   즉  -d_ij > theta2

    5-3에서는 "주변보다 밝아진 칸은 구멍이 아니다"라고 보았다. 그런데 6-1에서
    보듯 물이 고이면 매끈한 수면이 하늘을 정반사해 포트홀이 오히려 밝게 찍힌다.
    그래서 가장 위험한 순간에 5-3이 아무것도 못 잡는다.

    편광 필터를 못 쓴 사진에서도 그 자리를 놓치지 않도록, 반대쪽 부등식으로
    "아주 밝은 곳"을 따로 표시해 둔다. 흰 페인트 선도 여기 걸리므로 손상으로
    확정하지 않고 "물 고임 후보"로만 표시한다(계획서 6-5).
    """
    return (-D > theta2).astype(np.uint8)


def candidate_map(frame_rgb: np.ndarray, width: int, height: int,
                  k: int = 15, theta: float = 0.15):
    """5-1 ~ 5-3을 한 번에. (C, B, D, M)을 돌려준다."""
    C = to_gray_matrix(frame_rgb, width, height)
    B = local_mean(C, k)
    D = difference(B, C)
    M = damage_mask(D, theta)
    return C, B, D, M


def sweep(C: np.ndarray, ks, thetas) -> list[dict]:
    """실험 1. k와 theta를 바꿔 가며 1이 되는 칸 수가 어떻게 변하는지 센다.

    계획서 그림 5(theta에 따라 1이 되는 칸 수가 1643개에서 75개로 줄어든다)를
    실제 촬영 영상으로 다시 만들기 위한 표를 돌려준다.
    """
    rows = []
    for k in ks:
        B = local_mean(C, k)
        D = difference(B, C)
        for theta in thetas:
            M = damage_mask(D, theta)
            rows.append({
                "k": k,
                "theta": float(theta),
                "n_ones": int(M.sum()),
                "ratio": float(M.mean()),
            })
    return rows
