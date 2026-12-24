"""5-6. 손상과 착각 구별 - 가중합과 경사하강법.

어두운 곳이 모두 포트홀은 아니다. 그림자 · 맨홀 뚜껑 · 낙엽 · 기름 얼룩도
주변보다 어둡게 찍힌다. 손상 후보를 24x24로 잘라 판단한다.

    조각을 한 줄로 펴면 성분 576개짜리 벡터 x
    판정식  z = w1 x1 + w2 x2 + ... + w576 x576 + b
    z > 0 이면 손상,  z <= 0 이면 착각

가중치 576개를 사람이 정할 수는 없으므로, 틀린 정도를 나타내는 손실을 가장
작게 만드는 값을 찾는다. 가중치 하나만 놓고 보면 손실은 아래로 볼록한
이차함수 모양이 되어 결국 이차함수의 최솟값을 찾는 문제가 된다.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

PATCH = 24                      # 조각 한 변의 칸 수
N_FEATURES = PATCH * PATCH      # 576


# ---------------------------------------------------------------------------
# 조각 뽑기와 손질
# ---------------------------------------------------------------------------

def extract_patch(C: np.ndarray, center_row: float, center_col: float,
                  size: int = PATCH) -> np.ndarray:
    """사진 행렬 C에서 (center_row, center_col)을 중심으로 size x size 조각을 잘라낸다.

    사진 테두리에 걸리면 가장자리 값을 늘려 채운다.
    """
    half = size // 2
    i0 = int(round(center_row)) - half
    j0 = int(round(center_col)) - half

    pad = size
    P = np.pad(C.astype(np.float64), pad, mode="edge")
    return P[i0 + pad:i0 + pad + size, j0 + pad:j0 + pad + size].copy()


def features(patch: np.ndarray) -> np.ndarray:
    """조각을 성분 576개짜리 벡터로 펴고, 전체 밝기 평균을 뺀다.

    조각마다 평균을 먼저 빼면 맑은 날과 흐린 날 사진의 차이가 줄어든다.
    (행렬의 모든 성분에서 같은 수를 빼는 것 = 행렬의 뺄셈과 실수배)
    """
    x = np.asarray(patch, dtype=np.float64).ravel()
    return x - x.mean()


def feature_matrix(patches) -> np.ndarray:
    """조각 여러 개를 한꺼번에 (조각 수) x 576 행렬로."""
    return np.vstack([features(p)[None, :] for p in patches])


# ---------------------------------------------------------------------------
# 질감 · 모양 특징 — 576칸을 그대로 펴는 대신 "위치와 상관없는 수" 몇 개
# ---------------------------------------------------------------------------
#
# 실제 노면 사진 79장으로 재어 보니, 576칸을 그대로 펴서 넣은 판정기는 학습한
# 사진은 다 맞히면서(AUC 0.98) 처음 보는 사진은 거의 못 맞혔다(AUC 0.59).
# "어느 칸이 어두웠나"(위치)를 외웠기 때문이다. 새 사진에서는 포트홀이 다른
# 자리에 있으니 소용이 없다.
#
# 대신 위치와 상관없는 수 — 얼마나 거친가, 가운데가 둘레보다 얼마나 어두운가,
# 한 방향으로만 변하는가(그림자 경계), 좌우가 대칭인가 — 를 재서 넣으면
# 같은 가중합 · 같은 경사하강법으로 AUC 0.90이 나왔다. 전부 평균 · 표준편차 ·
# 차이 · 비율이라 고1 수학이고, 계획서의 손 계산 예시 x = (0.3, 0.7, 0.2) 처럼
# 성분 몇 개짜리 벡터라는 점에서 오히려 계획서에 가깝다.
#
# 단, 이 0.90은 특징을 설계할 때 본 데이터셋(hf-vision) 안에서 잰 값이다.
# 출처가 다른 공개 데이터셋으로 옮겨 재면 0.55 ~ 0.78 로 떨어졌다. 사진마다
# 노면 재질 · 거리 · 조명이 달라 "거칠다"의 뜻이 바뀌기 때문이다(직접 찍은 통학로는
# 노면 전체가 굵은 자갈이라 거칠기만으로는 포트홀이 가려지지 않았다).
# 그래서 실제로 쓸 판정기는 반드시 그 길에서 찍은 사진을 섞어 배워야 한다.

TEXTURE_NAMES = (
    "평균 밝기",
    "거칠기(표준편차)",
    "가운데-둘레",
    "변화 세기",
    "방향성",
    "잔결",
    "어두운 칸 비율",
    "좌우 비대칭",
    "상하 비대칭",
    "치우침",
    "어두운 칸 퍼짐",
)
N_TEXTURE = len(TEXTURE_NAMES)


def texture_features(patch: np.ndarray) -> np.ndarray:
    """24x24 밝기 조각에서 위치와 상관없는 수 11개를 잰다.

    >>> flat = np.full((24, 24), 0.5)                   # 아무 무늬 없는 노면
    >>> f = texture_features(flat)
    >>> round(float(f[1]), 6), round(float(f[3]), 6)    # 거칠기 0, 변화 0
    (0.0, 0.0)
    >>> hole = flat.copy(); hole[8:16, 8:16] = 0.1      # 가운데가 움푹
    >>> bool(texture_features(hole)[2] > 0)             # 가운데-둘레 > 0
    True
    """
    p = np.asarray(patch, dtype=np.float64)
    n = p.shape[0]
    c, q = n // 2, n // 4

    mean = p.mean()
    std = p.std()

    # 가운데 절반 네모와 그 둘레의 밝기 차이. 양수면 가운데가 더 어둡다(움푹).
    center = p[c - q:c + q, c - q:c + q].mean()
    ring_sum = p.sum() - p[c - q:c + q, c - q:c + q].sum()
    ring_n = p.size - (2 * q) ** 2
    bowl = ring_sum / ring_n - center

    # 옆 칸과의 차이 (5-2의 "한 칸 옮긴 행렬"과 같은 생각)
    gx = np.diff(p, axis=1)                      # 좌우로 얼마나 변하나
    gy = np.diff(p, axis=0)                      # 상하로 얼마나 변하나
    ex, ey = float(np.mean(gx ** 2)), float(np.mean(gy ** 2))
    edge = np.sqrt(ex + ey)                      # 전체 변화의 세기
    aniso = abs(ex - ey) / (ex + ey + 1e-9)      # 한 방향으로만 변하는가(그림자 경계)

    # 네 이웃 평균과의 차이 = 잔결(자갈 · 낙엽)의 세기
    lap = (4 * p[1:-1, 1:-1] - p[:-2, 1:-1] - p[2:, 1:-1]
           - p[1:-1, :-2] - p[1:-1, 2:])
    rough = float(np.mean(np.abs(lap)))

    dark_frac = float(np.mean(p < mean - 0.5 * std))   # 유난히 어두운 칸의 비율
    lr = abs(p[:, :c].mean() - p[:, c:].mean())        # 좌우 비대칭
    tb = abs(p[:c, :].mean() - p[c:, :].mean())        # 상하 비대칭
    skew = (mean - np.median(p)) / (std + 1e-9)        # 한쪽으로 치우쳤나

    # 가장 어두운 10% 칸이 한데 모였나(구멍) 흩어졌나(자갈)
    thr = np.quantile(p, 0.10)
    ys, xs = np.nonzero(p <= thr)
    spread = (np.std(ys) + np.std(xs)) / n if len(ys) > 1 else 0.0

    return np.array([mean, std, bowl, edge, aniso, rough, dark_frac,
                     lr, tb, skew, spread], dtype=np.float64)


def texture_matrix(patches) -> np.ndarray:
    """조각 여러 개를 (조각 수) x 11 행렬로."""
    return np.vstack([texture_features(p)[None, :] for p in patches])


def patch_vector(patch: np.ndarray, mode: str) -> np.ndarray:
    """조각 하나를 판정기 입력 벡터로. mode 는 "raw"(576칸) 또는 "texture"(11개)."""
    if mode == "texture":
        return texture_features(patch)
    if mode == "raw":
        return features(patch)
    raise ValueError(f"모르는 입력 방식이다: {mode!r} (raw 또는 texture)")


# ---------------------------------------------------------------------------
# 이차함수의 최솟값을 경사하강법으로 찾기 (계획서의 1차원 예시)
# ---------------------------------------------------------------------------

def numeric_slope(f, w: float, h: float = 0.01) -> float:
    """기울기 근사 [L(w + h) - L(w)] / h.

    >>> L = lambda w: (w - 3) ** 2 + 1
    >>> round(numeric_slope(L, -1.0, 0.01), 2)      # 계획서 5-6: 약 -7.99
    -7.99
    """
    return (f(w + h) - f(w)) / h


def descent_1d(f, w0: float, eta: float, steps: int, h: float = 0.01) -> list[float]:
    """갱신 규칙 w <- w - eta x (기울기) 를 steps번 되풀이한다.

    >>> L = lambda w: (w - 3) ** 2 + 1
    >>> [round(v, 3) for v in descent_1d(L, -1.0, 0.3, 3)]
    [-1.0, 1.397, 2.356, 2.739]

    기울기가 음수면 오른쪽으로, 양수면 왼쪽으로 움직이므로 되풀이할수록
    꼭짓점에 가까워진다. 학습률 eta가 너무 작으면 느리고 너무 크면 멀어진다.
    (계획서의 -1 -> 1.4 -> 2.36 -> 2.744 는 정확한 기울기 2(w-3)을 쓴 값이고,
     여기서는 h = 0.01 로 근사해서 끝자리가 조금 다르다.)
    """
    path = [float(w0)]
    w = float(w0)
    for _ in range(steps):
        w = w - eta * numeric_slope(f, w, h)
        path.append(float(w))
    return path


def learning_rate_demo(w0: float = -1.0, steps: int = 12,
                       etas=(0.05, 0.3, 0.9, 1.1)) -> dict[float, list[float]]:
    """그림 9. 학습률에 따른 경사하강법의 움직임을 한꺼번에 계산한다."""
    L = lambda w: (w - 3.0) ** 2 + 1.0
    return {float(eta): descent_1d(L, w0, float(eta), steps) for eta in etas}


# ---------------------------------------------------------------------------
# 576개 가중치 학습
# ---------------------------------------------------------------------------

@dataclass
class TrainLog:
    """학습이 진행되는 동안의 기록(그림 10의 왼쪽 그래프)."""

    loss: list[float] = field(default_factory=list)
    train_accuracy: list[float] = field(default_factory=list)


@dataclass
class LinearJudge:
    """가중합으로 손상과 착각을 가르는 판정기."""

    w: np.ndarray
    b: float = 0.0
    patch: int = PATCH
    log: TrainLog = field(default_factory=TrainLog, repr=False)
    eta_used: float = 0.0          # 실제로 쓴 학습률 (자동으로 줄었을 수 있다)
    source: str = ""               # 무엇으로 배웠는지 (연습용 합성 / 실제 촬영 사진)
    # 계획서 5-6은 "z > 0 이면 손상"이라고 했다. 실제 사진에서 재어 보니 0은
    # 너무 엄해서 진짜 포트홀의 절반 이상을 버렸다. 그래서 기준값을 따로 둔다.
    # 0으로 두면 계획서 그대로다.
    threshold: float = 0.0
    # 입력 방식. "raw" = 576칸 그대로(계획서 원형), "texture" = 질감 특징 11개.
    mode: str = "raw"
    # texture 일 때 각 특징의 평균과 표준편차. 단위가 제각각인 수들을 같은 눈금에
    # 놓으려고 (x - 평균) / 표준편차 로 맞춘다. 학습 조각으로 재서 저장해 둔다.
    mu: np.ndarray | None = field(default=None, repr=False)
    sd: np.ndarray | None = field(default=None, repr=False)

    @classmethod
    def zeros(cls, patch: int = PATCH, mode: str = "raw") -> "LinearJudge":
        n = N_TEXTURE if mode == "texture" else patch * patch
        return cls(w=np.zeros(n, dtype=np.float64), b=0.0, patch=patch, mode=mode)

    # --- 입력 준비 ---------------------------------------------------------

    def fit_scale(self, X: np.ndarray) -> None:
        """texture 입력의 눈금을 학습 조각으로 맞춘다. raw 에서는 아무것도 안 한다."""
        if self.mode == "texture":
            self.mu = X.mean(axis=0)
            self.sd = X.std(axis=0) + 1e-9

    def prepare(self, X: np.ndarray) -> np.ndarray:
        """입력 행렬에 눈금 맞추기를 적용한다(이미 맞춘 것이 없으면 그대로)."""
        X = np.asarray(X, dtype=np.float64)
        if self.mode == "texture" and self.mu is not None:
            return (X - self.mu) / self.sd
        return X

    def vectorize(self, patch: np.ndarray) -> np.ndarray:
        """조각 하나를 이 판정기의 입력 벡터로 (눈금 맞추기까지)."""
        return self.prepare(patch_vector(patch, self.mode)[None, :])[0]

    # --- 판정 ---------------------------------------------------------------

    def score(self, x: np.ndarray) -> float:
        """판정식 z = w1 x1 + ... + w576 x576 + b.

        >>> j = LinearJudge(w=np.array([2.0, -1.0, 1.0]), b=0.1, patch=0)
        >>> round(j.score(np.array([0.3, 0.7, 0.2])), 3)   # 계획서 손 계산 예시
        0.2
        """
        return float(np.dot(self.w, x) + self.b)

    def scores(self, X: np.ndarray) -> np.ndarray:
        return X @ self.w + self.b

    def is_damage(self, x: np.ndarray) -> bool:
        """z > 기준값 이면 손상 (계획서 5-6은 기준값 0)."""
        return self.score(x) > self.threshold

    def judge_patch(self, patch: np.ndarray) -> tuple[bool, float]:
        """조각 하나를 받아 (손상인가, z값)을 돌려준다."""
        z = self.score(self.vectorize(patch))
        return z > self.threshold, z

    # --- 학습 ---------------------------------------------------------------

    def loss(self, X: np.ndarray, t: np.ndarray, lam: float = 0.0) -> float:
        """손실 L = (z - t)^2 의 평균. t는 손상 +1, 착각 -1.

        가중치 하나만 변수로 보면 L은 그 가중치에 대한 아래로 볼록한
        이차함수다. 그래서 계획서 5-6의 L(w) = (w - 3)^2 + 1 과 같은 문제가 된다.
        """
        z = self.scores(X)
        return float(np.mean((z - t) ** 2) + lam * np.dot(self.w, self.w))

    def gradient(self, X: np.ndarray, t: np.ndarray, lam: float = 0.0):
        """L을 각 가중치로 미분한 값. 이차함수이므로 손으로 정리할 수 있다.

            L = (1/N) sum (z_n - t_n)^2 + lam |w|^2
            dL/dw = (2/N) sum (z_n - t_n) x_n + 2 lam w
            dL/db = (2/N) sum (z_n - t_n)

        계획서의 [L(w + h) - L(w)] / h 와 같은 값이다(check_gradient 로 확인).
        """
        n = len(t)
        err = self.scores(X) - t
        grad_w = (2.0 / n) * (X.T @ err) + 2.0 * lam * self.w
        grad_b = (2.0 / n) * float(err.sum())
        return grad_w, grad_b

    def check_gradient(self, X: np.ndarray, t: np.ndarray, index: int = 0,
                       h: float = 1e-4, lam: float = 0.0) -> tuple[float, float]:
        """정리해서 구한 기울기와 계획서의 차이 몫이 같은지 확인한다.

        (정리한 값, [L(w + h) - L(w)] / h) 를 돌려준다.
        """
        grad_w, _ = self.gradient(X, t, lam)
        base = self.w[index]

        def L_of(value: float) -> float:
            saved = self.w[index]
            self.w[index] = value
            out = self.loss(X, t, lam)
            self.w[index] = saved
            return out

        return float(grad_w[index]), numeric_slope(L_of, float(base), h)

    def train(self, X: np.ndarray, t: np.ndarray, eta: float = 0.5,
              epochs: int = 400, lam: float = 1e-4,
              batch: int | None = None, seed: int = 0,
              verbose: bool = False, auto_eta: bool = True,
              max_retries: int = 10) -> TrainLog:
        """갱신 규칙 w <- w - eta x (기울기) 를 되풀이해 손실을 줄인다.

        학습률 eta가 너무 크면 꼭짓점을 지나쳐 오히려 멀어지고, 손실이 끝없이
        커진다(계획서 5-6의 "너무 크면 오히려 멀어진다"). 그런 일이 생기면
        eta를 절반으로 줄여 처음부터 다시 한다.
        """
        X = np.asarray(X, dtype=np.float64)
        t = np.asarray(t, dtype=np.float64)
        if X.shape[1] != len(self.w):
            raise ValueError(f"조각 크기가 맞지 않다: {X.shape[1]} vs {len(self.w)}")

        n = len(t)
        start_w, start_b = self.w.copy(), self.b

        for attempt in range(max_retries + 1):
            self.w, self.b = start_w.copy(), start_b
            self.log = TrainLog()
            rng = np.random.default_rng(seed)
            first_loss = self.loss(X, t, lam)
            diverged = False

            for epoch in range(epochs):
                if batch and batch < n:
                    pick = rng.choice(n, size=batch, replace=False)
                    Xb, tb = X[pick], t[pick]
                else:
                    Xb, tb = X, t

                grad_w, grad_b = self.gradient(Xb, tb, lam)
                self.w = self.w - eta * grad_w
                self.b = self.b - eta * grad_b

                current = self.loss(X, t, lam)
                if not np.isfinite(current) or current > first_loss * 5.0:
                    diverged = True
                    break

                self.log.loss.append(current)
                self.log.train_accuracy.append(self.accuracy(X, t))
                if verbose and (epoch % max(1, epochs // 10) == 0):
                    print(f"  {epoch:5d}번째  손실 {current:.4f}  "
                          f"정확도 {self.log.train_accuracy[-1] * 100:.1f}%")

            if not diverged:
                self.eta_used = eta
                return self.log
            if not auto_eta or attempt == max_retries:
                raise RuntimeError(
                    f"학습률 eta = {eta} 가 너무 커서 손실이 발산했다. "
                    f"--eta 를 더 작게 주어야 한다.")
            eta /= 2.0
            if verbose:
                print(f"  (손실이 커지기만 해서 학습률을 {eta} 로 줄이고 다시 시작한다 "
                      f"- 계획서 5-6의 \"eta가 너무 크면 오히려 멀어진다\")")

        return self.log

    # --- 평가와 해석 --------------------------------------------------------

    def accuracy(self, X: np.ndarray, t: np.ndarray) -> float:
        pred = np.where(self.scores(X) > self.threshold, 1.0, -1.0)
        return float(np.mean(pred == np.asarray(t, dtype=np.float64)))

    def report(self, X: np.ndarray, t: np.ndarray) -> dict[str, float]:
        """정확도만 보면 속는다. 재현율 · 정밀도 · F1을 함께 돌려준다.

        시험 조각의 대부분이 착각이면, 전부 "착각"이라고 답하기만 해도 정확도가
        높게 나온다. 그래서 "실제 손상을 얼마나 찾았나(재현율)"와 "찾았다고 한
        것 중 얼마나 맞나(정밀도)"를 반드시 같이 봐야 한다.
        """
        pred = self.scores(X) > self.threshold
        truth = np.asarray(t) > 0
        tp = int((pred & truth).sum())
        fn = int((~pred & truth).sum())
        fp = int((pred & ~truth).sum())
        tn = int((~pred & ~truth).sum())
        recall = tp / max(tp + fn, 1)
        precision = tp / max(tp + fp, 1)
        return {
            "accuracy": (tp + tn) / max(len(truth), 1),
            "recall": recall,
            "precision": precision,
            "f1": 2 * precision * recall / max(precision + recall, 1e-9),
            "tp": tp, "fn": fn, "fp": fp, "tn": tn,
        }

    def tune_threshold(self, X: np.ndarray, t: np.ndarray, steps: int = 49) -> float:
        """F1이 가장 커지는 기준값을 고른다.

        반드시 **학습에 쓰지 않은 조각**으로 골라야 한다. 시험용 조각으로 고르면
        그 점수는 더 이상 "처음 보는 조각" 점수가 아니다.
        """
        z = self.scores(X)
        truth = np.asarray(t) > 0
        best, best_thr = -1.0, 0.0
        for thr in np.quantile(z, np.linspace(0.02, 0.98, steps)):
            pred = z > thr
            tp = int((pred & truth).sum())
            fn = int((~pred & truth).sum())
            fp = int((pred & ~truth).sum())
            rec = tp / max(tp + fn, 1)
            pre = tp / max(tp + fp, 1)
            f1 = 2 * pre * rec / max(pre + rec, 1e-9)
            if f1 > best:
                best, best_thr = f1, float(thr)
        self.threshold = best_thr
        return best_thr

    def confusion(self, X: np.ndarray, t: np.ndarray) -> dict[str, int]:
        """맞춘 것과 틀린 것을 네 가지로 세어 본다(오답 분석, 6주차 활동)."""
        z = self.scores(X)
        pred = z > self.threshold
        truth = np.asarray(t) > 0
        return {
            "손상을 손상으로": int(np.sum(pred & truth)),
            "손상을 착각으로": int(np.sum(~pred & truth)),
            "착각을 손상으로": int(np.sum(pred & ~truth)),
            "착각을 착각으로": int(np.sum(~pred & ~truth)),
        }

    def weight_map(self) -> np.ndarray:
        """학습된 가중치를 다시 24x24로 접은 지도(그림 10의 오른쪽)."""
        side = int(round(np.sqrt(len(self.w))))
        return self.w.reshape(side, side)

    # --- 저장 ---------------------------------------------------------------

    def save(self, path: str | Path, source: str = "") -> None:
        """판정기를 저장한다. source 에는 "무엇으로 배웠는지"를 적어 둔다.

        연습용 합성 조각으로 배운 판정기와 실제 촬영 사진으로 배운 판정기는
        쓰임이 전혀 다르다. 나중에 보고서에 "실제 사진으로 학습했다"고 잘못
        적는 일이 없도록, 파일 안에 출처를 함께 적어 둔다.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, w=self.w, b=np.array([self.b]), patch=np.array([self.patch]),
                 loss=np.array(self.log.loss), acc=np.array(self.log.train_accuracy),
                 source=np.array([source or self.source]),
                 threshold=np.array([self.threshold]),
                 mode=np.array([self.mode]),
                 mu=(self.mu if self.mu is not None else np.zeros(0)),
                 sd=(self.sd if self.sd is not None else np.zeros(0)))

    @classmethod
    def load(cls, path: str | Path) -> "LinearJudge":
        data = np.load(Path(path))
        judge = cls(w=data["w"].astype(np.float64), b=float(data["b"][0]),
                    patch=int(data["patch"][0]))
        if "loss" in data:
            judge.log = TrainLog(loss=list(map(float, data["loss"])),
                                 train_accuracy=list(map(float, data["acc"])))
        if "source" in data:
            judge.source = str(data["source"][0])
        else:
            judge.source = "알 수 없음 (출처를 적기 전에 저장된 파일)"
        if "threshold" in data:
            judge.threshold = float(data["threshold"][0])
        if "mode" in data:
            judge.mode = str(data["mode"][0])
            if judge.mode == "texture" and data["mu"].size:
                judge.mu = data["mu"].astype(np.float64)
                judge.sd = data["sd"].astype(np.float64)
        return judge

    def describe_input(self) -> str:
        if self.mode == "texture":
            return f"질감·모양 특징 {len(self.w)}개"
        return f"조각 {self.patch}x{self.patch}칸 그대로 ({len(self.w)}개)"


def split_indices(n: int, test_ratio: float = 0.25, seed: int = 0, groups=None):
    """학습 쪽과 시험 쪽의 번호를 돌려준다. (학습 번호, 시험 번호)

    groups 를 주면 같은 묶음(= 같은 사진)은 통째로 한쪽에만 들어간다.
    번호로 돌려주므로, 나눈 뒤에 다시 한 번 나눌 때도 묶음을 그대로 따라갈 수 있다.

    >>> tr, te = split_indices(6, 0.34, seed=1, groups=["a","a","b","b","c","c"])
    >>> sorted(tr.tolist() + te.tolist())
    [0, 1, 2, 3, 4, 5]
    >>> len(te) % 2 == 0          # 묶음이 쪼개지지 않는다
    True
    """
    rng = np.random.default_rng(seed)
    if groups is None:
        order = rng.permutation(n)
        n_test = max(1, int(round(n * test_ratio)))
        return order[n_test:], order[:n_test]

    groups = list(groups)
    names = list(dict.fromkeys(groups))
    rng.shuffle(names)
    n_test_groups = max(1, int(round(len(names) * test_ratio)))
    test_names = set(names[:n_test_groups])

    is_test = np.array([g in test_names for g in groups])
    if is_test.all() or not is_test.any():
        return split_indices(n, test_ratio, seed, groups=None)
    return np.flatnonzero(~is_test), np.flatnonzero(is_test)


def split_train_test(X: np.ndarray, t: np.ndarray, test_ratio: float = 0.25,
                     seed: int = 0, groups=None):
    """처음 보는 조각으로 정확도를 재려면 학습에 쓰지 않은 몫을 떼어 둬야 한다.

    groups 를 주면 **같은 묶음은 통째로 한쪽에만** 넣는다. 한 장의 사진에서
    여러 조각을 잘라 쓸 때, 같은 사진의 조각이 학습과 시험에 나뉘어 들어가면
    "처음 보는 조각"이 아니게 되어 정확도가 실제보다 높게 나온다. 사진 번호를
    묶음으로 주면 그 일이 막힌다.

    >>> X = np.arange(12, dtype=float).reshape(6, 2)
    >>> t = np.array([1, 1, -1, -1, 1, -1], dtype=float)
    >>> g = ["a", "a", "b", "b", "c", "c"]
    >>> Xtr, ttr, Xte, tte = split_train_test(X, t, 0.34, seed=1, groups=g)
    >>> len(ttr) + len(tte) == 6        # 전부 쓰이고
    True
    >>> len(tte) % 2 == 0               # 묶음이 쪼개지지 않는다
    True
    """
    train, test = split_indices(len(t), test_ratio, seed, groups)
    return X[train], t[train], X[test], t[test]
