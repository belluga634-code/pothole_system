"""6장. 물리 - 물이 고인 포트홀 잡아내기.

수학(5장)만으로는 가장 위험한 순간을 놓친다. 비가 와서 물이 고이면 매끈한 수면이
하늘을 비춰 포트홀이 주변보다 **밝게** 찍히므로, D = B - C 가 음수가 되어
5-3의 부등식에 하나도 걸리지 않는다.

이 모듈은 그 문제를 다루는 데 필요한 광학 계산을 모아 둔 것이다.

    6-1  빛의 반사            reflectance_unpolarized
    6-2  브루스터 각          brewster_angle, fresnel, camera_setup
    6-3  말뤼스 법칙          malus, fit_polarization
    6-4  굴절과 겉보기 깊이    apparent_depth, real_depth, refraction_angle

바깥 라이브러리는 쓰지 않는다. 식은 전부 그대로 적었다.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

N_AIR = 1.0
N_WATER = 1.33


# ---------------------------------------------------------------------------
# 6-2. 반사 - 프레넬 식과 브루스터 각
# ---------------------------------------------------------------------------

def brewster_angle(n1: float = N_AIR, n2: float = N_WATER) -> float:
    """브루스터 각 (도). tan θ_B = n₂ / n₁.

    이 각으로 들어온 빛은 반사광과 굴절광이 서로 수직이 되고,
    반사광에는 수면과 나란한(수평) 진동 성분만 남는다.

    >>> round(brewster_angle(1.0, 1.33), 1)      # 계획서 6-2: 약 53°
    53.1
    """
    return math.degrees(math.atan2(n2, n1))


def normal_reflectance(n1: float = N_AIR, n2: float = N_WATER) -> float:
    """수직으로 들어올 때의 반사율 ((n − 1)/(n + 1))².

    >>> round(normal_reflectance(1.0, 1.33), 4)   # 계획서 6-2: 약 2%
    0.0201
    """
    return ((n2 - n1) / (n2 + n1)) ** 2


def refraction_angle(theta_in_deg: float, n1: float = N_AIR,
                     n2: float = N_WATER) -> float | None:
    """스넬 법칙 n₁ sin θ₁ = n₂ sin θ₂ 로 굴절각(도)을 구한다.

    전반사가 일어나 굴절광이 없으면 None.

    >>> round(refraction_angle(53.1, 1.0, 1.33), 1)
    37.0

    브루스터 각에서는 굴절각과 반사각(= 입사각)을 더하면 꼭 90°가 된다.
    반사광과 굴절광이 서로 수직이라는 뜻이다.

    >>> tb = brewster_angle()
    >>> round(tb + refraction_angle(tb), 6)
    90.0
    """
    s = n1 * math.sin(math.radians(theta_in_deg)) / n2
    if abs(s) > 1.0:
        return None
    return math.degrees(math.asin(s))


def fresnel(theta_in_deg: float, n1: float = N_AIR,
            n2: float = N_WATER) -> tuple[float, float]:
    """입사각에서의 반사율 (수평 진동 성분 R_s, 수직 진동 성분 R_p).

    수평 진동(s)은 수면과 나란한 방향, 수직 진동(p)은 입사면 안쪽 방향이다.
    반사광에 s가 많이 남는다는 것이 6-2의 핵심이고, 그래서 편광 필터가 듣는다.

    >>> rs, rp = fresnel(53.1)                    # 브루스터 각
    >>> round(rs, 3), round(rp, 4)                # 계획서: 약 8%, 0%
    (0.077, 0.0)
    >>> rs, rp = fresnel(0.0)                     # 수직으로 들어올 때
    >>> round(rs, 4), round(rp, 4)                # 둘 다 2%
    (0.0201, 0.0201)
    """
    ti = math.radians(theta_in_deg)
    ci = math.cos(ti)
    s = n1 * math.sin(ti) / n2
    if abs(s) > 1.0:
        return 1.0, 1.0                      # 전반사
    ct = math.cos(math.asin(s))

    r_s = (n1 * ci - n2 * ct) / (n1 * ci + n2 * ct)
    r_p = (n1 * ct - n2 * ci) / (n1 * ct + n2 * ci)
    return r_s ** 2, r_p ** 2


def reflectance_unpolarized(theta_in_deg: float, n1: float = N_AIR,
                            n2: float = N_WATER) -> float:
    """보통 햇빛(편광되지 않은 빛)이 반사되는 비율. (R_s + R_p) / 2.

    >>> round(reflectance_unpolarized(53.1), 4)
    0.0386
    >>> round(reflectance_unpolarized(80.0), 3)   # 비스듬히 볼수록 많이 반사된다
    0.347
    """
    r_s, r_p = fresnel(theta_in_deg, n1, n2)
    return (r_s + r_p) / 2.0


def fresnel_many(theta_in_deg, n1: float = N_AIR, n2: float = N_WATER):
    """fresnel() 과 똑같은 식을 여러 칸에 한꺼번에 적용한다. (R_s, R_p) 배열.

    사진의 행마다 입사각이 다르므로 칸마다 따로 계산해야 한다.

    >>> rs, rp = fresnel_many([0.0, 53.1])
    >>> [round(float(v), 4) for v in rs], [round(float(v), 4) for v in rp]
    ([0.0201, 0.0773], [0.0201, 0.0])
    """
    ti = np.radians(np.asarray(theta_in_deg, dtype=np.float64))
    ci = np.cos(ti)
    s = np.clip(n1 * np.sin(ti) / n2, -1.0, 1.0)
    ct = np.cos(np.arcsin(s))

    r_s = (n1 * ci - n2 * ct) / (n1 * ci + n2 * ct)
    r_p = (n1 * ct - n2 * ci) / (n1 * ct + n2 * ci)
    return r_s ** 2, r_p ** 2


def polarization_degree(theta_in_deg: float, n1: float = N_AIR,
                        n2: float = N_WATER) -> float:
    """반사광이 얼마나 편광되어 있는지 (0~1). 브루스터 각에서 1이 된다.

    편광 필터로 반사를 얼마나 지울 수 있는지를 나타내는 값이다.

    >>> round(polarization_degree(53.1), 3)       # 브루스터 각: 완전히 편광
    1.0
    >>> round(polarization_degree(20.0), 3)       # 그 밖에서는 일부만
    0.192
    """
    r_s, r_p = fresnel(theta_in_deg, n1, n2)
    total = r_s + r_p
    return 0.0 if total <= 0 else (r_s - r_p) / total


# ---------------------------------------------------------------------------
# 6-2. 촬영 각도 정하기
# ---------------------------------------------------------------------------

@dataclass
class CameraSetup:
    """브루스터 각에 맞춘 촬영 조건."""

    height_m: float
    brewster_deg: float
    tilt_below_horizontal_deg: float    # 수평면에서 몇 도 내려다보는가
    distance_m: float                   # 찍는 지점까지의 수평 거리
    slant_m: float                      # 카메라에서 그 지점까지의 직선 거리

    def describe(self) -> str:
        return (f"카메라 높이 {self.height_m:.2f} m · 수면의 법선과 "
                f"{self.brewster_deg:.1f}° (수평면에서 "
                f"{self.tilt_below_horizontal_deg:.1f}° 내려다봄) · "
                f"앞쪽 {self.distance_m:.2f} m 지점을 겨눈다")


def camera_setup(height_m: float = 1.2, n1: float = N_AIR,
                 n2: float = N_WATER) -> CameraSetup:
    """반사를 가장 많이 지울 수 있는 촬영 조건을 구한다.

    수면의 법선은 위를 향하므로, 법선과 θ_B 를 이루려면 수평면에서는
    (90° − θ_B) 만큼 내려다보면 된다. 그 각으로 봤을 때 바닥에 닿는 지점까지의
    거리는 삼각비로 나온다.

        거리 = 카메라 높이 × tan θ_B

    >>> c = camera_setup(1.2)
    >>> round(c.tilt_below_horizontal_deg, 1), round(c.distance_m, 2)
    (36.9, 1.6)

    계획서 6-2: 수평면에서 37° 내려다보며, 1.2 × tan 53° ≈ 1.6 m 앞을 찍는다.
    """
    theta_b = brewster_angle(n1, n2)
    distance = height_m * math.tan(math.radians(theta_b))
    return CameraSetup(
        height_m=height_m,
        brewster_deg=theta_b,
        tilt_below_horizontal_deg=90.0 - theta_b,
        distance_m=distance,
        slant_m=math.hypot(height_m, distance))


def incidence_angle(distance_m: float, height_m: float) -> float:
    """카메라에서 distance_m 앞의 노면을 볼 때의 입사각(법선 기준, 도).

    수면의 법선은 위를 향하므로 입사각은 arctan(수평 거리 / 높이) 다.
    사진의 아래쪽(가까운 쪽)은 입사각이 작고 위쪽(먼 쪽)은 크다.

    >>> round(incidence_angle(1.59, 1.2), 1)      # 브루스터 각이 되는 거리
    53.0
    """
    return math.degrees(math.atan2(distance_m, height_m))


def incidence_profile(forward_m, height_m: float = 1.2,
                      n1: float = N_AIR, n2: float = N_WATER) -> list[dict]:
    """구간의 행마다 입사각 · 반사율 · 편광도를 구한다.

    5-4의 사다리꼴에서 구한 "행마다 몇 m 앞인지"(region.perspective)를 넣으면,
    사진의 어느 부분이 브루스터 각에 가까운지 알 수 있다.
    수학으로 구한 원근과 물리로 구한 촬영 각도가 여기서 만난다.
    """
    theta_b = brewster_angle(n1, n2)
    rows = []
    for i, d in enumerate(np.atleast_1d(forward_m)):
        if d <= 0:
            continue
        theta = incidence_angle(float(d), height_m)
        r_s, r_p = fresnel(theta, n1, n2)
        rows.append({
            "row": i,
            "forward_m": float(d),
            "incidence_deg": theta,
            "from_brewster_deg": theta - theta_b,
            "R_s": r_s,
            "R_p": r_p,
            "R_unpolarized": (r_s + r_p) / 2.0,
            "polarization": polarization_degree(theta, n1, n2),
        })
    return rows


# ---------------------------------------------------------------------------
# 6-3. 말뤼스 법칙
# ---------------------------------------------------------------------------

def malus(i0: float, phi_deg: float, phi0_deg: float = 0.0) -> float:
    """말뤼스 법칙 I = I₀ cos²φ.

    φ는 반사광의 진동 방향과 필터 투과축 사이의 각이다.

    >>> [round(malus(1.0, p), 3) for p in (0, 30, 45, 60, 90)]
    [1.0, 0.75, 0.5, 0.25, 0.0]
    """
    return i0 * math.cos(math.radians(phi_deg - phi0_deg)) ** 2


def malus_table(i0: float = 1.0, step_deg: float = 15.0) -> list[tuple[float, float]]:
    """계획서 6-3의 표를 만든다."""
    return [(a, malus(i0, a)) for a in np.arange(0.0, 180.0 + 1e-9, step_deg)]


@dataclass
class PolarizationFit:
    """필터를 돌려 가며 잰 밝기를 I = c₀ + c₁cos2φ + c₂sin2φ 로 맞춘 결과.

    왜 이 꼴인가: 말뤼스 법칙 I = I₀cos²(φ − φ₀) 를 두 배각 공식으로 펴면

        cos²(φ − φ₀) = ½ + ½cos(2φ − 2φ₀)
                     = ½ + ½cos2φ₀·cos2φ + ½sin2φ₀·sin2φ

    가 되어 cos2φ 와 sin2φ 의 일차식이 된다. 그래서 미지수 세 개짜리
    연립일차방정식으로 풀 수 있다(최소제곱).

    실제 반사광은 완전히 편광되어 있지 않아서, 아무리 돌려도 0이 되지 않는
    몫 c₀ − √(c₁²+c₂²) 가 남는다. 그 남는 정도가 곧 편광도다.
    """

    c0: float
    c1: float
    c2: float
    angles_deg: list[float] = field(repr=False, default_factory=list)
    measured: list[float] = field(repr=False, default_factory=list)

    @property
    def amplitude(self) -> float:
        return math.hypot(self.c1, self.c2)

    @property
    def i_max(self) -> float:
        return self.c0 + self.amplitude

    @property
    def i_min(self) -> float:
        return max(self.c0 - self.amplitude, 0.0)

    @property
    def phi_max_deg(self) -> float:
        """가장 밝아지는 필터 각 (투과축이 반사광의 진동 방향과 나란할 때)."""
        return math.degrees(math.atan2(self.c2, self.c1)) / 2.0 % 180.0

    @property
    def phi_min_deg(self) -> float:
        """가장 어두워지는 필터 각. 반사를 지우려면 여기에 맞춰야 한다."""
        return (self.phi_max_deg + 90.0) % 180.0

    @property
    def degree(self) -> float:
        """편광도 (I_max − I_min)/(I_max + I_min). 1이면 완전히 편광된 빛이다."""
        return 0.0 if self.c0 <= 0 else self.amplitude / self.c0

    @property
    def extinction(self) -> float:
        """가장 어두울 때가 가장 밝을 때의 몇 배인지. 작을수록 잘 지워진 것."""
        return self.i_min / self.i_max if self.i_max > 0 else 1.0

    def predict(self, phi_deg: float) -> float:
        two = math.radians(2.0 * phi_deg)
        return self.c0 + self.c1 * math.cos(two) + self.c2 * math.sin(two)

    def malus_predict(self, phi_deg: float) -> float:
        """완전히 편광된 빛이라면(= 순수한 말뤼스 법칙) 어떻게 되었을지."""
        return malus(self.i_max, phi_deg, self.phi_max_deg)

    def rms_error(self) -> float:
        if not self.measured:
            return 0.0
        errs = [self.predict(a) - m for a, m in zip(self.angles_deg, self.measured)]
        return float(np.sqrt(np.mean(np.square(errs))))

    def summary(self) -> str:
        return (f"가장 밝은 각 {self.phi_max_deg:.1f}° (I={self.i_max:.4f}) · "
                f"가장 어두운 각 {self.phi_min_deg:.1f}° (I={self.i_min:.4f}) · "
                f"편광도 {self.degree:.3f} · 소멸비 {self.extinction:.3f} · "
                f"맞춘 오차 {self.rms_error():.4f}")


def fit_polarization(angles_deg, intensities) -> PolarizationFit:
    """필터 각도별 밝기를 I = c₀ + c₁cos2φ + c₂sin2φ 로 맞춘다.

    미지수가 셋이므로 측정값이 세 개 이상 있어야 한다.

    >>> import numpy as np
    >>> a = np.arange(0, 180, 15)
    >>> i = [malus(1.0, float(x), 30.0) for x in a]     # 완전히 편광된 빛
    >>> fit = fit_polarization(a, i)
    >>> round(fit.phi_max_deg, 1), round(fit.degree, 3), round(fit.i_min, 6)
    (30.0, 1.0, 0.0)
    """
    phi = np.radians(2.0 * np.asarray(angles_deg, dtype=np.float64))
    y = np.asarray(intensities, dtype=np.float64)
    if len(phi) < 3:
        raise ValueError("필터 각도를 세 개 이상 재야 맞출 수 있다")

    A = np.column_stack([np.ones_like(phi), np.cos(phi), np.sin(phi)])
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    return PolarizationFit(c0=float(coef[0]), c1=float(coef[1]), c2=float(coef[2]),
                           angles_deg=[float(a) for a in np.asarray(angles_deg)],
                           measured=[float(v) for v in y])


# ---------------------------------------------------------------------------
# 6-4. 굴절과 겉보기 깊이
# ---------------------------------------------------------------------------

def apparent_depth(real_depth_cm: float, n: float = N_WATER) -> float:
    """위에서 거의 수직으로 볼 때 보이는 깊이 h′ ≈ h / n.

    >>> round(apparent_depth(6.0), 2)             # 계획서 6-4: 6 cm → 약 4.5 cm
    4.51
    """
    return real_depth_cm / n


def real_depth(apparent_depth_cm: float, n: float = N_WATER) -> float:
    """보이는 깊이로부터 실제 깊이를 구한다. h = h′ × n.

    >>> round(real_depth(4.5), 2)
    5.99
    """
    return apparent_depth_cm * n


def index_from_depths(real_depth_cm: float, apparent_depth_cm: float) -> float:
    """실험 4에서 잰 두 깊이로 굴절률을 거꾸로 구한다. n = h / h′."""
    if apparent_depth_cm <= 0:
        raise ValueError("보이는 깊이는 0보다 커야 한다")
    return real_depth_cm / apparent_depth_cm


@dataclass
class DepthResult:
    """실험 4 결과."""

    rows: list[dict]
    mean_n: float
    error_percent: float

    def summary(self) -> str:
        return (f"측정 {len(self.rows)}번 · 구한 굴절률 평균 {self.mean_n:.3f} "
                f"(물의 값 {N_WATER} 과 {self.error_percent:+.1f}% 차이)")


def analyze_depths(pairs, n: float = N_WATER) -> DepthResult:
    """(실제 깊이, 보이는 깊이) 측정값들로 1/n 관계를 확인한다.

    >>> r = analyze_depths([(3, 2.3), (6, 4.5), (9, 6.8)])
    >>> round(r.mean_n, 3)
    1.32
    """
    rows = []
    found = []
    for real_cm, seen_cm in pairs:
        got = index_from_depths(float(real_cm), float(seen_cm))
        found.append(got)
        rows.append({
            "real_cm": float(real_cm),
            "apparent_cm": float(seen_cm),
            "predicted_apparent_cm": apparent_depth(float(real_cm), n),
            "n_from_measurement": got,
            "difference_cm": float(seen_cm) - apparent_depth(float(real_cm), n),
        })
    mean_n = float(np.mean(found)) if found else 0.0
    return DepthResult(rows=rows, mean_n=mean_n,
                       error_percent=(mean_n - n) / n * 100.0)


# ---------------------------------------------------------------------------
# 6-1, 6-5. 물이 고인 포트홀이 얼마나 밝아지는가
# ---------------------------------------------------------------------------

GAMMA = 2.2          # 사진 밝기 값이 눌러 담긴 정도 (sRGB와 비슷하게 잡은 값)

# 하늘의 밝기를 "눌러 담기 전" 값으로 적은 것. 흐린 하늘에서 땅에 닿는 빛은
# 하늘 밝기의 π배이고 아스팔트는 그중 10%쯤만 되돌려 보내므로, 하늘은
# 아스팔트보다 열 배쯤 밝다. 그래서 사진에서는 하늘이 하얗게 날아간다.
SKY_LINEAR = 2.8


def to_linear(encoded):
    """사진에 적힌 밝기 값을 "빛의 세기"로 되돌린다.

    사진의 0~1 밝기 값은 눈에 맞춰 눌러 담은 값이라서, 그대로 더하거나 섞으면
    안 된다. 빛을 섞는 계산(반사된 하늘 빛 + 물을 지나 온 바닥 빛)은 반드시
    눌러 담기 전의 값으로 해야 한다.

    이것을 빠뜨리면 계산이 실제와 많이 어긋난다. 어두운 포트홀(0.09)은 눌러 담기
    전으로는 0.0048밖에 안 되는데, 겉값만 보면 반사광이 조금 더해져도 티가 안
    나는 것처럼 보이기 때문이다.
    """
    return np.power(np.clip(np.asarray(encoded, dtype=np.float64), 0.0, None), GAMMA)


def to_encoded(linear):
    """빛의 세기를 다시 사진 밝기 값으로. to_linear 의 반대."""
    return np.power(np.clip(np.asarray(linear, dtype=np.float64), 0.0, None), 1.0 / GAMMA)


def puddle_brightness_many(bottom_encoded, theta_in_deg,
                           filter_deg: float | None = None,
                           sky_linear: float = SKY_LINEAR,
                           n1: float = N_AIR, n2: float = N_WATER):
    """물이 고인 칸들이 사진에서 얼마나 밝게 찍히는지 한꺼번에 구한다.

        빛의 세기 = (반사된 하늘 빛) + (물을 지나 올라온 바닥 빛)
                  = R̄ × (하늘) + (1 − R̄) × (바닥)

    편광 필터를 끼우면 반사광의 수평 진동 성분만 cos²로 깎인다(말뤼스 법칙).
    filter_deg 는 필터 투과축과 반사광 진동 방향(수평) 사이의 각이고,
    90°로 돌리면 수평 진동 성분이 막힌다. 바닥에서 온 빛은 편광되어 있지 않아
    어느 각도에서나 절반만 지나가므로, 카메라가 밝기를 맞춰 준다고 보고 그대로 둔다.

    더하는 계산은 반드시 눌러 담기 전 값으로 한다(to_linear 참고).
    """
    r_s, r_p = fresnel_many(theta_in_deg, n1, n2)
    r_mean = (r_s + r_p) / 2.0
    bottom_lin = to_linear(bottom_encoded)

    if filter_deg is None:
        reflected = r_mean * sky_linear
        through = (1.0 - r_mean) * bottom_lin
    else:
        rad = math.radians(filter_deg)
        # 반사광은 수평 진동 성분이 많다. 필터는 그 성분만 cos²로 깎는다(말뤼스).
        reflected = sky_linear * (r_s * math.cos(rad) ** 2 + r_p * math.sin(rad) ** 2)
        # 바닥에서 온 빛은 편광되어 있지 않아 어느 각도에서나 절반만 지나간다.
        # 카메라가 밝기를 맞춰 준다고 보고 두 배 해 둔다(= 그대로 둔다).
        through = (1.0 - r_mean) * bottom_lin

    return to_encoded(reflected + through)


def puddle_brightness(bottom_encoded: float, theta_in_deg: float,
                      filter_deg: float | None = None,
                      sky_linear: float = SKY_LINEAR,
                      n1: float = N_AIR, n2: float = N_WATER) -> float:
    """물이 고인 포트홀 한 칸의 사진 밝기. puddle_brightness_many 의 한 칸짜리.

    >>> dry = 0.09                                 # 마른 포트홀 바닥 (꽤 어둡다)
    >>> round(puddle_brightness(dry, 55.0), 3)     # 물이 고이면
    0.388
    >>> round(puddle_brightness(dry, 55.0, filter_deg=90), 3)   # 필터를 90°로
    0.094

    둘레 노면이 0.42라면, 필터가 없을 때 웅덩이는 0.388이라 둘레와 거의 같아진다.
    그러면 D = B − C 가 0.03쯤밖에 안 되어 5-3의 기준값 θ = 0.11 을 못 넘는다.
    즉 **하나도 잡히지 않는다.** 필터를 90°로 돌리면 0.094로 떨어져 마른 포트홀
    (0.09)과 거의 같아지고, D = 0.33 이 되어 다시 잡힌다. 이것이 6-5의 핵심이다.
    """
    return float(puddle_brightness_many(bottom_encoded, theta_in_deg, filter_deg,
                                        sky_linear, n1, n2))


def detection_gain(bottom: float, around: float, theta_in_deg: float,
                   filter_deg: float | None = None, theta_threshold: float = 0.11,
                   sky_linear: float = SKY_LINEAR) -> dict:
    """물이 고인 포트홀이 5-3의 부등식에 걸리는지 미리 따져 본다.

    around 는 둘레 노면의 밝기다. 5-3은 D = B − C > θ 인 칸만 1로 바꾸므로,
    웅덩이가 둘레보다 θ 이상 어두워야 손상 후보로 잡힌다.

    >>> g = detection_gain(0.09, 0.42, 55.0)                 # 필터 없음
    >>> round(g["D_dry"], 3), round(g["D_wet"], 3), g["detected"]
    (0.33, 0.032, False)
    >>> g = detection_gain(0.09, 0.42, 55.0, filter_deg=90)  # 필터 90°
    >>> round(g["D_wet"], 3), g["detected"]
    (0.326, True)

    비스듬히(입사각이 클수록) 볼수록 수면이 더 많이 반사하고, 브루스터 각에서
    멀어질수록 필터로도 다 지워지지 않는다. 그래서 필터를 써도 사진의 먼 쪽은
    되살아나지 않는다 - 계획서가 "0% → 45%"라고 적은 이유다.

    >>> [detection_gain(0.09, 0.42, t, filter_deg=90)["detected"] for t in (53, 60, 70, 80)]
    [True, True, False, False]
    """
    wet = puddle_brightness(bottom, theta_in_deg, filter_deg, sky_linear)
    return {
        "theta_in_deg": theta_in_deg,
        "filter_deg": filter_deg,
        "dry_brightness": bottom,
        "wet_brightness": wet,
        "around": around,
        "D_dry": around - bottom,       # 양수면 "주변보다 어둡다"
        "D_wet": around - wet,
        "detected": (around - wet) > theta_threshold,
        "detected_dry": (around - bottom) > theta_threshold,
    }
