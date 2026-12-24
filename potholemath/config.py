"""설정값 한 곳에 모아 두기.

계획서의 실험 1(k와 theta)과 실험 2(넓이)에서 바꿔 볼 값들이 모두 여기 있다.
json 파일로 저장해 두면 주차마다 같은 설정으로 촬영·분석할 수 있다.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class Config:
    # --- 5-1 사진을 행렬로 ---------------------------------------------------
    grid_width: int = 200          # 분석 격자 가로 칸 수
    grid_height: int = 150         # 분석 격자 세로 칸 수

    # --- 5-2, 5-3 주변 평균과 차이 ------------------------------------------
    k: int = 15                    # 주변 범위 k x k (홀수)
    theta: float = 0.15            # 기준값. d_ij > theta 인 칸만 1

    # --- 6-5 물 고임 후보 (주변보다 아주 밝은 곳) --------------------------
    theta2: float = 0.15           # c_ij - b_ij > theta2 인 칸을 물 고임 후보로
    find_water: bool = True        # 물 고임 후보를 찾을지
    water_min_cells: int = 20      # 물 고임 덩어리 최소 칸 수
    # 흰 페인트 선도 "주변보다 아주 밝은 곳"이라 여기 걸린다. 웅덩이는 뭉툭하고
    # 선은 길쭉하므로, 테두리 상자를 채우는 비율이 낮은 것은 버린다(6-5).
    water_min_fill: float = 0.45
    camera_height_m: float = 1.2   # 카메라 높이. 입사각과 브루스터 각 계산에 쓴다

    # --- 5-4 보행 구간 (0~1 좌표로 적은 네 꼭짓점) --------------------------
    # 폰을 들고 걸으며 앞쪽 노면을 찍었을 때를 기준으로 한 기본값이다.
    # 아래쪽이 넓고 위쪽(먼 쪽)이 좁은 사다리꼴.
    roi: list[list[float]] = field(default_factory=lambda: [
        [0.10, 0.99],   # 왼쪽 아래 (가까운 쪽)
        [0.90, 0.99],   # 오른쪽 아래
        [0.66, 0.46],   # 오른쪽 위 (먼 쪽)
        [0.34, 0.46],   # 왼쪽 위
    ])

    # --- 5-5 넓이 환산 (줄자로 잰 값) ---------------------------------------
    real_width_m: float = 2.0      # 보행 구간의 실제 폭
    real_length_m: float = 5.0     # 한 프레임에 담기는 구간의 실제 길이
    near_edge_m: float = 2.0       # 소실점을 못 쓸 때만 쓰는 값: 구간의 가까운 끝까지의 거리
    # 넓이를 재는 방법. "row" = 계획서 5-5(칸을 정사각형으로 봄),
    # "vanishing" = 소실점까지 쓴 보정(11장 확장 방향 ③), "auto" = 쓸 수 있으면 vanishing
    area_method: str = "auto"

    # --- 덩어리 묶기 --------------------------------------------------------
    min_cells: int = 12            # 이보다 작은 덩어리는 잡음으로 버린다
    close_holes: int = 1           # 한 칸짜리 틈을 메우는 횟수

    # --- 5-6 판정 ----------------------------------------------------------
    patch: int = 24                # 조각 한 변의 칸 수
    use_judge: bool = True         # False면 가중합 판정을 건너뛴다(5-3까지만)

    # --- 영상 ---------------------------------------------------------------
    sample_sec: float = 0.5        # 몇 초마다 한 장 뽑을지
    dedupe_m: float = 1.5          # 이 거리 안이면 같은 포트홀로 본다(GPS 있을 때)
    track_cells: float = 30.0      # GPS가 없을 때 같은 포트홀로 보는 칸 거리
    dedupe: bool = True

    # --- 11장 확장 방향 ④ 판정 규칙 (계획서 그대로) --------------------------------------
    priority_area_m2: float = 0.10         # 넓이가 이 이상이면 우선 신고
    caution_area_m2: float = 0.03          # 이 이상이면 주의
    priority_slope_m2_week: float = 0.02   # 주당 증가량이 이 이상이면 우선 신고

    # --- 저장 ---------------------------------------------------------------
    upscale: int = 3               # 저장할 그림을 몇 배로 키울지(보기 좋게만)
    crop_upscale: int = 6

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), ensure_ascii=False, indent=2),
                        encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: str | Path) -> "Config":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        known = {f for f in cls.__dataclass_fields__}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"설정 파일에 모르는 항목이 있다: {sorted(unknown)}")
        return cls(**data)

    def region(self):
        """설정에 적은 꼭짓점으로 보행 구간을 만든다."""
        from .region import RoadRegion
        return RoadRegion.from_normalized(self.roi, self.grid_width, self.grid_height)

    def check(self) -> list[str]:
        """설정이 말이 되는지 살펴보고 경고 문구를 돌려준다."""
        warn = []
        if self.k % 2 == 0 or self.k < 3:
            warn.append(f"k는 3 이상 홀수여야 한다(지금 {self.k})")
        if self.k >= min(self.grid_width, self.grid_height) // 2:
            warn.append(f"k({self.k})가 격자({self.grid_width}x{self.grid_height})에 비해 너무 크다")
        if not (0.0 < self.theta < 1.0):
            warn.append(f"theta는 0과 1 사이여야 한다(지금 {self.theta})")
        if not (0.0 < self.theta2 < 1.0):
            warn.append(f"theta2는 0과 1 사이여야 한다(지금 {self.theta2})")
        if self.camera_height_m <= 0:
            warn.append("카메라 높이는 0보다 커야 한다")
        if len(self.roi) != 4:
            warn.append(f"보행 구간 꼭짓점은 네 개여야 한다(지금 {len(self.roi)}개)")
        if self.patch % 2 != 0:
            warn.append(f"조각 한 변은 짝수가 편하다(지금 {self.patch})")
        if self.real_width_m <= 0 or self.real_length_m <= 0:
            warn.append("구간의 실제 폭과 길이는 0보다 커야 한다")
        if self.area_method not in ("auto", "row", "vanishing"):
            warn.append(f'area_method 는 auto / row / vanishing 중 하나다(지금 "{self.area_method}")')
        return warn
