"""통학로 포트홀을 찾는 수학과 물리 - 노면 손상 감지 시스템.

탐구계획서 5장(수학)과 6장(물리)의 단계를 그대로 모듈로 나눈 패키지다.

수학 - 감지 프로그램 만들기

    5-1 사진은 행렬이다              -> matrixops.to_gray_matrix
    5-2 주변 평균 행렬 B             -> matrixops.local_mean
    5-3 차이 행렬 D = B - C, 후보 M  -> matrixops.difference / damage_mask
    5-4 보행 구간 판정 (부등식의 영역) -> region.RoadRegion
    5-5 넓이 재기 (원소의 개수)        -> area.measure
    5-6 손상과 착각 구별 (가중합)      -> classify.LinearJudge

물리 - 물이 고인 포트홀 잡아내기

    6-1 빛의 반사 (정반사와 난반사)    -> physics.reflectance_unpolarized
    6-2 편광과 브루스터 각            -> physics.brewster_angle / camera_setup
    6-3 말뤼스 법칙                  -> physics.malus / fit_polarization
    6-4 굴절과 겉보기 깊이             -> physics.apparent_depth
    6-5 수학과 물리를 합친 감지         -> matrixops.water_mask, pipeline.run

영상 입력과 GPS, 지도 출력은 다음 모듈이 담당한다.

    video     영상에서 프레임 단위로 이미지 뽑기
    mp4meta   mp4 안에 적힌 촬영 시각과 좌표 읽기
    gps       GPX / CSV / 내장 메타데이터 / 손입력 좌표를 한 가지 방법으로 합치기
    report    증거 사진과 지도(map.html) 만들기
    pipeline  위 전부를 한 번에 돌리는 흐름
    tracking  11장 확장 방향 ④ - 주별 넓이의 기울기로 진행 추적
"""

__version__ = "2.0.0"

__all__ = [
    "matrixops",
    "region",
    "area",
    "components",
    "classify",
    "physics",
    "video",
    "mp4meta",
    "gps",
    "report",
    "tracking",
    "pipeline",
    "config",
    "synth",
]
