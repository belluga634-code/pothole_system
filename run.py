"""통학로 노면 손상 감지 프로그램 - 명령줄 도구.

    python run.py selftest                계획서의 손 계산 예시가 맞는지 확인
    python run.py demo                    연습용 영상과 GPX 만들기
    python run.py train --synthetic       판정기 학습 (연습용 데이터로)
    python run.py roi 영상.mp4            보행 구간 꼭짓점 정하기
    python run.py sweep 영상.mp4          실험 1: k와 theta 바꿔 보기
    python run.py detect 영상.mp4 ...     본 작업: 영상 -> 손상 지도
    python run.py label 영상.mp4          실제 영상에서 학습용 조각 꺼내기
    python run.py train --from 폴더       손으로 분류한 조각으로 학습
    python run.py track 폴더1 폴더2 ...    11장 확장 방향 ④: 주별 진행 추적
    python run.py figures                 계획서 그림용 그림 파일 만들기

각 명령의 자세한 설명은  python run.py <명령> -h
"""

from __future__ import annotations

import argparse
import math
import re
import sys
from pathlib import Path

import numpy as np

from potholemath import (area as area_mod, classify, components, dataset, gps,
                         matrixops, physics, pipeline, region as region_mod,
                         report, synth, tracking, video)
from potholemath.config import Config

ROOT = Path(__file__).resolve().parent


# ---------------------------------------------------------------------------
# 공통
# ---------------------------------------------------------------------------

def load_config(args) -> Config:
    cfg = Config.load(args.config) if args.config else Config()
    for name in ("grid_width", "grid_height", "k", "theta", "theta2", "min_cells",
                 "sample_sec", "real_width_m", "real_length_m", "patch",
                 "dedupe_m", "upscale", "camera_height_m"):
        value = getattr(args, name, None)
        if value is not None:
            setattr(cfg, name, value)
    if getattr(args, "no_judge", False):
        cfg.use_judge = False
    if getattr(args, "no_dedupe", False):
        cfg.dedupe = False
    if getattr(args, "no_water", False) and hasattr(cfg, "find_water"):
        cfg.find_water = False
    if getattr(args, "roi", None):
        cfg.roi = parse_roi(args.roi)
    return cfg


def parse_roi(text: str) -> list[list[float]]:
    """ "0.1,0.99 0.9,0.99 0.66,0.46 0.34,0.46" 를 꼭짓점 네 개로."""
    pts = []
    for token in text.replace(";", " ").split():
        u, v = token.split(",")
        pts.append([float(u), float(v)])
    if len(pts) != 4:
        raise SystemExit(f"보행 구간 꼭짓점은 네 개여야 한다(지금 {len(pts)}개)")
    return pts


def add_config_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("설정 (설정 파일 값을 덮어쓴다)")
    g.add_argument("--config", type=Path, help="설정 json 파일")
    g.add_argument("--grid-width", type=int, dest="grid_width", help="분석 격자 가로 칸 수")
    g.add_argument("--grid-height", type=int, dest="grid_height", help="분석 격자 세로 칸 수")
    g.add_argument("-k", type=int, dest="k", help="주변 범위 k x k (홀수)")
    g.add_argument("-t", "--theta", type=float, dest="theta", help="기준값 theta")
    g.add_argument("--theta2", type=float, dest="theta2",
                   help="물 고임 후보 기준값 (c - b > theta2)")
    g.add_argument("--camera-height", type=float, dest="camera_height_m",
                   help="카메라 높이 (m). 입사각 계산에 쓴다")
    g.add_argument("--min-cells", type=int, dest="min_cells", help="덩어리 최소 칸 수")
    g.add_argument("--patch", type=int, dest="patch", help="조각 한 변의 칸 수")
    g.add_argument("--sample-sec", type=float, dest="sample_sec", help="몇 초마다 한 장")
    g.add_argument("--width-m", type=float, dest="real_width_m", help="구간의 실제 폭(m)")
    g.add_argument("--length-m", type=float, dest="real_length_m", help="구간의 실제 길이(m)")
    g.add_argument("--roi", help='보행 구간 꼭짓점 "u,v u,v u,v u,v" (0~1)')
    g.add_argument("--upscale", type=int, dest="upscale", help="저장 그림 확대 배수")


def add_gps_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("GPS (하나만 골라 쓰면 된다)")
    g.add_argument("--gpx", type=Path, help="GPX 트랙 파일 (가장 정확하다)")
    g.add_argument("--gps-csv", type=Path, dest="gps_csv",
                   help="좌표 CSV (lat,lon + time 또는 t_sec)")
    g.add_argument("--start-coord", help='시작 좌표 "위도,경도"')
    g.add_argument("--end-coord", help='끝 좌표 "위도,경도" (시작과 함께 주면 그 사이를 나눈다)')
    g.add_argument("--gps-offset", type=float, help="영상 시각에 더할 보정 초")
    g.add_argument("--gps-align", choices=["auto", "start", "clock"], default="auto",
                   help="영상 시각과 트랙 시각을 맞추는 방법 (기본 auto)")


def resolve_gps(args, video_path: Path) -> gps.Locator:
    info = video.probe(video_path)
    return gps.resolve(video_path, info.duration_sec, info.start_time,
                       gpx=args.gpx, csv_path=args.gps_csv,
                       start_coord=args.start_coord, end_coord=args.end_coord,
                       offset_sec=args.gps_offset, align=args.gps_align)


def load_judge(path: Path | None, cfg: Config) -> classify.LinearJudge | None:
    if path is None:
        default = ROOT / "model" / "judge.npz"
        path = default if default.exists() else None
    if path is None:
        return None
    judge = classify.LinearJudge.load(path)
    if judge.patch != cfg.patch:
        print(f"  [주의] 판정기는 {judge.patch}x{judge.patch} 조각으로 학습되었다. "
              f"설정의 조각 크기를 {judge.patch}로 맞춘다.")
        cfg.patch = judge.patch
    return judge


# ---------------------------------------------------------------------------
# selftest - 계획서의 손 계산이 맞는지
# ---------------------------------------------------------------------------

def cmd_selftest(args) -> int:
    print("계획서에 적은 손 계산 예시를 프로그램이 같은 값으로 내놓는지 확인한다.\n")
    checks: list[tuple[str, str, str]] = []

    def check(step: str, what: str, got, want, tol=1e-6):
        ok = abs(float(got) - float(want)) <= tol
        checks.append((step, what, "통과" if ok else f"틀림 (나온 값 {got})"))
        mark = "O" if ok else "X"
        print(f"  [{mark}] {step}  {what}: {got}  (계획서 {want})")
        return ok

    # 5-2 주변 평균
    C = np.full((3, 3), 0.6)
    C[1, 1] = 0.2
    b = matrixops.local_mean(C, 3)[1, 1]
    check("5-2", "가운데 0.2, 둘레 0.6의 주변 평균 b", round(float(b), 4), 0.5556, 1e-4)

    # 5-3 차이와 기준값
    check("5-3", "0.56 - 0.20 = 0.36 > 0.15 이면 1",
          int(matrixops.damage_mask(np.array([[0.36]]), 0.15)[0, 0]), 1)
    check("5-3", "0.58 - 0.60 = -0.02 <= 0.15 이면 0",
          int(matrixops.damage_mask(np.array([[-0.02]]), 0.15)[0, 0]), 0)

    # 5-4 직선의 방정식과 부등식의 영역
    left = region_mod.line_through((1, 1), (3, 6))
    right = region_mod.line_through((9, 1), (7, 6))
    check("5-4", "왼쪽 변 5x - 2y - 3 = 0 의 계수 합", sum(left), 5 - 2 - 3)
    check("5-4", "오른쪽 변 5x + 2y - 47 = 0 의 계수 합", sum(right), 5 + 2 - 47)

    R = region_mod.RoadRegion.from_vertices([(1, 1), (9, 1), (7, 6), (3, 6)])
    check("5-4", "점 (5, 3) 은 구간 안", int(R.contains(5, 3)), 1)
    check("5-4", "점 (8.5, 4) 는 구간 밖", int(R.contains(8.5, 4)), 0)
    print(f"      부등식 네 개: {'  ·  '.join(R.describe())}")

    # 5-5 원근 보정
    check("5-5", "y = 1행의 구간 폭(칸 수) (44-4y)/5", R.row_span(1), 8)
    check("5-5", "y = 6행의 구간 폭(칸 수)", R.row_span(6), 4)
    w = np.sqrt(area_mod.row_cell_area_simple(R, 8, 2.0))
    check("5-5", "y = 1행 칸 하나의 폭 10/(44-4y)", round(float(w[1]), 4), 0.25)
    check("5-5", "y = 6행 칸 하나의 폭", round(float(w[6]), 4), 0.5)
    check("5-5", "먼 행 칸이 가까운 행보다 몇 배 넓은가", round(float(w[6] / w[1]), 4), 2.0)
    check("5-5", "손상 비율 r = 152 / 2553", round(152 / 2553, 2), 0.06)
    check("5-5", "단순 어림 0.06 x 10㎡", round(round(152 / 2553, 2) * 10, 2), 0.6)

    # 5-6 가중합
    judge = classify.LinearJudge(w=np.array([2.0, -1.0, 1.0]), b=0.1, patch=0)
    check("5-6", "z = 0.6 - 0.7 + 0.2 + 0.1", round(judge.score(np.array([0.3, 0.7, 0.2])), 6), 0.2)
    check("5-6", "z > 0 이면 손상", int(judge.is_damage(np.array([0.3, 0.7, 0.2]))), 1)

    # 5-6 경사하강법
    L = lambda w: (w - 3.0) ** 2 + 1.0
    check("5-6", "L(-1) = 17", L(-1.0), 17.0)
    check("5-6", "L(-0.99) = 16.9201", round(L(-0.99), 4), 16.9201)
    check("5-6", "기울기 근사 [L(-0.99)-L(-1)]/0.01", round(classify.numeric_slope(L, -1.0), 2), -7.99)
    path = classify.descent_1d(L, -1.0, 0.3, 12)
    print(f"      eta = 0.3 일 때: {' -> '.join(f'{v:.3f}' for v in path[:5])} -> ... -> {path[-1]:.4f}")
    check("5-6", "되풀이하면 꼭짓점 3 에 가까워진다", round(path[-1], 2), 3.0, 0.02)

    # --- 6장 물리 -----------------------------------------------------------
    print()
    theta_b = physics.brewster_angle(1.0, 1.33)
    check("6-2", "브루스터 각 tan θB = 1.33/1.00", round(theta_b, 1), 53.1, 0.05)
    check("6-2", "수직 입사 반사율 ((n-1)/(n+1))²",
          round(physics.normal_reflectance(1.0, 1.33), 3), 0.020, 0.001)
    rs, rp = physics.fresnel(theta_b)
    check("6-2", "θB에서 수평 진동 성분 반사율(약 8%)", round(rs, 2), 0.08, 0.005)
    check("6-2", "θB에서 수직 진동 성분 반사율(0%)", round(rp, 6), 0.0, 1e-6)
    check("6-2", "θB에서 반사광과 굴절광이 이루는 각",
          round(theta_b + physics.refraction_angle(theta_b), 4), 90.0, 1e-3)
    setup = physics.camera_setup(1.2)
    check("6-2", "수평면에서 내려다보는 각 90° - θB", round(setup.tilt_below_horizontal_deg, 0), 37.0)
    check("6-2", "1.2 m 높이에서 겨누는 거리 1.2 × tan 53°",
          round(setup.distance_m, 1), 1.6, 0.05)

    for angle, want in ((0, 1.0), (30, 0.75), (45, 0.5), (60, 0.25), (90, 0.0)):
        check("6-3", f"말뤼스 법칙 cos²{angle}°", round(physics.malus(1.0, angle), 3), want, 1e-3)
    fit = physics.fit_polarization(
        np.arange(0, 180, 15), [physics.malus(1.0, float(a), 30.0) for a in np.arange(0, 180, 15)])
    check("6-3", "완전히 편광된 빛을 맞추면 편광도 1", round(fit.degree, 3), 1.0, 1e-3)
    check("6-3", "가장 밝아지는 각을 되찾는가", round(fit.phi_max_deg, 1), 30.0, 0.05)

    check("6-4", "겉보기 깊이 6 cm / 1.33", round(physics.apparent_depth(6.0), 1), 4.5, 0.05)
    check("6-4", "실제 깊이 = 보이는 깊이 × 1.33", round(physics.real_depth(4.5), 2), 5.99, 0.01)

    dry = physics.detection_gain(0.09, 0.42, 55.0, None)
    wet = physics.detection_gain(0.09, 0.42, 55.0, 90.0)
    checks.append(("6-5", "물이 고이면 필터 없이는 못 잡는다",
                   "통과" if not dry["detected"] else "틀림"))
    print(f"  [{'O' if not dry['detected'] else 'X'}] 6-5  물이 고이면 필터 없이는 못 잡는다: "
          f"D = {dry['D_wet']:.3f} (기준값 0.11을 못 넘는다)")
    checks.append(("6-5", "필터 90°로 돌리면 다시 잡힌다",
                   "통과" if wet["detected"] else "틀림"))
    print(f"  [{'O' if wet['detected'] else 'X'}] 6-5  필터 90°로 돌리면 다시 잡힌다: "
          f"D = {wet['D_wet']:.3f}")

    # 11장 확장 방향 ④ 기울기
    print()
    check("11장 확장 방향 ④", "(0.21 - 0.12) / (4 - 1)", round(tracking.fit_slope([(1, 0.12), (4, 0.21)]), 4), 0.03)
    spots = tracking.classify_spots([tracking.Spot(
        name="지점 7", lat=None, lon=None,
        visits=[tracking.Visit("1주", 1, 0.12, None, None, "a"),
                tracking.Visit("4주", 4, 0.21, None, None, "b")])])
    checks.append(("11장 확장 방향 ④", "지점 7 판정", "통과" if spots[0].risk == "우선신고" else "틀림"))
    print(f"  [{'O' if spots[0].risk == '우선신고' else 'X'}] 11장 확장 방향 ④  지점 7 판정: "
          f"{spots[0].risk} ({spots[0].reason})")

    failed = [c for c in checks if c[2] != "통과"]
    print(f"\n모두 {len(checks)}가지 확인 · 통과 {len(checks) - len(failed)} · 틀림 {len(failed)}")
    if failed:
        for step, what, why in failed:
            print(f"  틀림: {step} {what} - {why}")
        return 1
    print("계획서의 손 계산과 프로그램의 계산이 모두 같다.")
    return 0


# ---------------------------------------------------------------------------
# demo - 연습용 영상과 GPX
# ---------------------------------------------------------------------------

def cmd_demo(args) -> int:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    weeks = [float(v) for v in args.weeks.split(",")] if args.weeks else [1.0]
    print("연습용 영상을 만든다 (노면을 수식으로 그려 걸어가며 찍은 것처럼).")
    if len(weeks) > 1:
        print(f"주차 {', '.join(f'{w:g}' for w in weeks)} - 손상만 주당 "
              f"{(args.grow - 1) * 100:.0f}%씩 커지게 한다.")

    made = []
    for week in weeks:
        growth = args.grow ** (week - weeks[0])
        stem = "demo_walk" if len(weeks) == 1 else f"demo_week{week:g}"
        video_path = synth.make_demo_video(out / f"{stem}.mp4", seconds=args.seconds,
                                           fps=args.fps, speed_mps=args.speed,
                                           growth=growth)
        gpx_path = synth.make_demo_gpx(out / f"{stem}.gpx", video_path=video_path,
                                       seconds=args.seconds, speed_mps=args.speed)
        made.append((week, video_path, gpx_path))

    video_path, gpx_path = made[0][1], made[0][2]
    cfg = Config(roi=synth.DEMO_ROI,
                 real_width_m=synth.DEMO_REAL_WIDTH_M,
                 real_length_m=synth.DEMO_REAL_LENGTH_M,
                 k=args.k or 21, theta=args.theta or 0.11,
                 theta2=args.theta2 or 0.15,
                 camera_height_m=synth.CAM_HEIGHT,
                 grid_width=200, grid_height=150,
                 min_cells=14, sample_sec=0.5)
    cfg_path = cfg.save(out / "demo_config.json")
    print(f"  연습용 설정: {cfg_path}")

    wet_paths = []
    if len(weeks) == 1 and not args.no_water:
        print("\n비 온 다음 날 영상도 만든다 (6장 물리).")
        wet = synth.make_demo_video(out / "demo_wet.mp4", seconds=args.seconds,
                                    fps=args.fps, speed_mps=args.speed, wet=True,
                                    progress=lambda *_: None)
        synth.make_demo_gpx(out / "demo_wet.gpx", video_path=wet,
                            seconds=args.seconds, speed_mps=args.speed,
                            progress=lambda *_: None)
        print(f"  물이 고인 영상 (필터 없음): {wet}")
        wet_f = synth.make_demo_video(out / "demo_wet_filter.mp4", seconds=args.seconds,
                                      fps=args.fps, speed_mps=args.speed, wet=True,
                                      filter_deg=90.0, progress=lambda *_: None)
        synth.make_demo_gpx(out / "demo_wet_filter.gpx", video_path=wet_f,
                            seconds=args.seconds, speed_mps=args.speed,
                            progress=lambda *_: None)
        print(f"  물이 고인 영상 (편광 필터 90°): {wet_f}")
        wet_paths = [wet, wet_f]

        synth.make_polar_photos(out / "polar", incidence_deg=53.1)
        synth.make_compare_photos(out / "compare")

    feats = synth.default_features(wet=True)
    truth = [f for f in feats if f.is_damage]
    print(f"\n이 영상에 심어 둔 것: 손상 {len(truth)}개, 착각 {len(feats) - len(truth)}개")
    for f in feats:
        mark = "손상" if f.is_damage else "착각"
        water = f"  (비 오면 물 {f.water_cm:.1f} cm 고임)" if f.water_cm else ""
        print(f"  {mark}  {synth.KIND_LABEL_KO[f.kind]:8s} "
              f"s = {f.s:5.1f} m, x = {f.x:+.2f} m, 크기 {f.size:.3f} m{water}")

    print("\n다음 순서로 돌려 보면 된다.")
    print("  [수학] python run.py train --synthetic")
    for week, vp, gp in made:
        name = "result" if len(made) == 1 else f"result_w{week:g}"
        session = "" if len(made) == 1 else f" --session {week:g}주"
        print(f"  [수학] python run.py detect {vp} --config {cfg_path} "
              f"--gpx {gp} --out {out / name}{session}")
    if len(made) == 1:
        print(f"  [수학] python run.py evaldemo {out / 'result'}")
    else:
        dirs = " ".join(str(out / f"result_w{w:g}") for w, _, _ in made)
        weeks_arg = ",".join(f"{w:g}주={w:g}" for w, _, _ in made)
        print(f"  [수학] python run.py track {dirs} --weeks {weeks_arg}")

    if wet_paths:
        print(f"  [물리] python run.py physics --height {synth.CAM_HEIGHT} --config {cfg_path}")
        print(f"  [물리] python run.py polar {out / 'polar'} --incidence 53.1")
        print(f'  [물리] python run.py depth --pairs "3:2.3,6:4.5,9:6.8"')
        print(f"  [물리] python run.py compare {out / 'compare'}")
        for label, vp in (("물 고임 · 필터 없음", wet_paths[0]),
                          ("물 고임 · 필터 90°", wet_paths[1])):
            stem = Path(vp).stem
            print(f"  [물리] python run.py detect {vp} --config {cfg_path} "
                  f"--gpx {out / (stem + '.gpx')} --out {out / ('result_' + stem.replace('demo_', ''))}"
                  f"   # {label}")
    return 0


# ---------------------------------------------------------------------------
# fetch - 공개 노면 사진 데이터셋 받아서 학습 조각 만들기
# ---------------------------------------------------------------------------

def cmd_fetch(args) -> int:
    if args.list or not args.name:
        print("쓸 수 있는 공개 데이터셋\n")
        for info in dataset.DATASETS.values():
            print(f"  {info.key}")
            print(f"    {info.repo}")
            print(f"    라이선스: {info.license}")
            print(f"    원 출처 : {info.origin}")
            print(f"    설명    : {info.note}\n")
        print("받는 법:  python run.py fetch road-pothole")
        print("\n주의: 받은 사진은 직접 찍은 것이 아니다. 보고서에 출처를 반드시 밝혀야 하고,")
        print("      통학로 측정(7장)은 직접 찍은 영상으로 해야 한다.")
        return 0

    cfg = load_config(args)
    if args.name not in dataset.DATASETS:
        raise SystemExit(f"모르는 데이터셋이다: {args.name}  (run.py fetch --list 로 목록 확인)")
    info = dataset.DATASETS[args.name]
    data_dir = Path(args.out) if args.out else ROOT / "datasets" / args.name
    patch_dir = Path(args.patches) if args.patches else ROOT / f"patches_{args.name}"

    print(f"공개 노면 사진 데이터셋: {args.name}")
    dataset.fetch(args.name, data_dir, limit=args.limit)

    if args.no_patches:
        return 0

    print(f"\n사진마다 5-2 · 5-3을 돌려 학습 조각을 만든다 "
          f"(k={cfg.k}, θ={cfg.theta}, 최소 {cfg.min_cells}칸)")
    print("  정답과 많이 겹친 덩어리는 손상, 거의 안 겹친 덩어리는 착각으로 매긴다.")
    stats = dataset.make_patches(
        data_dir, patch_dir, patch=cfg.patch, width=args.width, height=args.width,
        k=cfg.k, theta=cfg.theta, min_cells=cfg.min_cells,
        damage_overlap=args.damage_overlap, decoy_overlap=args.decoy_overlap,
        decoy_margin=args.decoy_margin, top_cut=args.top_cut,
        close_holes=cfg.close_holes, info=info)
    (patch_dir / "SOURCE.txt").write_text(
        (data_dir / "SOURCE.txt").read_text(encoding="utf-8"), encoding="utf-8")

    if stats.damage == 0 or stats.decoy == 0:
        print("\n한쪽이 0개다. θ를 조금 낮추거나(--theta) 최소 칸 수를 줄여 보라(--min-cells).")
        return 1

    print(f"\n조각을 저장했다: {patch_dir}")
    print(f"  {patch_dir / 'damage'}      손상 {stats.damage}개")
    print(f"  {patch_dir / 'not_damage'}  착각 {stats.decoy}개")
    print("\npng를 몇 장 열어 보고 잘못 매겨진 것이 있으면 손으로 옮긴 뒤 학습한다.")
    print(f"  python run.py train --from {patch_dir}")
    return 0


# ---------------------------------------------------------------------------
# photos - 직접 찍은 정지 사진에서 찾고, 정답이 있으면 채점한다
# ---------------------------------------------------------------------------

def _photo_settings(args) -> "dataset.PhotoSettings":
    s = dataset.PhotoSettings()
    for name in ("width", "k", "theta", "min_frac", "top_cut"):
        v = getattr(args, name, None)
        if v is not None:
            setattr(s, name, v)
    return s


def _auc(scores, truth):
    order = np.argsort(scores)
    ranks = np.empty(len(scores), float)
    ranks[order] = np.arange(1, len(scores) + 1)
    pos, neg = int(truth.sum()), int((~truth).sum())
    if not pos or not neg:
        return float("nan")
    return (ranks[truth].sum() - pos * (pos + 1) / 2) / (pos * neg)


def cmd_photos(args) -> int:
    import cv2
    import json as _json

    s = _photo_settings(args)
    model = args.model or ROOT / "model" / "judge_ours.npz"
    if not Path(model).exists():
        model = ROOT / "model" / "judge_real.npz"
    judge = classify.LinearJudge.load(model)
    labels = _json.loads(Path(args.labels).read_text(encoding="utf-8")) if args.labels else None
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    photos = [p for p in sorted(Path(args.folder).iterdir())
              if p.suffix.lower() in (".jpg", ".jpeg", ".png")]
    print(f"사진 {len(photos)}장 · 판정기 {Path(model).name} ({judge.describe_input()}, "
          f"기준값 {judge.threshold:+.3f})")
    print(f"  배운 것: {judge.source[:110]}")
    print(f"  후보 설정: 격자 {s.width}칸 · k={s.k} · θ={s.theta} · "
          f"최소 크기 사진의 {s.min_frac * 100:.2f}% · 위 {s.top_cut * 100:.0f}% 제외\n")

    normal = set(labels.get("normal_photos", [])) if labels else set()
    potholes = set(labels.get("pothole_photos", [])) if labels else set()
    lab_of = {}
    if labels:
        lab_of.update({k: True for k in labels.get("damage", [])})
        lab_of.update({k: False for k in labels.get("not_damage", [])})

    rows, cand_z, cand_truth, cand_pred, blocks = [], [], [], [], []
    for p in photos:
        num = dataset.photo_number(p)
        C, blobs, (W, H) = dataset.photo_candidates(p, s)
        img = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)
        disp = cv2.resize(img, (960, int(img.shape[0] * 960 / img.shape[1])))
        fx, fy = 960 / W, disp.shape[0] / H

        hits = 0
        for n, b in enumerate(blobs, start=1):
            patch = classify.extract_patch(C, b.center_row, b.center_col, 24)
            dmg, z = judge.judge_patch(patch)
            hits += dmg
            key = f"{num}-{n}" if num is not None else None
            if key in lab_of:
                cand_z.append(z); cand_truth.append(lab_of[key]); cand_pred.append(dmg)
            elif num in normal:                   # 정상 사진의 후보는 모두 착각
                cand_z.append(z); cand_truth.append(False); cand_pred.append(dmg)
            color = (40, 40, 230) if dmg else (230, 160, 40)
            p0 = (int(b.col_min * fx), int(b.row_min * fy))
            p1 = (int((b.col_max + 1) * fx), int((b.row_max + 1) * fy))
            cv2.rectangle(disp, p0, p1, color, 3)
            cv2.putText(disp, f"{n}", (p0[0] + 4, p0[1] + 22), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, color, 2, cv2.LINE_AA)

        verdict = "포트홀 있음" if hits else "깨끗함"
        truth = ("정상" if num in normal else "포트홀" if num in potholes else "-")
        ok = "" if truth == "-" else ("O" if (hits > 0) == (truth == "포트홀") else "X")
        rows.append((p.name, num, truth, len(blobs), hits, verdict, ok))
        out_png = out / f"{p.stem}.png"
        report.write_png(out_png, cv2.cvtColor(disp, cv2.COLOR_BGR2RGB))
        thumb = cv2.resize(disp, (480, int(disp.shape[0] * 480 / 960)))
        tag = f"{'✔' if ok == 'O' else '✘' if ok == 'X' else ''}"
        blocks.append(
            f'<div class="shot"><img src="{report.data_uri(cv2.cvtColor(thumb, cv2.COLOR_BGR2RGB))}">'
            f'<div class="cap"><b>{p.name}</b> {tag}<br>정답 {truth} · 판정 <b>{verdict}</b>'
            f' · 후보 {len(blobs)} · 손상 {hits}</div></div>')

    print(f"{'사진':<26}{'정답':<6}{'후보':>5}{'손상':>5}  판정")
    for name, num, truth, n, hits, verdict, ok in rows:
        print(f"{name[:25]:<26}{truth:<6}{n:>5}{hits:>5}  {verdict} {ok}")

    summary = []
    if labels:
        pot = [r for r in rows if r[2] == "포트홀"]
        nor = [r for r in rows if r[2] == "정상"]
        found = sum(r[4] > 0 for r in pot)
        clean = sum(r[4] == 0 for r in nor)
        summary.append(f"포트홀 사진 {len(pot)}장 중 {found}장에서 찾음 · "
                       f"정상 사진 {len(nor)}장 중 {clean}장을 깨끗하다고 함")
        if cand_truth:
            t_ = np.array(cand_truth); p_ = np.array(cand_pred)
            tp = int((t_ & p_).sum()); fp = int((~t_ & p_).sum()); fn = int((t_ & ~p_).sum())
            summary.append(f"정답 있는 후보 {len(t_)}개: AUC {_auc(np.array(cand_z), t_):.2f} · "
                           f"재현율 {tp / max(tp + fn, 1) * 100:.0f}% · "
                           f"정밀도 {tp / max(tp + fp, 1) * 100:.0f}%")
        if "이 사진으로 배운" in judge.source or "직접 찍은" in judge.source:
            summary.append("[주의] 이 판정기는 바로 이 사진들로 배웠다. 위 점수는 '외운 점수'라 "
                           "실제 실력보다 높다. 정직한 점수는 run.py train 의 '한 자리씩 빼고' 결과를 본다.")
        print()
        for line in summary:
            print(line)

    html_path = report.write_simple_html(
        out / "photos.html", "직접 찍은 사진 판정 결과",
        [f"판정기 {Path(model).name} · {judge.describe_input()}",
         "빨간 상자 = 손상으로 판정, 파란 상자 = 착각으로 판정"] + summary,
        ['<div class="gallery">' + "".join(blocks) + "</div>"],
        ["프로그램은 틀릴 수 있다. 신고 전에 사람이 직접 확인한다."])
    print(f"\n저장: {html_path}  (사진마다 상자 그린 png 도 {out} 에)")
    return 0


def cmd_photopatches(args) -> int:
    import json as _json
    s = _photo_settings(args)
    labels = _json.loads(Path(args.labels).read_text(encoding="utf-8"))
    out = Path(args.out)
    print(f"직접 찍은 사진으로 학습 조각을 만든다: {args.folder}")
    stats = dataset.make_patches_from_labels(args.folder, labels, out, s)
    (out / "SOURCE.txt").write_text(
        "이 조각은 사용자가 직접 찍은 통학로 사진에서 만든 것이다.\n\n"
        f"{Path(args.folder).resolve()}/ (직접 찍은 사진 {stats.images}장)\n"
        f"  정답: {Path(args.labels).resolve()}\n", encoding="utf-8")
    print(f"  손상 {stats.damage}개 · 착각 {stats.decoy}개 -> {out}")
    print(f"\n학습:  python run.py train --from {out} patches_public ... --weight {out.name}=40")
    return 0


# ---------------------------------------------------------------------------
# train - 5-6 판정기 학습
# ---------------------------------------------------------------------------

def cmd_train(args) -> int:
    cfg = load_config(args)

    import datetime as _dt
    today = _dt.date.today().isoformat()

    mode = args.features
    groups = None
    if args.from_dir:
        patches, t, kinds, groups = load_labeled_patches(args.from_dir, cfg.patch)
        origin = " / ".join(o for o in (read_source_note(d) for d in args.from_dir) if o)
        where = ", ".join(str(Path(d).resolve()) for d in args.from_dir)
        source = (f"실제 노면 사진에서 꺼낸 조각 {len(t)}개 ({where}, {today})"
                  + (f" · 사진 출처: {origin}" if origin else ""))
        print(f"조각 {len(t)}개를 읽었다 "
              f"(손상 {int((t > 0).sum())}개, 착각 {int((t < 0).sum())}개)")
        if origin:
            print(f"  사진 출처: {origin}")
        if groups:
            print(f"  사진 {len(set(groups))}장에서 나온 조각이다")
    else:
        print("연습용 조각을 만들어 학습한다 (실제 데이터는 --from 폴더 로 넣는다).")
        patches, t, kinds = synth.make_training_patches(n_per_kind=args.per_kind,
                                                        patch=cfg.patch, seed=args.seed,
                                                        vectorize=False)
        source = (f"연습용 합성 조각 {len(t)}개 (실제 촬영 사진 아님, "
                  f"seed={args.seed}, {today})")
        print(f"  조각 {len(t)}개 (종류 {len(set(kinds))}가지, "
              f"손상 {int((t > 0).sum())}개, 착각 {int((t < 0).sum())}개)")
        print("  [주의] 이것은 수식으로 그린 연습용 조각이다. 실제 노면 사진이 아니다.")

    # 조각 -> 판정기 입력 벡터. "raw"는 계획서 원형(576칸 그대로),
    # "texture"는 위치와 상관없는 질감 · 모양 수 11개(classify.texture_features 설명 참고).
    X = np.vstack([classify.patch_vector(p, mode)[None, :] for p in patches])
    print("  입력 방식: " + ("질감·모양 특징" if mode == "texture" else "조각 그대로")
          + f" {X.shape[1]}개")

    if len(t) < 20:
        print("조각이 너무 적다. 한 종류에 20개 이상 모아야 쓸 만해진다.")
        return 1
    if (t > 0).sum() == 0 or (t < 0).sum() == 0:
        print("손상과 착각이 모두 있어야 학습할 수 있다.")
        return 1

    weights = parse_weights(args.weight)
    if args.eval_on:
        return train_eval_on(args, cfg, mode, X, t, groups, weights, source)

    # 먼저 나눈 뒤에 개수를 맞춘다. 순서가 반대면 같은 조각이 학습과 시험에
    # 모두 들어가 "처음 보는 조각" 정확도가 실제보다 높게 나온다.
    # 번호로 나눠야 안쪽에서 한 번 더 나눌 때도 사진 묶음을 따라갈 수 있다.
    i_train, i_test = classify.split_indices(len(t), args.test_ratio, args.seed, groups)
    if groups:
        print("  사진 단위로 나눴다 (같은 사진의 조각은 한쪽에만 들어간다)")
    print(f"  학습 {len(i_train)}개 · 처음 보는 조각 {len(i_test)}개")

    # 기준값(z를 얼마보다 크면 손상으로 볼지)을 고르려면 학습 쪽에서 한 번 더
    # 떼어 내야 한다. 이때도 사진 단위로 나눠야 한다. 같은 사진이 섞이면
    # 고른 기준값이 처음 보는 사진에서는 맞지 않는다.
    i_val = None
    if args.tune_threshold and len(i_train) >= 80:
        sub_groups = [groups[i] for i in i_train] if groups else None
        a, b = classify.split_indices(len(i_train), 0.25, args.seed + 7, sub_groups)
        i_val, i_train = i_train[b], i_train[a]
        print(f"  그중 {len(i_val)}개는 기준값 고르는 데 따로 둔다"
              + (" (사진 단위)" if sub_groups else ""))

    judge = classify.LinearJudge.zeros(cfg.patch, mode=mode)
    judge.fit_scale(X[i_train])             # 눈금은 학습 조각으로만 맞춘다
    X = judge.prepare(X)

    Xtr, ttr = X[i_train], t[i_train]
    Xte, tte = X[i_test], t[i_test]
    Xval = X[i_val] if i_val is not None else None
    tval = t[i_val] if i_val is not None else None

    if args.from_dir and not args.no_balance:
        before = len(ttr)
        Xtr, ttr, _ = balance_classes(Xtr, ttr, None, seed=args.seed)
        print(f"  학습 쪽만 개수를 맞춰 {before} -> {len(ttr)}개 "
              f"(손상 {int((ttr > 0).sum())}개, 착각 {int((ttr < 0).sum())}개)")
    print(f"\n경사하강법으로 가중치 {len(judge.w)}개를 찾는다 "
          f"(eta = {args.eta}, {args.epochs}번 되풀이)")
    judge.train(Xtr, ttr, eta=args.eta, epochs=args.epochs, lam=args.lam,
                seed=args.seed, verbose=True)
    if judge.eta_used != args.eta:
        print(f"  실제로 쓴 학습률: {judge.eta_used}")

    exact, approx = judge.check_gradient(Xtr, ttr, index=0, h=1e-5)
    scale = max(abs(exact), abs(approx), 1e-12)
    same = abs(exact - approx) / scale < 0.05
    print(f"\n기울기 확인 (첫 번째 가중치): 정리해서 구한 값 {exact:+.8f} · "
          f"계획서의 [L(w+h)-L(w)]/h {approx:+.8f}")
    if same:
        print("  두 값이 같다. 손실이 가중치에 대한 이차함수라는 것이 확인된다.")
    else:
        print("  두 값이 어긋난다. h를 더 작게 해서 다시 확인해 볼 것.")

    if Xval is not None and len(tval) >= 20:
        thr = judge.tune_threshold(Xval, tval)
        print(f"\n기준값을 {thr:+.3f} 로 골랐다 (따로 둔 {len(tval)}개로 고름).")
        print("  계획서 5-6은 z > 0 이지만, 실제 사진에서는 0이 너무 엄해")
        print("  진짜 포트홀을 절반 넘게 버렸다. --no-tune-threshold 로 끌 수 있다.")

    # 정확도만 보면 속는다. 아무것도 안 하는 두 경우와 함께 본다.
    damage_rate = float((tte > 0).mean())
    print(f"\n처음 보는 조각 {len(tte)}개로 재어 본다 "
          f"(그중 실제 손상 {damage_rate * 100:.0f}%)\n")
    print(f"  {'방법':<28}{'정확도':>8}{'재현율':>8}{'정밀도':>8}{'F1':>7}")
    print("  " + "-" * 59)
    print(f"  {'전부 착각 (아무것도 안 찾음)':<28}"
          f"{(1 - damage_rate) * 100:>7.1f}%{0:>7.0f}%{0:>7.0f}%{0.0:>7.2f}")
    print(f"  {'판정기 없음 (후보 전부 통과)':<28}"
          f"{damage_rate * 100:>7.1f}%{100:>7.0f}%{damage_rate * 100:>7.0f}%"
          f"{2 * damage_rate / (1 + damage_rate):>7.2f}")
    r = judge.report(Xte, tte)
    print(f"  {'5-6 판정기':<28}{r['accuracy'] * 100:>7.1f}%"
          f"{r['recall'] * 100:>7.0f}%{r['precision'] * 100:>7.0f}%{r['f1']:>7.2f}")
    print(f"\n  학습한 조각 정확도 {judge.accuracy(Xtr, ttr) * 100:.1f}%")
    print("  틀린 내용:")
    for key, value in judge.confusion(Xte, tte).items():
        print(f"    {key}: {value}개")

    no_judge_f1 = 2 * damage_rate / (1 + damage_rate)
    if r["f1"] <= no_judge_f1:
        print("\n  [주의] 판정기를 쓴 쪽이 안 쓴 쪽보다 낫지 않다. 조각을 더 모으거나")
        print("         잘못 매겨진 조각이 없는지 png를 직접 확인해 보는 것이 좋다.")

    if kinds is not None and len(kinds) == len(t):
        print("\n어떤 착각이 가장 많이 틀리는가 (계획서 5-6 마지막 문단):")
        wrong = {}
        pred = judge.scores(X) > judge.threshold
        truth = t > 0
        for kind, p, g in zip(kinds, pred, truth):
            wrong.setdefault(kind, [0, 0])
            wrong[kind][1] += 1
            if p != g:
                wrong[kind][0] += 1
        for kind, (bad, total) in sorted(wrong.items(), key=lambda kv: -kv[1][0] / kv[1][1]):
            name = synth.KIND_LABEL_KO.get(kind, kind)
            print(f"    {name:8s} {bad:3d}/{total:3d} 틀림 ({bad / total * 100:4.1f}%)")

    out = Path(args.out)
    judge.save(out, source=source)
    print(f"\n판정기를 저장했다: {out}")
    print(f"  배운 것: {source}")
    show_weights(judge, cfg, out)
    return 0


def show_weights(judge, cfg, out: Path) -> None:
    """가중치를 보여 준다. raw 는 24x24로 접은 그림, texture 는 특징별 크기 순으로."""
    if judge.mode == "texture":
        print("\n가중치 (양수 = 손상 쪽, 음수 = 착각 쪽, 큰 것부터):")
        for name, w in sorted(zip(classify.TEXTURE_NAMES, judge.w), key=lambda kv: -abs(kv[1])):
            print(f"   {name:<14} {w:+.3f}")
        return
    fig_dir = out.parent / "figures"
    report.write_png(fig_dir / "weight_map.png",
                     report.upscale(report.heat_to_rgb(judge.weight_map()), 8))
    print(f"가중치를 다시 {cfg.patch}x{cfg.patch}로 접은 지도: {fig_dir / 'weight_map.png'}")


def parse_weights(items) -> dict[str, int]:
    """--weight patches_ours=40 처럼 '폴더 이름=배수' 를 읽는다."""
    out = {}
    for item in items or []:
        name, _, n = item.partition("=")
        out[Path(name).name] = max(1, int(n or 1))
    return out


def _fit_one(X, t, groups, mode, args, seed, weights):
    """눈금 맞추기 -> 가중치 배수만큼 늘리기 -> 개수 맞추기 -> 학습 -> 기준값(학습 쪽에서)."""
    judge = classify.LinearJudge.zeros(24, mode=mode)
    judge.fit_scale(X)
    Xp = judge.prepare(X)
    if weights and groups is not None:
        reps = np.array([weights.get(g.split("/")[0], 1) for g in groups])
        idx = np.repeat(np.arange(len(t)), reps)
        Xw, tw = Xp[idx], t[idx]
    else:
        Xw, tw = Xp, t
    if not args.no_balance:
        Xw, tw, _ = balance_classes(Xw, tw, None, seed=seed)
    judge.train(Xw, tw, eta=args.eta, epochs=args.epochs, lam=args.lam, seed=seed)
    if args.tune_threshold:
        judge.tune_threshold(Xp, t)
    return judge


def train_eval_on(args, cfg, mode, X, t, groups, weights, source) -> int:
    """--eval-on 폴더의 '자리'를 하나씩 빼고 배워서, 뺀 자리로 잰다.

    직접 찍은 사진처럼 자리 수가 적을 때는 한 번 나누기(25%)로 재면 시험 자리가
    두세 개뿐이라 점수가 크게 흔들린다. 한 자리씩 다 빼 보면 모든 자리가 한 번씩
    '처음 보는 자리'가 된다. 다른 폴더(공개 데이터 등)는 늘 학습에만 쓴다.
    """
    target = Path(args.eval_on).name
    in_target = np.array([g.split("/")[0] == target for g in groups])
    if not in_target.any():
        raise SystemExit(f"--eval-on {target}: 그 폴더의 조각이 --from 에 없다.")
    spots = sorted({g for g, keep in zip(groups, in_target) if keep})
    print(f"\n{target} 의 자리 {len(spots)}곳을 하나씩 빼고 배워서 뺀 자리로 잰다"
          + (f" (가중치 {weights})" if weights else ""))

    z = np.full(len(t), np.nan)
    pred = np.zeros(len(t), dtype=bool)
    garr = np.array(groups)
    for n, spot in enumerate(spots, start=1):
        held = garr == spot
        j = _fit_one(X[~held], t[~held], [g for g, h in zip(groups, held) if not h],
                     mode, args, args.seed, weights)
        zs = j.scores(j.prepare(X[held]))
        z[held] = zs
        pred[held] = zs > j.threshold
        print(f"  {n:>2}/{len(spots)} {spot.split('/')[-1]:<14} 조각 {int(held.sum()):>3}개 · "
              f"맞음 {int((pred[held] == (t[held] > 0)).sum())}/{int(held.sum())}", flush=True)

    m = in_target
    truth = t[m] > 0
    p = pred[m]
    tp = int((p & truth).sum()); fp = int((p & ~truth).sum()); fn = int((~p & truth).sum())
    rate = float(truth.mean())
    rec, pre = tp / max(tp + fn, 1), tp / max(tp + fp, 1)
    f1 = 2 * pre * rec / max(pre + rec, 1e-9)
    print(f"\n{target} 조각 {int(m.sum())}개 (손상 {int(truth.sum())} · 착각 {int((~truth).sum())})")
    print(f"  {'방법':<28}{'정확도':>8}{'재현율':>8}{'정밀도':>8}{'F1':>7}")
    print("  " + "-" * 59)
    print(f"  {'판정기 없음 (후보 전부 통과)':<28}{rate * 100:>7.1f}%{100:>7.0f}%"
          f"{rate * 100:>7.0f}%{2 * rate / (1 + rate):>7.2f}")
    print(f"  {'5-6 판정기 (한 자리씩 빼고)':<28}{float((p == truth).mean()) * 100:>7.1f}%"
          f"{rec * 100:>7.0f}%{pre * 100:>7.0f}%{f1:>7.2f}   AUC {_auc(z[m], truth):.2f}")

    final = _fit_one(X, t, groups, mode, args, args.seed, weights)
    out = Path(args.out)
    final.save(out, source=source + (f" · 가중치 {weights}" if weights else ""))
    print(f"\n전부 써서 다시 배운 판정기를 저장했다: {out}  (기준값 {final.threshold:+.3f})")
    print(f"  배운 것: {final.source[:150]}")
    show_weights(final, cfg, out)
    return 0


def read_source_note(root: Path) -> str:
    """조각 폴더에 사진 출처가 적혀 있으면 한 줄로 돌려준다.

    공개 데이터셋에서 만든 조각이면 run.py fetch 가 SOURCE.txt 를 남겨 둔다.
    그 출처가 학습된 판정기 파일에까지 따라가야 보고서에 정확히 적을 수 있다.
    """
    # 반드시 그 조각 폴더(또는 바로 위 폴더)의 SOURCE.txt 만 본다. 다른 데이터셋의
    # 출처를 끌어오면 보고서에 엉뚱한 출처를 적게 된다.
    for folder in (Path(root), Path(root).parent):
        for name in ("SOURCE.txt", "출처.txt"):
            path = folder / name
            if not path.exists():
                continue
            for line in path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if "/" in line and not line.startswith(("이 ", "보고서")):
                    return line
    return ""


def balance_classes(X: np.ndarray, t: np.ndarray, kinds, seed: int = 0):
    """손상과 착각의 개수를 맞춘다.

    한쪽이 훨씬 많으면 판정기가 "전부 그쪽"이라고 답하기만 해도 정확도가 높게
    나와서, 적은 쪽을 놓치는 방향으로 치우친다. 그래서 적은 쪽 조각을 여러 번
    써서 개수를 맞춘다(연습용 조각을 만들 때와 같은 생각이다).
    """
    rng = np.random.default_rng(seed)
    pos = np.flatnonzero(t > 0)
    neg = np.flatnonzero(t < 0)
    if len(pos) == 0 or len(neg) == 0:
        return X, t, kinds

    short, long_ = (pos, neg) if len(pos) < len(neg) else (neg, pos)
    extra = rng.choice(short, size=len(long_) - len(short), replace=True)
    order = np.concatenate([pos, neg, extra])
    rng.shuffle(order)
    kinds_out = [kinds[i] for i in order] if kinds is not None else None
    return X[order], t[order], kinds_out


_SOURCE_IMAGE = re.compile(r"^(.*?)_[rf]\d")


def load_labeled_patches(root: Path, patch: int):
    """손으로 분류한 조각 폴더를 읽는다. (X, 정답, 종류, 사진번호)

        root/damage/*.npy      또는 *.png   -> 손상 (+1)
        root/not_damage/*.npy  또는 *.png   -> 착각 (-1)

    조각 이름은 "0007_r103c088" 처럼 앞에 어느 사진에서 나왔는지가 붙어 있다.
    그 번호를 함께 돌려주면, 정확도를 잴 때 같은 사진의 조각이 학습과 시험에
    나뉘어 들어가는 일을 막을 수 있다.
    """
    roots = [Path(r) for r in (root if isinstance(root, (list, tuple)) else [root])]
    pairs = [("damage", 1.0), ("not_damage", -1.0)]
    patches, labels, kinds, groups = [], [], [], []

    for root in roots:
        # 묶음 파일(patches.npz)이 있으면 그것을 쓴다 — 작은 파일 수만 개를 여는 것보다
        # 훨씬 빠르다. 손으로 damage/ not_damage/ 를 고쳤다면 묶음을 지우거나
        # run.py pack 으로 다시 묶어야 고친 것이 반영된다.
        packed = dataset.load_pack(root)
        if packed is not None:
            for arr, lab, name in zip(*packed):
                patches.append(arr)
                labels.append(float(lab))
                kinds.append(name.split("/")[0])
                m = _SOURCE_IMAGE.match(name.split("/")[-1])
                groups.append(f"{root.name}/{m.group(1) if m else name}")
            continue
        for folder, label in pairs:
            d = root / folder
            if not d.exists():
                raise SystemExit(f"폴더가 없다: {d}\n"
                                 f"  run.py label 또는 fetch 로 만든 조각 폴더를 주어야 한다.")
            # npy(실제 숫자)가 있으면 그것만 쓴다. png는 눈으로 보려고 같이 저장한
            # 것이라, 둘 다 읽으면 같은 조각이 두 번 들어간다.
            npys = sorted(d.glob("*.npy"))
            have = {p.stem for p in npys}
            files = npys + [p for p in sorted(d.glob("*.png")) if p.stem not in have]
            for f in files:
                arr = _read_patch(f, patch)
                if arr is None:
                    continue
                patches.append(arr)
                labels.append(label)
                kinds.append(folder)
                m = _SOURCE_IMAGE.match(f.stem)
                # 폴더가 다르면 같은 사진 번호라도 다른 사진이다
                groups.append(f"{root.name}/{m.group(1) if m else f.stem}")

    if not patches:
        raise SystemExit(f"{roots} 안에서 조각을 찾지 못했다.")
    return patches, np.array(labels), kinds, groups


def _read_patch(path: Path, patch: int) -> np.ndarray | None:
    if path.suffix == ".npy":
        arr = np.load(path).astype(np.float64)
    else:
        try:
            import cv2
            img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        except ImportError:
            return None
        if img is None:
            return None
        arr = img.astype(np.float64) / 255.0
    if arr.shape != (patch, patch):
        arr = matrixops.box_downscale(arr, patch, patch) if arr.shape[0] >= patch else None
    return arr


# ---------------------------------------------------------------------------
# roi - 보행 구간 꼭짓점 정하기
# ---------------------------------------------------------------------------

def cmd_roi(args) -> int:
    cfg = load_config(args)
    frame = video.first_frame(args.video, at_sec=args.at)
    C = matrixops.to_gray_matrix(frame.rgb, cfg.grid_width, cfg.grid_height)
    reg = cfg.region()

    out = Path(args.out)
    picture = report.matrix_to_rgb(C)
    picture = report.tint(picture, reg.mask(cfg.grid_height, cfg.grid_width),
                          (90, 210, 130), 0.28)
    picture = report.draw_region_outline(picture, reg, (40, 220, 110))
    # 눈금: 0.1 간격으로 테두리에 점을 찍어 꼭짓점 좌표를 읽기 쉽게 한다
    for frac in np.arange(0.1, 1.0, 0.1):
        c = int(frac * (cfg.grid_width - 1))
        r = int(frac * (cfg.grid_height - 1))
        picture[0:3, c] = (255, 220, 0)
        picture[cfg.grid_height - 3:, c] = (255, 220, 0)
        picture[r, 0:3] = (255, 220, 0)
        picture[r, cfg.grid_width - 3:] = (255, 220, 0)

    report.write_png(out, report.upscale(picture, max(cfg.upscale, 4)))
    print(f"{args.at}초 프레임에 지금 설정의 보행 구간을 칠해 저장했다: {out}")
    print("테두리 노란 눈금은 0.1 간격이다. 초록 사다리꼴이 보행로와 맞지 않으면")
    print('  --roi "u,v u,v u,v u,v" 로 네 꼭짓점을 고쳐 다시 확인한다.')
    print("\n지금 설정:")
    print(f"  꼭짓점(0~1): {cfg.roi}")
    for line in reg.describe():
        print(f"  {line}")
    Z = reg.mask(cfg.grid_height, cfg.grid_width)
    print(f"  구간 안 칸 수 n(Z) = {area_mod.count_in(Z)} "
          f"(전체 {cfg.grid_width * cfg.grid_height}칸의 "
          f"{area_mod.count_in(Z) / (cfg.grid_width * cfg.grid_height) * 100:.1f}%)")
    near_row = max(v[1] for v in reg.vertices)      # 사진 아래쪽 = 가까운 쪽
    far_row = min(v[1] for v in reg.vertices)
    near_span = reg.row_span(near_row)
    far_span = reg.row_span(far_row)
    print(f"  행마다의 폭: 가까운 행({near_row:.0f}행) {near_span:.1f}칸 → "
          f"칸 하나 {cfg.real_width_m / max(near_span, 1e-9):.3f} m, "
          f"먼 행({far_row:.0f}행) {far_span:.1f}칸 → "
          f"칸 하나 {cfg.real_width_m / max(far_span, 1e-9):.3f} m")
    if far_span > 0:
        print(f"  먼 행의 칸은 가까운 행보다 {near_span / far_span:.1f}배 넓다 (5-5의 원근 보정)")

    persp = reg.perspective(cfg.grid_height, cfg.real_width_m, cfg.real_length_m)
    if persp is not None:
        print(f"  {persp.describe()}")
    else:
        print("  두 변이 나란해 소실점이 없다(바로 위에서 내려찍은 사진). "
              "넓이는 5-5의 방법으로만 잰다.")

    margin = cfg.k / 2 * cfg.real_width_m / max(far_span, 1e-9)
    print(f"\n주의: 주변 평균 B는 {cfg.k}x{cfg.k}칸의 평균이므로, 밝은 페인트 선이나")
    print(f"      연석의 밝기가 옆으로 {cfg.k // 2}칸까지 번져 들어온다. 가장 먼 행에서")
    print(f"      그 {cfg.k // 2}칸은 땅에서 약 {margin:.2f} m다. 구간의 좌우 경계를 페인트 선에서")
    print(f"      {margin:.2f} m 이상 떨어뜨려 잡아야 길 양옆이 통째로 손상으로 잡히지 않는다.")
    return 0


# ---------------------------------------------------------------------------
# sweep - 실험 1
# ---------------------------------------------------------------------------

def cmd_sweep(args) -> int:
    cfg = load_config(args)
    ks = [int(v) for v in args.ks.split(",")]
    thetas = [float(v) for v in args.thetas.split(",")]

    frame = video.first_frame(args.video, at_sec=args.at)
    C = matrixops.to_gray_matrix(frame.rgb, cfg.grid_width, cfg.grid_height)
    reg = cfg.region()
    Z = reg.mask(cfg.grid_height, cfg.grid_width)
    n_z = area_mod.count_in(Z)

    print(f"실험 1. {args.at}초 프레임에서 k와 theta를 바꿔 본다 "
          f"(구간 안 {n_z}칸)\n")
    print(f"{'k':>4} {'theta':>6} {'전체 1의 칸':>11} {'구간 안 1의 칸':>13} "
          f"{'비율 r':>8} {'덩어리':>7} {'가장 큰 덩어리':>13}")
    print("-" * 72)

    rows = []
    out_dir = Path(args.out)
    for k in ks:
        B = matrixops.local_mean(C, k)
        D = matrixops.difference(B, C)
        for theta in thetas:
            M = matrixops.damage_mask(D, theta)
            if cfg.close_holes:
                M = components.close_small_holes(M, cfg.close_holes)
            ZM = area_mod.intersect(Z, M)
            blobs = components.find_blobs(ZM, min_cells=cfg.min_cells)
            n_zm = area_mod.count_in(ZM)
            biggest = blobs[0].n_cells if blobs else 0
            print(f"{k:>4} {theta:>6.2f} {int(M.sum()):>11} {n_zm:>13} "
                  f"{n_zm / max(n_z, 1):>8.4f} {len(blobs):>7} {biggest:>13}")
            rows.append({"k": k, "theta": theta, "n_ones_all": int(M.sum()),
                         "n_ones_in_zone": n_zm, "ratio": round(n_zm / max(n_z, 1), 5),
                         "blobs": len(blobs), "biggest_blob": biggest})
            if args.save_images:
                report.write_png(out_dir / f"M_k{k}_t{theta:g}.png",
                                 report.upscale(report.matrix_to_rgb(ZM, 0, 1), 3))

    report.write_sweep_csv(out_dir / "sweep.csv", rows)
    print(f"\n표를 저장했다: {out_dir / 'sweep.csv'}")
    print("계획서 실험 1처럼, theta를 올리면 1이 되는 칸 수가 줄어든다.")
    print("페인트 선과 그림자 경계가 잘못 잡히지 않으면서 포트홀이 빠지지 않는 값을 고른다.")

    if args.save_images:
        report.write_png(out_dir / "C_gray.png", report.upscale(report.matrix_to_rgb(C), 3))
        B = matrixops.local_mean(C, cfg.k)
        report.write_png(out_dir / "B_localmean.png",
                         report.upscale(report.matrix_to_rgb(B), 3))
        report.write_png(out_dir / "D_difference.png",
                         report.upscale(report.heat_to_rgb(matrixops.difference(B, C)), 3))
        print(f"C · B · D 그림도 {out_dir} 에 저장했다.")
    return 0


# ---------------------------------------------------------------------------
# detect - 본 작업
# ---------------------------------------------------------------------------

def cmd_detect(args) -> int:
    cfg = load_config(args)
    out_dir = Path(args.out)
    video_path = Path(args.video)

    print(f"영상을 분석한다: {video_path}")
    judge = load_judge(args.model, cfg)
    if judge is not None:
        print(f"  판정기: {args.model or ROOT / 'model' / 'judge.npz'} "
              f"(조각 {judge.patch}x{judge.patch})")
        print(f"    배운 것: {judge.source or '알 수 없음'}")
        if "합성" in judge.source or "알 수 없음" in judge.source:
            print("    [주의] 실제 노면 사진으로 배운 판정기가 아니다. 실제 영상에서는")
            print("           run.py label 로 조각을 꺼내 손으로 분류한 뒤 다시 학습해야 한다.")

    locator = resolve_gps(args, video_path)

    result = pipeline.run(video_path, cfg, out_dir, judge=judge, locator=locator,
                          session=args.session or video_path.stem,
                          max_frames=args.max_frames)

    print()
    counts = result.counts_by_risk()
    damage = [d for d in result.detections if d["kind"] != pipeline.KIND_WATER]
    water = [d for d in result.detections if d["kind"] == pipeline.KIND_WATER]
    print(f"찾은 손상 지점 {len(damage)}곳 "
          f"(우선신고 {counts['우선신고']} · 주의 {counts['주의']} · 기록 {counts['기록']})"
          + (f" · 물 고임 후보 {len(water)}곳" if water else ""))
    print(f"손상 넓이 합계 {result.total_area():.3f} ㎡ · "
          f"우선 신고 대상 {result.priority_count()}곳")
    print()
    if result.detections:
        print(f"{'번호':<16}{'구분':<7}{'위험도':<9}{'넓이(㎡)':>9}{'칸':>6}"
              f"{'영상시각':>9}{'입사각':>7}  좌표")
        for d in result.detections:
            coord = (f"{d['lat']:.6f}, {d['lon']:.6f}"
                     if isinstance(d.get("lat"), float) else "좌표 없음")
            print(f"{d['id']:<16}{d['kind']:<7}{d['risk']:<9}{d['area_m2']:>9.3f}"
                  f"{d['cells']:>6}{d['time_sec']:>8.1f}초"
                  f"{d.get('incidence_deg', 0):>6.0f}°  {coord}")
    else:
        print("손상 후보가 없었다. theta를 조금 낮추거나(run.py sweep) 보행 구간을")
        print("다시 맞춰 보는 것이 좋다(run.py roi).")

    if water:
        print()
        print("물 고임 후보는 '주변보다 아주 밝은 곳'이다. 물이 고이면 수면이 하늘을")
        print("정반사해 포트홀이 밝게 찍히므로 5-3만으로는 놓친다(6-1). 다만 흰 페인트")
        print("선도 여기 걸릴 수 있으니, 편광 필터를 끼우고 다시 찍어 확인해야 한다(6-5).")
        print("물이 고인 곳은 바닥이 1/1.33배로 얕아 보이므로 넓이와 상관없이 우선 신고 대상이다(6-4).")

    print(f"\n결과를 저장했다:")
    print(f"  지도   {out_dir / 'map.html'}   <- 이 파일을 웹 브라우저로 열면 된다")
    print(f"  표     {out_dir / 'detections.csv'}")
    print(f"  사진   {out_dir / 'frames'}")
    print(f"  설정   {out_dir / 'config.used.json'}")
    return 0


# ---------------------------------------------------------------------------
# label - 실제 영상에서 학습용 조각 꺼내기
# ---------------------------------------------------------------------------

def cmd_label(args) -> int:
    cfg = load_config(args)
    cfg.use_judge = False
    out_dir = Path(args.out)
    unlabeled = out_dir / "unlabeled"
    unlabeled.mkdir(parents=True, exist_ok=True)
    (out_dir / "damage").mkdir(exist_ok=True)
    (out_dir / "not_damage").mkdir(exist_ok=True)

    reg = cfg.region()
    n = 0
    print(f"영상에서 손상 후보 조각을 꺼낸다: {args.video}")

    for frame in video.iter_frames(args.video, every_sec=cfg.sample_sec,
                                   max_frames=args.max_frames):
        C, B, D, M, Z, ZM = pipeline.analyze_frame(frame.rgb, cfg, reg)
        for blob in components.find_blobs(ZM, min_cells=cfg.min_cells):
            patch = classify.extract_patch(C, blob.center_row, blob.center_col, cfg.patch)
            name = f"f{frame.index:05d}_r{int(blob.center_row):03d}c{int(blob.center_col):03d}"
            np.save(unlabeled / f"{name}.npy", patch)
            report.write_png(unlabeled / f"{name}.png",
                             report.upscale(report.matrix_to_rgb(patch, 0.0, 1.0), 8))
            n += 1
            if args.limit and n >= args.limit:
                break
        if args.limit and n >= args.limit:
            break

    print(f"\n조각 {n}개를 꺼냈다: {unlabeled}")
    print("이제 손으로 분류한다.")
    print(f"  포트홀 · 균열이면  -> {out_dir / 'damage'} 로 옮긴다")
    print(f"  그림자 · 맨홀 뚜껑 · 낙엽 · 기름 얼룩이면 -> {out_dir / 'not_damage'} 로 옮긴다")
    print("  png 를 보고 판단하고, 같은 이름의 npy 를 함께 옮긴다(npy 가 실제 숫자다).")
    print(f"\n다 옮긴 뒤:  python run.py train --from {out_dir}")
    return 0


# ---------------------------------------------------------------------------
# track - 11장 확장 방향 ④ 주별 진행 추적
# ---------------------------------------------------------------------------

def cmd_track(args) -> int:
    cfg = load_config(args)
    weeks = {}
    if args.weeks:
        for pair in args.weeks.split(","):
            name, value = pair.split("=")
            weeks[name.strip()] = float(value)

    visits = tracking.load_sessions(args.sessions, weeks or None)
    print(f"측정 기록 {len(visits)}개를 읽었다 "
          f"({len({v.session for v in visits})}개 주차)")

    if args.spots:
        points = gps.from_csv(args.spots).fixes
        spots = tracking.group_spots_at(visits, points, max_m=args.radius)
        print(f"미리 정해 둔 {len(points)}지점에 배정했다 "
              f"({args.radius} m 안). 측정이 있는 지점 {len(spots)}곳\n")
    else:
        spots = tracking.group_spots(visits, radius_m=args.radius)
        print(f"같은 곳끼리 묶어 지점 {len(spots)}곳이 되었다 (반지름 {args.radius} m)\n")
    spots = tracking.classify_spots(spots, cfg.priority_area_m2,
                                    cfg.priority_slope_m2_week)

    print(f"{'지점':<8}{'주차':>5}{'최근 넓이':>11}{'기울기':>11}  위험도 · 근거")
    for spot in spots:
        print(f"{spot.name:<8}{len(spot.series()):>5}{spot.latest_area:>11.3f}"
              f"{spot.slope:>+11.3f}  {spot.risk} · {spot.reason}")

    out_dir = Path(args.out)
    csv_path = tracking.write_tracking_csv(out_dir / "tracking.csv", spots)
    html_path = tracking.write_tracking_html(out_dir / "tracking.html", spots)
    print(f"\n저장했다:\n  {html_path}   <- 웹 브라우저로 열면 된다\n  {csv_path}")

    priority = [s for s in spots if s.risk == "우선신고"]
    if priority:
        print(f"\n우선 신고 대상 {len(priority)}곳. 사진 · 위치 · 넓이 · 증가량을 정리해")
        print("안전신문고로 신고하고, 보수 여부를 다시 촬영해 확인한다.")
    return 0


# ---------------------------------------------------------------------------
# physics - 6장의 계산을 한 번에 (촬영 각도 정하기)
# ---------------------------------------------------------------------------

def cmd_physics(args) -> int:
    n = args.n
    theta_b = physics.brewster_angle(1.0, n)
    setup = physics.camera_setup(args.height, 1.0, n)

    print("6-1. 물이 고이면 왜 밝게 보이는가")
    print("  아스팔트는 거칠어 빛을 여러 방향으로 흩뿌리지만(난반사), 매끈한 수면은")
    print("  입사각과 반사각이 같은 정반사를 해서 하늘 빛을 한 방향으로 모아 보낸다.")
    print("  흐린 하늘은 아스팔트보다 열 배쯤 밝다. 그래서 수면이 하늘 빛을 몇 %만")
    print("  되돌려 보내도 어두운 포트홀 바닥보다 밝아질 수 있다.")
    print(f"  (빛의 세기로는 아스팔트 {physics.SKY_LINEAR / 10:.2f}, "
          f"하늘 {physics.SKY_LINEAR:.1f}로 잡았다)\n")

    print("6-2. 브루스터 각과 촬영 각도")
    print(f"  tan θB = n₂/n₁ = {n}/1.00  →  θB = {theta_b:.2f}°")
    print(f"  수직으로 들어올 때 반사율 ((n−1)/(n+1))² = {physics.normal_reflectance(1.0, n):.4f}"
          f"  (약 {physics.normal_reflectance(1.0, n) * 100:.0f}%)")
    rs, rp = physics.fresnel(theta_b, 1.0, n)
    print(f"  θB에서 반사율: 수평 진동 성분 {rs * 100:.1f}%,  수직 진동 성분 {rp * 100:.1f}%")
    print(f"  굴절각 {physics.refraction_angle(theta_b, 1.0, n):.2f}°  "
          f"→  반사광과 굴절광이 {theta_b + physics.refraction_angle(theta_b, 1.0, n):.0f}°로 수직")
    print(f"  {setup.describe()}")
    print(f"  (카메라 높이 {args.height} m × tan {theta_b:.0f}° "
          f"= {setup.distance_m:.2f} m 앞을 겨눈다)\n")

    print("  입사각에 따른 반사율과 편광도")
    print(f"    {'입사각':>7}{'거리(m)':>9}{'평균반사율':>11}{'수평 R_s':>10}{'수직 R_p':>10}{'편광도':>9}")
    for t in (0, 10, 20, 30, 40, round(theta_b, 1), 60, 70, 80, 85):
        t = float(t)
        d = args.height * math.tan(math.radians(t))
        rs, rp = physics.fresnel(t, 1.0, n)
        mark = "  ← 브루스터 각" if abs(t - theta_b) < 0.1 else ""
        print(f"    {t:>7.1f}{d:>9.2f}{(rs + rp) / 2:>11.4f}{rs:>10.4f}{rp:>10.4f}"
              f"{physics.polarization_degree(t, 1.0, n):>9.3f}{mark}")

    print("\n6-3. 말뤼스 법칙  I = I₀ cos²φ")
    print("    " + "   ".join(f"{a:g}°={v:.2f}" for a, v in physics.malus_table(1.0, 15.0)[:7]))

    print("\n6-4. 겉보기 깊이  h′ ≈ h / n")
    print(f"    {'실제 깊이':>10}{'보이는 깊이':>12}")
    for h in (3.0, 6.0, 9.0, 12.0):
        print(f"    {h:>8.0f} cm{physics.apparent_depth(h, n):>10.1f} cm")
    print(f"    실제 깊이 = 보이는 깊이 × {n}  →  보기에 4.5 cm면 실제로는 "
          f"{physics.real_depth(4.5, n):.1f} cm다.")

    print("\n6-5. 물이 고이면 5-3이 잡을 수 있는가 "
          f"(마른 바닥 {args.bottom}, 둘레 {args.around}, θ={args.theta or 0.11})")
    th = args.theta or 0.11
    print(f"    {'입사각':>7}{'거리(m)':>9}{'필터없음':>10}{'필터90°':>10}   5-3에 잡히나")
    for t in (30.0, 40.0, round(theta_b, 1), 60.0, 70.0, 80.0):
        d = args.height * math.tan(math.radians(t))
        g0 = physics.detection_gain(args.bottom, args.around, t, None, th)
        g9 = physics.detection_gain(args.bottom, args.around, t, 90.0, th)
        mk = lambda g: "O" if g["detected"] else "X"
        print(f"    {t:>7.1f}{d:>9.2f}{g0['wet_brightness']:>10.3f}"
              f"{g9['wet_brightness']:>10.3f}   없음 {mk(g0)} / 있음 {mk(g9)}")
    print("    마른 포트홀은 모든 각도에서 잡힌다"
          f" (D = {args.around - args.bottom:.2f} > {th}).")
    print("\n  → 브루스터 각 가까이(50~60°)에서는 필터로 수면 반사를 지워 되살릴 수 있지만,")
    print("    비스듬히 볼수록(70° 이상) 수면이 너무 많이 반사해 필터로도 다 지워지지 않는다.")
    print("    그래서 가까운 쪽만 보도록 보행 구간을 잡는 것이 물리적으로도 맞다.")

    if args.config:
        cfg = Config.load(args.config)
        reg = cfg.region()
        persp = reg.perspective(cfg.grid_height, cfg.real_width_m, cfg.real_length_m)
        if persp is not None:
            print(f"\n설정 {args.config} 의 보행 구간과 맞춰 보면")
            rows = physics.incidence_profile(persp.forward_m, cfg.camera_height_m, 1.0, n)
            inside = [r for r in rows if r["forward_m"] > 0]
            if inside:
                near, far = inside[-1], inside[0]
                print(f"  가까운 끝 {near['forward_m']:.2f} m → 입사각 {near['incidence_deg']:.1f}° "
                      f"(브루스터 각과 {near['from_brewster_deg']:+.1f}°, 편광도 {near['polarization']:.2f})")
                print(f"  먼   끝 {far['forward_m']:.2f} m → 입사각 {far['incidence_deg']:.1f}° "
                      f"(브루스터 각과 {far['from_brewster_deg']:+.1f}°, 편광도 {far['polarization']:.2f})")
    return 0


# ---------------------------------------------------------------------------
# polar - 실험 3: 편광 필터를 돌려 가며 찍은 사진 분석
# ---------------------------------------------------------------------------

_ANGLE_IN_NAME = re.compile(r"(\d{1,3})")


def _measure_box(gray: np.ndarray, box: tuple[float, float, float, float]) -> float:
    """0~1 좌표로 적은 네모 안의 평균 밝기."""
    h, w = gray.shape
    u0, v0, u1, v1 = box
    c0, c1 = sorted((int(u0 * w), int(u1 * w)))
    r0, r1 = sorted((int(v0 * h), int(v1 * h)))
    c1 = max(c1, c0 + 1)
    r1 = max(r1, r0 + 1)
    return float(gray[r0:r1, c0:c1].mean())


def parse_box(text: str) -> tuple[float, float, float, float]:
    parts = [float(v) for v in text.replace(";", ",").split(",")]
    if len(parts) != 4:
        raise SystemExit('네모는 "u0,v0,u1,v1" 네 숫자로 적어야 한다 (0~1)')
    return tuple(parts)


def _gray_of(path: Path, grid: tuple[int, int] | None = None) -> np.ndarray:
    rgb = video.load_image(path)
    if grid:
        return matrixops.to_gray_matrix(rgb, grid[0], grid[1])
    gray = np.asarray(rgb, dtype=np.float64) @ np.array([0.299, 0.587, 0.114])
    return np.clip(gray / 255.0, 0.0, 1.0)


def cmd_polar(args) -> int:
    box = parse_box(args.target)
    out_dir = Path(args.out)

    source = Path(args.photos)
    if source.is_dir():
        files = video.list_images(source)
    else:
        files = [Path(p) for p in str(args.photos).split(",")]
    if not files:
        raise SystemExit(f"사진을 찾지 못했다: {args.photos}")

    reference = None
    pairs: list[tuple[float, Path]] = []
    given = [float(v) for v in args.angles.split(",")] if args.angles else None

    for i, f in enumerate(files):
        stem = f.stem.lower()
        if "nofilter" in stem or "없음" in stem:
            reference = f
            continue
        if given is not None:
            if len(pairs) < len(given):
                pairs.append((given[len(pairs)], f))
            continue
        m = _ANGLE_IN_NAME.search(stem)
        if m is None:
            raise SystemExit(f"파일 이름에서 각도를 읽지 못했다: {f.name}\n"
                             "  filter_030.png 처럼 이름에 각도를 넣거나 --angles 로 적어야 한다.")
        pairs.append((float(m.group(1)), f))

    if len(pairs) < 3:
        raise SystemExit(f"사진이 {len(pairs)}장뿐이다. 세 장 이상 필요하다.")
    pairs.sort(key=lambda p: p[0])

    print(f"실험 3. 편광 필터를 돌려 가며 찍은 사진 {len(pairs)}장을 분석한다.")
    print(f"  재는 구역 (0~1 좌표): {box}")

    ref_value = None
    if args.reference:
        reference = Path(args.reference)
    if reference and reference.exists():
        ref_value = _measure_box(_gray_of(reference), box)
        print(f"  필터 없을 때 밝기: {ref_value:.4f}  ({reference.name})")

    angles, shown, values = [], [], []
    for angle, f in pairs:
        raw = _measure_box(_gray_of(f), box)
        angles.append(angle)
        shown.append(raw)
        # 말뤼스 법칙은 "빛의 세기"에 대한 식이다. 사진에 적힌 밝기 값은 눈에 맞춰
        # 눌러 담은 값이라 그대로 cos²와 비교하면 곡선이 찌그러진다.
        values.append(float(physics.to_linear(raw)) if not args.raw else raw)

    unit = "밝기" if args.raw else "빛의 세기"
    fit = physics.fit_polarization(angles, values)

    print(f"\n{'필터각':>7}{'사진 밝기':>11}{'빛의 세기':>11}{'필터없음 대비':>13}"
          f"{'맞춘 값':>10}{'순수 cos²':>11}")
    for angle, raw, value in zip(angles, shown, values):
        ratio = (raw / ref_value) if ref_value else float("nan")
        print(f"{angle:>7.0f}°{raw:>11.4f}{float(physics.to_linear(raw)):>11.4f}"
              f"{ratio:>13.3f}{fit.predict(angle):>10.4f}{fit.malus_predict(angle):>11.4f}")
    if not args.raw:
        print(f"  (맞춘 값과 순수 cos² 는 {unit} 기준이다. --raw 를 주면 사진 밝기 그대로 맞춘다)")

    print(f"\n{fit.summary()}")
    print(f"  → 반사를 가장 많이 지우려면 필터를 {fit.phi_min_deg:.0f}° 에 둔다.")
    print(f"  → 편광도 {fit.degree:.3f}: 1이면 완전히 편광된 빛이라 깨끗이 지워지고,")
    print(f"     작을수록 아무리 돌려도 남는 몫이 크다. 지금은 가장 어두울 때도")
    print(f"     가장 밝을 때의 {fit.extinction * 100:.0f}%가 남는다.")
    theta_b = physics.brewster_angle()
    if args.incidence is not None:
        expect = physics.polarization_degree(args.incidence)
        print(f"  → 입사각 {args.incidence:.0f}°에서 이론값은 편광도 {expect:.3f} "
              f"(브루스터 각 {theta_b:.0f}°에서 1이 된다). 측정값 {fit.degree:.3f}")

    out_dir.mkdir(parents=True, exist_ok=True)
    rows = [{"filter_deg": a, "photo_brightness": round(raw, 5),
             "light_intensity": round(v, 6),
             "ratio_to_nofilter": (round(raw / ref_value, 4) if ref_value else ""),
             "fitted": round(fit.predict(a), 6),
             "pure_malus": round(fit.malus_predict(a), 6)}
            for a, raw, v in zip(angles, shown, values)]
    report.write_sweep_csv(out_dir / "polar.csv", rows)

    smooth = [(a, fit.predict(a)) for a in np.arange(0, 180.5, 2.0)]
    pure = [(a, fit.malus_predict(a)) for a in np.arange(0, 180.5, 2.0)]
    chart = report._line_chart_svg(
        [{"name": "측정값", "color": "#d62828", "points": list(zip(angles, values)),
          "dots": True},
         {"name": "맞춘 곡선", "color": "#3a6ea5", "points": smooth},
         {"name": "순수 cos² (완전 편광일 때)", "color": "#999", "points": pure,
          "dash": True}],
        x_label="필터 투과축 각도 φ (도)", y_label=f"웅덩이 {unit}",
        x_ticks=[0, 30, 60, 90, 120, 150, 180])

    blocks = [
        f'<div class="box"><h3>말뤼스 법칙과 맞춰 보기</h3>{chart}'
        f'<p style="font-size:13px;line-height:1.8;margin:0">'
        f'맞춘 식 I = {fit.c0:.4f} + {fit.c1:+.4f}cos2φ {fit.c2:+.4f}sin2φ<br>'
        f'가장 밝은 각 {fit.phi_max_deg:.1f}° · 가장 어두운 각 '
        f'<b>{fit.phi_min_deg:.1f}°</b> · 편광도 <b>{fit.degree:.3f}</b> · '
        f'소멸비 {fit.extinction:.3f} · 맞춘 오차 {fit.rms_error():.4f}</p></div>',
        report.table_html(
            ["필터각", "사진 밝기", "빛의 세기", "필터 없을 때 대비", "맞춘 값", "순수 cos²"],
            [[f"{a:.0f}°", f"{raw:.4f}", f"{v:.5f}",
              (f"{raw / ref_value:.3f}" if ref_value else "-"),
              f"{fit.predict(a):.5f}", f"{fit.malus_predict(a):.5f}"]
             for a, raw, v in zip(angles, shown, values)],
            "측정값"),
    ]
    html_path = report.write_simple_html(
        out_dir / "polar.html", "실험 3 · 편광 필터와 말뤼스 법칙",
        [f"같은 웅덩이를 편광 필터를 {len(pairs)}가지 각도로 돌려 가며 찍고,",
         f"웅덩이 칸의 {unit} 평균을 I = I₀cos²φ 와 비교했다.",
         "회색 점선은 빛이 완전히 편광되었을 때(= 순수한 말뤼스 법칙) 그려졌을 곡선이다."],
        blocks,
        ["말뤼스 법칙은 '빛의 세기'에 대한 식이다. 사진에 적힌 밝기 값은 눈에 맞춰"
         " 눌러 담은 값이라, 그대로 cos²와 비교하면 곡선이 찌그러져 편광도가 실제보다"
         " 낮게 나온다. 그래서 여기서는 밝기를 빛의 세기로 되돌린 뒤 맞췄다.",
         "반사광이 완전히 편광되는 것은 브루스터 각(약 53°)뿐이다. 그 밖의 각도에서는"
         " 일부만 편광되어 아무리 돌려도 반사가 완전히 지워지지 않는다."])

    print(f"\n저장했다:\n  {html_path}   <- 웹 브라우저로 열면 된다\n  {out_dir / 'polar.csv'}")
    return 0


# ---------------------------------------------------------------------------
# depth - 실험 4: 겉보기 깊이
# ---------------------------------------------------------------------------

def cmd_depth(args) -> int:
    pairs = []
    for token in args.pairs.replace(";", ",").split(","):
        if not token.strip():
            continue
        real, seen = token.split(":")
        pairs.append((float(real), float(seen)))
    if not pairs:
        raise SystemExit('측정값은 "실제:보이는,실제:보이는" 으로 적어야 한다 (cm)')

    result = physics.analyze_depths(pairs, args.n)
    print("실험 4. 물속 바닥은 실제보다 얼마나 얕아 보이는가")
    print(f"  겉보기 깊이  h′ ≈ h / n   (n = {args.n})\n")
    print(f"{'실제 깊이':>10}{'보이는 깊이':>12}{'예상 h/n':>11}{'차이':>9}{'구한 n':>9}")
    for row in result.rows:
        print(f"{row['real_cm']:>8.1f} cm{row['apparent_cm']:>10.1f} cm"
              f"{row['predicted_apparent_cm']:>11.2f}{row['difference_cm']:>+9.2f}"
              f"{row['n_from_measurement']:>9.3f}")

    print(f"\n{result.summary()}")
    print(f"  보이는 깊이에 {result.mean_n:.2f}를 곱하면 실제 깊이가 된다.")
    print("\n위험 설명:")
    for seen in (3.0, 5.0, 8.0):
        print(f"  보기에 {seen:.0f} cm인 웅덩이는 실제로 "
              f"{physics.real_depth(seen, result.mean_n):.1f} cm다. "
              f"{physics.real_depth(seen, result.mean_n) - seen:.1f} cm 더 깊다.")
    print("  얕아 보여 밟았다가 발을 헛디딜 수 있으므로, 물이 고이는 지점은")
    print("  넓이와 상관없이 우선 신고 대상으로 둔다.")

    out_dir = Path(args.out)
    report.write_sweep_csv(out_dir / "depth.csv", [
        {"실제 깊이(cm)": r["real_cm"], "보이는 깊이(cm)": r["apparent_cm"],
         "예상 h/n(cm)": round(r["predicted_apparent_cm"], 3),
         "차이(cm)": round(r["difference_cm"], 3),
         "구한 n": round(r["n_from_measurement"], 4)} for r in result.rows])

    chart = report._line_chart_svg(
        [{"name": "측정한 보이는 깊이", "color": "#d62828",
          "points": [(r["real_cm"], r["apparent_cm"]) for r in result.rows], "dots": True},
         {"name": f"이론값 h / {args.n}", "color": "#3a6ea5", "dash": True,
          "points": [(r["real_cm"], r["predicted_apparent_cm"]) for r in result.rows]}],
        x_label="실제 깊이 (cm)", y_label="보이는 깊이 (cm)")

    html_path = report.write_simple_html(
        out_dir / "depth.html", "실험 4 · 굴절과 겉보기 깊이",
        ["투명한 용기에 자를 세우고 물을 채운 뒤 위에서 본 깊이를 쟀다.",
         f"측정에서 구한 굴절률 평균은 <b>{result.mean_n:.3f}</b> 이고, "
         f"물의 값 {args.n} 과 {result.error_percent:+.1f}% 차이다."],
        [f'<div class="box"><h3>실제 깊이와 보이는 깊이</h3>{chart}</div>',
         report.table_html(
             ["실제 깊이", "보이는 깊이", f"이론값 h/{args.n}", "차이", "구한 n"],
             [[f"{r['real_cm']:.1f} cm", f"{r['apparent_cm']:.1f} cm",
               f"{r['predicted_apparent_cm']:.2f} cm", f"{r['difference_cm']:+.2f} cm",
               f"{r['n_from_measurement']:.3f}"] for r in result.rows], "측정값")],
        ["물이 고인 포트홀은 보기보다 깊다. 보이는 깊이에 1.33을 곱한 것이 실제 깊이이므로,"
         " 얕은 웅덩이로 여기고 밟았다가 발을 헛디딜 수 있다."])
    print(f"\n저장했다:\n  {html_path}\n  {out_dir / 'depth.csv'}")
    return 0


# ---------------------------------------------------------------------------
# compare - 실험 5: 필터 · 각도별 감지율 비교
# ---------------------------------------------------------------------------

_COND = re.compile(r"tilt(\d+(?:\.\d+)?)[_-](nofilter|filter(\d+(?:\.\d+)?))", re.I)


def _condition_label(path: Path) -> str:
    m = _COND.search(path.stem)
    if not m:
        return path.stem
    tilt = float(m.group(1))
    if m.group(2).lower() == "nofilter":
        return f"{tilt:g}° 내려다봄 · 필터 없음"
    return f"{tilt:g}° 내려다봄 · 필터 {float(m.group(3)):g}°"


def cmd_compare(args) -> int:
    cfg = load_config(args)
    box = parse_box(args.target)
    files = (video.list_images(Path(args.photos)) if Path(args.photos).is_dir()
             else [Path(p) for p in str(args.photos).split(",")])
    if not files:
        raise SystemExit(f"사진을 찾지 못했다: {args.photos}")

    print(f"실험 5. 조건 {len(files)}가지의 감지율을 비교한다 (θ={cfg.theta}, θ₂={cfg.theta2})")
    print(f"  구멍이 있는 구역 (0~1 좌표): {box}")
    print("  가까이에서 찍은 사진은 구멍이 화면을 크게 차지해, k x k칸 주변 평균이")
    print("  구멍 자신에 끌려간다. 그래서 여기서는 주변 평균 b를 '둘레 노면의 평균'")
    print("  하나로 두고 5-3의 부등식 b - c > θ 를 칸마다 적용한다.\n")
    print(f"{'조건':<26}{'구멍 밝기':>10}{'둘레 밝기':>10}{'차이 D':>9}"
          f"{'감지율':>9}{'물고임':>9}")

    rows = []
    for path in files:
        gray = _gray_of(path, (cfg.grid_width, cfg.grid_height))
        h, w = gray.shape
        u0, v0, u1, v1 = box
        c0, c1 = sorted((int(u0 * w), int(u1 * w)))
        r0, r1 = sorted((int(v0 * h), int(v1 * h)))
        c1, r1 = max(c1, c0 + 1), max(r1, r0 + 1)

        inside = np.zeros((h, w), dtype=bool)
        inside[r0:r1, c0:c1] = True

        # 둘레를 잴 때는 구멍 테두리가 섞이지 않게 네모를 한 번 더 넓혀 비워 둔다
        mr, mc = (r1 - r0) // 4, (c1 - c0) // 4
        skirt = np.zeros((h, w), dtype=bool)
        skirt[max(r0 - mr, 0):r1 + mr, max(c0 - mc, 0):c1 + mc] = True
        ring_cells = gray[~skirt]
        ring = float(ring_cells.mean()) if ring_cells.size else float(gray.mean())

        D = ring - gray                      # 주변 평균 b 를 둘레 평균 하나로 둔다
        hit = int(((D > cfg.theta) & inside).sum())
        water_hit = int(((-D > cfg.theta2) & inside).sum())
        total = int(inside.sum())
        label = _condition_label(path)

        print(f"{label:<26}{gray[inside].mean():>10.3f}{ring:>10.3f}"
              f"{ring - gray[inside].mean():>9.3f}{hit / total * 100:>8.0f}%"
              f"{water_hit / total * 100:>8.0f}%")
        rows.append({
            "조건": label, "파일": path.name,
            "구멍 밝기": round(float(gray[inside].mean()), 4),
            "둘레 밝기": round(ring, 4),
            "차이 D": round(ring - float(gray[inside].mean()), 4),
            "감지 칸": hit, "구멍 칸": total,
            "감지율(%)": round(hit / total * 100, 1),
            "물고임 후보 칸": water_hit,
            "물고임 비율(%)": round(water_hit / total * 100, 1),
        })

    out_dir = Path(args.out)
    report.write_sweep_csv(out_dir / "compare.csv", rows)

    wet_rows = [r for r in rows if "필터" in r["조건"]]
    if wet_rows:
        best = max(wet_rows, key=lambda r: r["감지율(%)"])
        print(f"\n물이 고였을 때 가장 잘 잡힌 조건: {best['조건']} "
              f"(감지율 {best['감지율(%)']:.0f}%)")
    print("물이 고이면 수면이 하늘을 정반사해 구멍이 오히려 밝아진다. 편광 필터를")
    print("브루스터 각(53° 입사 = 37° 내려다봄) 가까이에서 쓰면 반사가 지워져 다시 잡힌다.")
    print("비스듬히 볼수록(20° 내려다봄 = 70° 입사) 수면이 너무 많이 반사해 필터로도 부족하다.")

    water_rows = [r for r in wet_rows if r["물고임 비율(%)"] >= 30]
    if water_rows:
        print("\n눈여겨볼 점: 5-3이 0%인 조건에서 6-5의 반대쪽 부등식(c − b > θ₂)이")
        for r in water_rows:
            print(f"  {r['조건']}: 감지율 {r['감지율(%)']:.0f}% 인데 "
                  f"물 고임 후보는 {r['물고임 비율(%)']:.0f}%")
        print("  즉 두 부등식이 서로 다른 각도를 맡는다. 가까운 쪽(브루스터 각 부근)은")
        print("  편광 필터가, 먼 쪽(스침각)은 '아주 밝은 곳' 부등식이 잡아 준다.")

    html_path = report.write_simple_html(
        out_dir / "compare.html", "실험 5 · 필터와 각도에 따른 감지율",
        ["같은 웅덩이를 편광 필터 없음 · 있음 두 조건과 촬영 각도 세 가지로 찍어",
         "5-3의 부등식(D = B − C > θ)에 몇 칸이나 걸리는지 비교했다."],
        [report.table_html(
            ["조건", "구멍 밝기", "둘레 밝기", "차이 D", "감지 칸", "감지율",
             "물고임 후보 칸"],
            [[r["조건"], f"{r['구멍 밝기']:.3f}", f"{r['둘레 밝기']:.3f}",
              f"{r['차이 D']:+.3f}", f"{r['감지 칸']}/{r['구멍 칸']}",
              f"<b>{r['감지율(%)']:.0f}%</b>", str(r["물고임 후보 칸"])]
             for r in rows], "여섯 조건 비교")],
        ["브루스터 각에서 멀어질수록 반사광이 일부만 편광되어 필터로도 완전히 지워지지 않는다.",
         "필터를 못 쓰는 사진에서는 6-5의 반대쪽 부등식(c − b > θ₂)으로 물 고임 후보를 따로 표시한다."])
    print(f"\n저장했다:\n  {html_path}\n  {out_dir / 'compare.csv'}")
    return 0


# ---------------------------------------------------------------------------
# evaldemo - 연습용 영상의 정답과 맞춰 보기 (6주차 오답 분석)
# ---------------------------------------------------------------------------

def cmd_evaldemo(args) -> int:
    """연습용 영상은 무엇을 어디에 심었는지 알고 있으므로 채점할 수 있다."""
    import csv as csvmod

    result = Path(args.result)
    path = result / "detections.csv" if result.is_dir() else result
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        rows = list(csvmod.DictReader(fh))

    feats = synth.default_features(args.seed, wet=True)
    damage_rows = [r for r in rows if r.get("kind", "손상") != "물고임"]
    water_rows = [r for r in rows if r.get("kind") == "물고임"]
    print(f"연습용 영상에 심은 것 {len(feats)}개와 찾아낸 {len(rows)}곳을 맞춰 본다.")
    print(f"(걷는 속도 {args.speed} m/s · {args.radius} m 안이면 같은 것으로 본다)")
    if water_rows:
        print(f"손상으로 잡은 것 {len(damage_rows)}곳 · "
              f"물 고임 후보로 잡은 것 {len(water_rows)}곳\n")
    else:
        print()

    def nearest(row):
        """결과 한 줄이 어느 특징 자리인지 찾는다. (번호, 거리) 또는 (None, 0)."""
        t = float(row["time_sec"])
        s = args.speed * t + float(row["forward_m"])   # 그 순간 내 위치 + 앞으로의 거리
        x = float(row["lateral_m"])
        best, best_d = None, args.radius
        for i, f in enumerate(feats):
            d = ((s - f.s) ** 2 + (x - f.x) ** 2) ** 0.5
            if d < best_d:
                best, best_d = i, d
        return best, best_d

    matched: dict[int, list] = {}
    wrong = []
    water_matched: dict[int, float] = {}
    water_wrong = []

    for row in damage_rows:
        best, best_d = nearest(row)
        if best is None:
            wrong.append((row, "노면에 아무것도 없는 자리", 0.0))
        elif feats[best].is_damage:
            matched.setdefault(best, []).append((row, best_d))
        else:
            wrong.append((row, synth.KIND_LABEL_KO[feats[best].kind], best_d))

    for row in water_rows:
        best, best_d = nearest(row)
        if best is not None and feats[best].water_cm > 0:
            water_matched[best] = min(water_matched.get(best, 9e9), best_d)
        else:
            what = "노면에 아무것도 없는 자리" if best is None else synth.KIND_LABEL_KO[feats[best].kind]
            water_wrong.append((row, what, best_d))

    damages = [i for i, f in enumerate(feats) if f.is_damage]
    found = [i for i in damages if i in matched]

    print("심어 둔 손상")
    for i in damages:
        f = feats[i]
        if i in matched:
            row, d = min(matched[i], key=lambda rd: rd[1])
            truth_area = 3.1416 * f.size ** 2 if f.kind == "pothole" else f.length * f.size * 2
            print(f"  [찾음]  {synth.KIND_LABEL_KO[f.kind]:5s} s={f.s:5.1f}m x={f.x:+.2f}m "
                  f"-> {row['id']} (위치 오차 {d:.2f} m)")
            print(f"            넓이: 실제 약 {truth_area:.4f}㎡", end="")
            for label, key in (("소실점 보정", "area_m2"),
                               ("5-5 폭 보정", "area_row_m2"),
                               ("단순 어림", "area_simple_m2")):
                got = float(row.get(key) or 0.0)
                err = (got - truth_area) / truth_area * 100 if truth_area else 0.0
                print(f" · {label} {got:.4f}㎡({err:+.0f}%)", end="")
            print()
        else:
            extra = "  ← 물 고임 후보로는 잡았다" if i in water_matched else ""
            print(f"  [놓침]  {synth.KIND_LABEL_KO[f.kind]:5s} "
                  f"s={f.s:5.1f}m x={f.x:+.2f}m{extra}")

    print("\n착각을 손상으로 잘못 잡은 것")
    if not wrong:
        print("  없다")
    for row, what, d in wrong:
        print(f"  {row['id']}  {what} (거리 {d:.2f} m, 넓이 {float(row['area_m2']):.3f}㎡)")

    if water_rows:
        print("\n물 고임 후보 (6-5의 반대쪽 부등식으로 잡은 것)")
        for i, d in sorted(water_matched.items()):
            f = feats[i]
            print(f"  [맞음]  {synth.KIND_LABEL_KO[f.kind]} s={f.s:5.1f}m x={f.x:+.2f}m "
                  f"(물 {f.water_cm:.1f} cm 고인 자리, 거리 {d:.2f} m)")
        for row, what, d in water_wrong:
            print(f"  [아님]  {row['id']}  {what} (거리 {d:.2f} m)")

    recall = len(found) / len(damages) if damages else 0.0
    precision = ((len(damage_rows) - len(wrong)) / len(damage_rows)
                 if damage_rows else 0.0)
    print(f"\n손상 {len(damages)}개 중 {len(found)}개를 5-3 + 5-6으로 찾았다 "
          f"(재현율 {recall * 100:.0f}%)")
    print(f"손상으로 잡은 {len(damage_rows)}곳 중 {len(damage_rows) - len(wrong)}곳이 "
          f"실제 손상이었다 (정밀도 {precision * 100:.0f}%)")
    if water_rows:
        covered = sorted(set(found) | set(water_matched))
        print(f"물 고임 후보까지 더하면 손상 {len(damages)}개 중 {len(covered)}개를 "
              f"어느 쪽으로든 잡았다 (재현율 {len(covered) / len(damages) * 100:.0f}%)")
        print(f"  물 고임 후보 {len(water_rows)}곳 중 {len(water_matched)}곳이 "
              f"실제로 물이 고인 포트홀이었다")
    print("\n계획서 5-6 마지막 문단과 11장에 적은 대로, 가중합 하나(직선 하나)로는")
    print("맨홀 뚜껑 · 기름 얼룩처럼 둥글고 어두운 것을 포트홀과 가르기 어렵다.")
    print("실제 촬영 데이터에서도 어떤 착각이 가장 많이 틀리는지 이렇게 세어 보면 된다.")
    return 0


# ---------------------------------------------------------------------------
# figures - 계획서 그림용
# ---------------------------------------------------------------------------

def cmd_figures(args) -> int:
    cfg = load_config(args)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.video:
        frame = video.first_frame(args.video, at_sec=args.at)
        C = matrixops.to_gray_matrix(frame.rgb, cfg.grid_width, cfg.grid_height)
        source = f"{Path(args.video).name} {args.at}초"
    else:
        feats = synth.default_features()
        d, x = synth._inverse_projection(synth.VIDEO_WIDTH, synth.VIDEO_HEIGHT)
        sky = ~np.isfinite(d)
        gray = synth.ground_brightness(np.where(sky, 1e6, d) + 2.0,
                                       np.nan_to_num(x), feats)
        gray[sky] = 0.72
        C = matrixops.to_gray_matrix(np.dstack([gray * 255] * 3),
                                     cfg.grid_width, cfg.grid_height)
        source = "연습용 합성 장면"

    reg = cfg.region()
    B = matrixops.local_mean(C, cfg.k)
    D = matrixops.difference(B, C)
    M = matrixops.damage_mask(D, cfg.theta)
    Z = reg.mask(cfg.grid_height, cfg.grid_width)
    ZM = area_mod.intersect(Z, M)
    up = max(cfg.upscale, 3)

    saved = []
    def save(name, image):
        p = report.write_png(out_dir / name, report.upscale(image, up))
        saved.append(p)

    save("fig_C_사진행렬.png", report.matrix_to_rgb(C))
    save("fig_B_주변평균.png", report.matrix_to_rgb(B))
    save("fig_D_차이행렬.png", report.heat_to_rgb(D))
    save("fig_M_손상후보.png", report.matrix_to_rgb(M, 0, 1))
    save("fig_Z_보행구간.png", report.draw_region_outline(
        report.tint(report.matrix_to_rgb(C), Z, (90, 210, 130), 0.3), reg))
    save("fig_ZM_교집합.png", report.draw_region_outline(
        report.tint(report.matrix_to_rgb(C), ZM, (235, 70, 70), 0.6), reg))

    # 그림 3: 사진의 한 부분을 확대하면 밝기 숫자로 이루어진 행렬이 보인다
    blobs = components.find_blobs(ZM, min_cells=cfg.min_cells)
    if blobs:
        patch = classify.extract_patch(C, blobs[0].center_row, blobs[0].center_col, cfg.patch)
        save("fig_조각확대.png", report.matrix_to_rgb(patch, 0, 1))
        np.savetxt(out_dir / "fig_조각숫자.txt", patch, fmt="%.2f",
                   header=f"{cfg.patch}x{cfg.patch} 조각의 밝기 (0=검정, 1=흰색)")
        saved.append(out_dir / "fig_조각숫자.txt")

    # 그림 8: 학습에 쓰는 조각 예시
    gallery = synth.patch_gallery(per_kind=4, patch=cfg.patch)
    tiles = []
    for kind in synth.DAMAGE_KINDS + synth.DECOY_KINDS:
        row = [p for k, p in gallery if k == kind]
        if row:
            tiles.append(np.hstack([np.pad(p, 1, constant_values=1.0) for p in row]))
    if tiles:
        widest = max(t.shape[1] for t in tiles)
        tiles = [np.pad(t, ((0, 0), (0, widest - t.shape[1])), constant_values=1.0)
                 for t in tiles]
        save("fig_조각예시.png", report.matrix_to_rgb(np.vstack(tiles), 0, 1))

    # 그림 9: 학습률에 따른 경사하강법
    paths = classify.learning_rate_demo()
    lines = ["학습률에 따른 경사하강법 (L(w) = (w-3)^2 + 1, w0 = -1, 정답은 w = 3)", ""]
    for eta, path in paths.items():
        shown = " -> ".join(f"{v:.3f}" for v in path[:7])
        lines.append(f"eta = {eta:<5} {shown} -> ... -> {path[-1]:.4f}")
    lines.append("")
    lines.append("eta가 작으면 느리게 다가가고, 1을 넘으면 오히려 멀어진다.")
    (out_dir / "fig_학습률.txt").write_text("\n".join(lines), encoding="utf-8")
    saved.append(out_dir / "fig_학습률.txt")

    # --- 6장 물리 그림 ------------------------------------------------------
    # 그림 9 · 10: 마른 포트홀 · 물 고인 포트홀 · 편광 필터로 찍은 것
    grid = []
    for water, phi in ((False, None), (True, None), (True, 90.0)):
        row = [synth.puddle_photo(inc, phi, water) for inc in (53.1, 70.0)]
        grid.append(np.hstack([np.pad(p, 3, constant_values=1.0) for p in row]))
    save("fig_물고임_비교.png", report.matrix_to_rgb(np.vstack(grid), 0.0, 1.0))
    (out_dir / "fig_물고임_비교.txt").write_text(
        "왼쪽 열: 입사각 53°(브루스터 각, 37° 내려다봄)\n"
        "오른쪽 열: 입사각 70°(스침각, 20° 내려다봄)\n"
        "첫째 줄: 마른 포트홀 - 주변보다 어둡다\n"
        "둘째 줄: 물이 고인 포트홀 - 수면이 하늘을 정반사해 밝아진다\n"
        "셋째 줄: 편광 필터 90° - 브루스터 각에서는 되살아나고 스침각에서는 덜 지워진다\n",
        encoding="utf-8")
    saved.append(out_dir / "fig_물고임_비교.txt")

    angles = list(np.arange(0, 89, 1.0))
    rs_rp = [physics.fresnel(a) for a in angles]
    chart1 = report._line_chart_svg(
        [{"name": "수평 진동 R_s", "color": "#d62828",
          "points": [(a, v[0]) for a, v in zip(angles, rs_rp)]},
         {"name": "수직 진동 R_p", "color": "#3a6ea5",
          "points": [(a, v[1]) for a, v in zip(angles, rs_rp)]},
         {"name": "평균(보통 햇빛)", "color": "#888", "dash": True,
          "points": [(a, (v[0] + v[1]) / 2) for a, v in zip(angles, rs_rp)]}],
        x_label="입사각 (도)", y_label="반사율",
        x_ticks=[0, 15, 30, 45, 53, 60, 75, 90])
    chart2 = report._line_chart_svg(
        [{"name": "편광도", "color": "#1d70b8",
          "points": [(a, physics.polarization_degree(a)) for a in angles]}],
        x_label="입사각 (도)", y_label="반사광의 편광도",
        x_ticks=[0, 15, 30, 45, 53, 60, 75, 90])
    chart3 = report._line_chart_svg(
        [{"name": "I = I₀cos²φ", "color": "#d62828",
          "points": [(a, physics.malus(1.0, a)) for a in np.arange(0, 181, 2.0)]}],
        x_label="필터 투과축 각도 φ (도)", y_label="통과하는 빛의 세기",
        x_ticks=[0, 30, 45, 60, 90, 120, 150, 180])
    chart4 = report._line_chart_svg(
        [{"name": "보이는 깊이 h/n", "color": "#3a6ea5",
          "points": [(h, physics.apparent_depth(h)) for h in np.arange(0, 13, 1.0)]},
         {"name": "실제 깊이 (기준선)", "color": "#ccc", "dash": True,
          "points": [(h, h) for h in np.arange(0, 13, 1.0)]}],
        x_label="실제 깊이 (cm)", y_label="보이는 깊이 (cm)")

    theta_b = physics.brewster_angle()
    rows_tbl = []
    for t in (30.0, 40.0, round(theta_b, 1), 60.0, 70.0, 80.0):
        g0 = physics.detection_gain(0.09, 0.42, t, None, cfg.theta)
        g9 = physics.detection_gain(0.09, 0.42, t, 90.0, cfg.theta)
        rows_tbl.append([
            f"{t:.1f}°", f"{cfg.camera_height_m * math.tan(math.radians(t)):.2f} m",
            f"{physics.reflectance_unpolarized(t):.3f}",
            f"{g0['wet_brightness']:.3f}", "O" if g0["detected"] else "X",
            f"{g9['wet_brightness']:.3f}", "O" if g9["detected"] else "X"])

    physics_html = report.write_simple_html(
        out_dir / "physics.html", "6장 물리 · 물이 고인 포트홀",
        [f"브루스터 각 θB = {theta_b:.1f}° (수평면에서 {90 - theta_b:.0f}° 내려다봄) · "
         f"카메라 높이 {cfg.camera_height_m} m 기준 "
         f"{cfg.camera_height_m * math.tan(math.radians(theta_b)):.2f} m 앞을 겨눈다."],
        [f'<div class="box"><h3>6-2. 입사각에 따른 반사율 (프레넬 식)</h3>{chart1}'
         f'<p style="font-size:13px;margin:0">브루스터 각에서 수직 진동 성분(파랑)이 0이 된다. '
         f'그래서 반사광에 수평 진동 성분만 남고, 편광 필터를 90°로 돌리면 깨끗이 막힌다.</p></div>',
         f'<div class="box"><h3>6-2. 반사광의 편광도</h3>{chart2}'
         f'<p style="font-size:13px;margin:0">브루스터 각에서만 1이 된다. '
         f'그 밖의 각도에서는 일부만 편광되어 필터로도 완전히 지워지지 않는다.</p></div>',
         f'<div class="box"><h3>6-3. 말뤼스 법칙</h3>{chart3}</div>',
         f'<div class="box"><h3>6-4. 겉보기 깊이</h3>{chart4}'
         f'<p style="font-size:13px;margin:0">보이는 깊이에 1.33을 곱한 것이 실제 깊이다. '
         f'보기에 4.5 cm면 실제로는 6 cm다.</p></div>',
         report.table_html(
             ["입사각", f"거리(h={cfg.camera_height_m}m)", "평균 반사율",
              "필터 없음 밝기", "잡히나", "필터 90° 밝기", "잡히나"],
             rows_tbl,
             f"6-5. 물이 고인 포트홀이 5-3에 잡히는가 (마른 바닥 0.09, 둘레 0.42, θ={cfg.theta})")],
        ["마른 포트홀은 모든 각도에서 잡힌다(D = 0.33). 물이 고이면 브루스터 각 부근에서는"
         " 편광 필터로 되살릴 수 있지만, 비스듬히 볼수록 수면이 너무 많이 반사해 필터로도 부족하다."])
    saved.append(physics_html)

    print(f"{source} 로 그림을 만들었다 (k = {cfg.k}, theta = {cfg.theta}):")
    for p in saved:
        print(f"  {p}")
    return 0


# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="run.py",
        description="통학로 노면 손상 감지 프로그램 (행렬과 부등식의 영역으로 만든 것)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__)
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("selftest", help="계획서의 손 계산 예시가 맞는지 확인")
    s.set_defaults(func=cmd_selftest)

    s = sub.add_parser("demo", help="연습용 영상과 GPX 만들기")
    s.add_argument("--out", type=Path, default=ROOT / "demo", help="저장할 폴더")
    s.add_argument("--seconds", type=float, default=16.0)
    s.add_argument("--fps", type=int, default=15)
    s.add_argument("--speed", type=float, default=1.2, help="걷는 속도 (m/s)")
    s.add_argument("--weeks", help='여러 주차 영상 만들기 "1,2,3,4"')
    s.add_argument("--grow", type=float, default=1.18,
                   help="주마다 손상이 커지는 비율 (--weeks 와 함께)")
    s.add_argument("-k", type=int, default=None)
    s.add_argument("--theta", type=float, default=None)
    s.add_argument("--theta2", type=float, default=None)
    s.add_argument("--no-water", action="store_true", dest="no_water",
                   help="비 온 다음 날 영상과 실험용 사진을 만들지 않는다")
    s.set_defaults(func=cmd_demo)

    s = sub.add_parser("fetch", help="공개 노면 사진 데이터셋 받아 학습 조각 만들기")
    s.add_argument("name", nargs="?", help="데이터셋 이름 (빼면 목록만 보여 준다)")
    s.add_argument("--list", action="store_true", help="쓸 수 있는 데이터셋 목록")
    s.add_argument("--out", type=Path, default=None,
                   help="사진을 받을 폴더 (기본 datasets/<이름>)")
    s.add_argument("--patches", type=Path, default=None,
                   help="학습 조각을 만들 폴더 (기본 patches_<이름>)")
    s.add_argument("--limit", type=int, help="몇 장만 받을지")
    s.add_argument("--width", type=int, default=200, help="분석할 때 줄일 가로 칸 수")
    s.add_argument("--damage-overlap", type=float, default=0.35, dest="damage_overlap",
                   help="정답과 이 비율 이상 겹치면 손상")
    s.add_argument("--decoy-overlap", type=float, default=0.05, dest="decoy_overlap",
                   help="이 비율 이하로 겹치면 착각")
    s.add_argument("--decoy-margin", type=int, default=12, dest="decoy_margin",
                   help="표시된 포트홀에서 이 칸 수 안쪽은 착각으로도 쓰지 않는다")
    s.add_argument("--top-cut", type=float, default=0.2, dest="top_cut",
                   help="사진 위쪽 이 비율은 노면으로 보지 않는다 (길가·지평선)")
    s.add_argument("--no-patches", action="store_true", dest="no_patches",
                   help="받기만 하고 조각은 만들지 않는다")
    add_config_args(s)
    s.set_defaults(func=cmd_fetch)

    def add_photo_args(sp):
        g = sp.add_argument_group("사진 후보 설정")
        g.add_argument("--width", type=int, help="분석 격자 가로 칸 수 (기본 200)")
        g.add_argument("-k", type=int, dest="k", help="주변 범위 (기본 21)")
        g.add_argument("-t", "--theta", type=float, dest="theta", help="기준값 (기본 0.11)")
        g.add_argument("--min-frac", type=float, dest="min_frac",
                       help="후보 최소 크기 = 사진 넓이의 비율 (기본 0.0035)")
        g.add_argument("--top-cut", type=float, dest="top_cut",
                       help="맨 위 이 비율은 쓰지 않는다 (기본 0.10)")

    s = sub.add_parser("photos", help="직접 찍은 정지 사진에서 찾고, 정답이 있으면 채점")
    s.add_argument("folder", type=Path, help="사진 폴더")
    s.add_argument("--model", type=Path, help="판정기 (기본 model/judge_ours.npz)")
    s.add_argument("--labels", type=Path, help="정답 파일 (labels.json)")
    s.add_argument("--out", type=Path, default=ROOT / "out" / "photos")
    add_photo_args(s)
    s.set_defaults(func=cmd_photos)

    s = sub.add_parser("photopatches", help="직접 찍은 사진 + 정답으로 학습 조각 만들기")
    s.add_argument("folder", type=Path, help="사진 폴더")
    s.add_argument("--labels", type=Path, required=True, help="정답 파일 (labels.json)")
    s.add_argument("--out", type=Path, default=ROOT / "patches_ours")
    add_photo_args(s)
    s.set_defaults(func=cmd_photopatches)

    s = sub.add_parser("train", help="5-6 판정기 학습")
    s.add_argument("--synthetic", action="store_true", help="연습용 조각으로 학습")
    s.add_argument("--from", dest="from_dir", type=Path, nargs="+",
                   help="조각 폴더 (damage / not_damage). 여러 개를 주면 합쳐서 배운다")
    s.add_argument("--features", choices=["raw", "texture"], default="texture",
                   help="판정기 입력: raw = 576칸 그대로(계획서 원형), "
                        "texture = 질감·모양 특징 11개 (기본)")
    s.add_argument("--weight", action="append", metavar="폴더=배수",
                   help="그 폴더의 조각을 배수만큼 늘려 배운다 (예: patches_ours=40)")
    s.add_argument("--eval-on", dest="eval_on", type=Path,
                   help="이 폴더의 자리를 하나씩 빼고 배워 뺀 자리로 잰다 (자리 수가 적을 때)")
    s.add_argument("--out", type=Path, default=ROOT / "model" / "judge.npz")
    s.add_argument("--eta", type=float, default=0.5, help="학습률")
    s.add_argument("--epochs", type=int, default=600, help="되풀이 횟수")
    s.add_argument("--lam", type=float, default=1e-4, help="가중치가 너무 커지지 않게 누르는 값")
    s.add_argument("--per-kind", type=int, default=90, dest="per_kind",
                   help="연습용 조각을 종류마다 몇 개 만들지")
    s.add_argument("--test-ratio", type=float, default=0.25, dest="test_ratio")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--no-balance", action="store_true", dest="no_balance",
                   help="--from 일 때 손상/착각 개수 맞추기를 끈다")
    s.add_argument("--no-tune-threshold", action="store_false", dest="tune_threshold",
                   default=True,
                   help="기준값 고르기를 끄고 계획서대로 z > 0 을 쓴다")
    add_config_args(s)
    s.set_defaults(func=cmd_train)

    s = sub.add_parser("roi", help="보행 구간 꼭짓점 정하기")
    s.add_argument("video", type=Path)
    s.add_argument("--at", type=float, default=0.0, help="몇 초 지점 프레임으로 볼지")
    s.add_argument("--out", type=Path, default=ROOT / "out" / "roi.png")
    add_config_args(s)
    s.set_defaults(func=cmd_roi)

    s = sub.add_parser("sweep", help="실험 1: k와 theta 바꿔 보기")
    s.add_argument("video", type=Path)
    s.add_argument("--at", type=float, default=0.0)
    s.add_argument("--ks", default="9,15,21", help="주변 범위 목록")
    s.add_argument("--thetas", default="0.05,0.1,0.15,0.25", help="기준값 목록")
    s.add_argument("--save-images", action="store_true", dest="save_images")
    s.add_argument("--out", type=Path, default=ROOT / "out" / "sweep")
    add_config_args(s)
    s.set_defaults(func=cmd_sweep)

    s = sub.add_parser("detect", help="영상 -> 손상 지도 (본 작업)")
    s.add_argument("video", type=Path)
    s.add_argument("--out", type=Path, default=ROOT / "out" / "result")
    s.add_argument("--model", type=Path, help="판정기 npz (기본 model/judge.npz)")
    s.add_argument("--session", help="이번 촬영의 이름 (기본: 영상 파일 이름)")
    s.add_argument("--max-frames", type=int, dest="max_frames", help="몇 장만 보고 끝낼지")
    s.add_argument("--no-judge", action="store_true", dest="no_judge",
                   help="5-6 손상/착각 구별을 건너뛴다")
    s.add_argument("--no-dedupe", action="store_true", dest="no_dedupe",
                   help="같은 포트홀 합치기를 건너뛴다")
    s.add_argument("--no-water", action="store_true", dest="no_water",
                   help="6-5 물 고임 후보 찾기를 건너뛴다")
    add_config_args(s)
    add_gps_args(s)
    s.set_defaults(func=cmd_detect)

    s = sub.add_parser("label", help="실제 영상에서 학습용 조각 꺼내기")
    s.add_argument("video", type=Path)
    s.add_argument("--out", type=Path, default=ROOT / "patches")
    s.add_argument("--limit", type=int, default=400, help="최대 몇 개까지 꺼낼지")
    s.add_argument("--max-frames", type=int, dest="max_frames")
    add_config_args(s)
    s.set_defaults(func=cmd_label)

    s = sub.add_parser("track", help="11장 확장 방향 ④ 주별 진행 추적")
    s.add_argument("sessions", nargs="+", type=Path,
                   help="주차별 결과 폴더 또는 detections.csv")
    s.add_argument("--weeks", help='주차 지정 "1주영상=1,2주영상=4" 형태')
    s.add_argument("--spots", type=Path,
                   help="미리 정한 지점 CSV (name,lat,lon). 계획서 7장의 20지점 방식")
    s.add_argument("--radius", type=float, default=2.0,
                   help="같은 지점으로 보는 거리(m). --spots 와 쓰면 배정 반경")
    s.add_argument("--out", type=Path, default=ROOT / "out" / "tracking")
    add_config_args(s)
    s.set_defaults(func=cmd_track)

    s = sub.add_parser("physics", help="6장 물리 계산 (촬영 각도 정하기)")
    s.add_argument("--height", type=float, default=1.2, help="카메라 높이 (m)")
    s.add_argument("--n", type=float, default=physics.N_WATER, help="물의 굴절률")
    s.add_argument("--bottom", type=float, default=0.09, help="마른 포트홀 바닥 밝기")
    s.add_argument("--around", type=float, default=0.42, help="둘레 노면 밝기")
    s.add_argument("--theta", type=float, default=None, help="5-3의 기준값")
    s.add_argument("--config", type=Path, help="설정 json (구간의 입사각까지 계산)")
    s.set_defaults(func=cmd_physics)

    s = sub.add_parser("polar", help="실험 3: 편광 필터 각도별 밝기 분석")
    s.add_argument("photos", help="사진 폴더 또는 쉼표로 이은 파일들")
    s.add_argument("--angles", help="필터 각도 목록 (파일 이름에 없을 때)")
    s.add_argument("--target", default="0.35,0.35,0.65,0.65",
                   help='웅덩이가 있는 네모 "u0,v0,u1,v1" (0~1)')
    s.add_argument("--reference", type=Path, help="필터 없이 찍은 사진")
    s.add_argument("--incidence", type=float, help="찍을 때의 입사각(도). 이론값과 비교한다")
    s.add_argument("--raw", action="store_true",
                   help="사진 밝기 그대로 맞춘다 (기본은 빛의 세기로 되돌려 맞춘다)")
    s.add_argument("--out", type=Path, default=ROOT / "out" / "polar")
    s.set_defaults(func=cmd_polar)

    s = sub.add_parser("depth", help="실험 4: 겉보기 깊이로 굴절률 확인")
    s.add_argument("--pairs", required=True,
                   help='"실제:보이는" 쌍들 (cm). 예: "3:2.3,6:4.5,9:6.8"')
    s.add_argument("--n", type=float, default=physics.N_WATER)
    s.add_argument("--out", type=Path, default=ROOT / "out" / "depth")
    s.set_defaults(func=cmd_depth)

    s = sub.add_parser("compare", help="실험 5: 필터·각도별 감지율 비교")
    s.add_argument("photos", help="사진 폴더 또는 쉼표로 이은 파일들")
    s.add_argument("--target", default="0.35,0.35,0.65,0.65",
                   help='구멍이 있는 네모 "u0,v0,u1,v1" (0~1)')
    s.add_argument("--out", type=Path, default=ROOT / "out" / "compare")
    add_config_args(s)
    s.set_defaults(func=cmd_compare)

    s = sub.add_parser("evaldemo", help="연습용 영상의 정답과 맞춰 채점하기")
    s.add_argument("result", type=Path, help="detect 결과 폴더 또는 detections.csv")
    s.add_argument("--speed", type=float, default=1.2, help="demo 때 쓴 걷는 속도")
    s.add_argument("--seed", type=int, default=7, help="demo 때 쓴 seed")
    s.add_argument("--radius", type=float, default=0.6, help="같은 것으로 보는 거리(m)")
    s.set_defaults(func=cmd_evaldemo)

    s = sub.add_parser("figures", help="계획서 그림용 그림 파일 만들기")
    s.add_argument("--video", type=Path, help="없으면 연습용 합성 장면을 쓴다")
    s.add_argument("--at", type=float, default=3.0)
    s.add_argument("--out", type=Path, default=ROOT / "out" / "figures")
    add_config_args(s)
    s.set_defaults(func=cmd_figures)

    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"\n오류: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
