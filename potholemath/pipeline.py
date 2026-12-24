"""영상 한 편을 끝까지 돌리는 흐름.

    영상 -> 프레임 뽑기 -> 행렬 C -> 주변 평균 B -> 차이 D
         -> 손상 후보 M (D > θ)        ... 5-3
         -> 물 고임 후보 W (−D > θ₂)    ... 6-5
         -> 보행 구간 Z 와 교집합 -> 덩어리로 묶기
         -> 가중합으로 손상/착각 판정 -> 넓이 재기 -> GPS 좌표 붙이기
         -> 같은 포트홀 합치기 -> 증거 사진과 지도 저장

계획서 그림 2의 수학·물리 두 갈래 흐름을 그대로 따른다.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import area as area_mod
from . import components, classify, gps, matrixops, physics, report, video
from .config import Config
from .classify import LinearJudge
from .region import RoadRegion

KIND_DAMAGE = "손상"
KIND_WATER = "물고임"


@dataclass
class SessionResult:
    """영상 한 편을 분석한 결과."""

    session: str
    video_path: Path
    out_dir: Path
    detections: list[dict] = field(default_factory=list)
    frames_read: int = 0
    candidates: int = 0
    rejected_by_judge: int = 0
    merged_away: int = 0
    water_candidates: int = 0
    video_info: video.VideoInfo | None = None
    locator: gps.Locator | None = None
    region: RoadRegion | None = None
    zone_cells: int = 0
    started_at: dt.datetime | None = None

    def counts_by_risk(self) -> dict[str, int]:
        out = {"우선신고": 0, "주의": 0, "기록": 0, KIND_WATER: 0}
        for d in self.detections:
            out[d["risk"]] = out.get(d["risk"], 0) + 1
        return out

    def priority_count(self) -> int:
        """우선 신고 대상. 계획서 7장: 넓이가 0.1㎡ 이상이거나 물이 고이는 지점."""
        counts = self.counts_by_risk()
        return counts["우선신고"] + counts[KIND_WATER]

    def total_area(self) -> float:
        return float(sum(d["area_m2"] for d in self.detections
                         if d.get("kind") != KIND_WATER))


def risk_of(area_m2: float, cfg: Config) -> str:
    """넓이 기준으로 위험도를 정한다 (계획서 7장).

    주당 증가량(기울기) 기준은 영상 한 편으로는 알 수 없다. 여러 주의 결과를
    tracking 모듈에 넣으면 기울기까지 따져 다시 분류한다
    (11장 확장 방향 ④).
    """
    if area_m2 >= cfg.priority_area_m2:
        return "우선신고"
    if area_m2 >= cfg.caution_area_m2:
        return "주의"
    return "기록"


def analyze_frame(frame_rgb: np.ndarray, cfg: Config, region: RoadRegion):
    """한 프레임에 5-1 ~ 5-4와 6-5를 적용한다.

    (C, B, D, M, Z, ZM, W, ZW)를 돌려준다.

        M   주변보다 어두운 곳   = 마른 손상 후보        (5-3)
        W   주변보다 아주 밝은 곳 = 물 고임 후보          (6-5)

    물이 고이면 수면이 하늘을 정반사해 포트홀이 오히려 밝게 찍히므로,
    M 하나만으로는 가장 위험한 순간을 통째로 놓친다.
    """
    C, B, D, M = matrixops.candidate_map(frame_rgb, cfg.grid_width, cfg.grid_height,
                                         k=cfg.k, theta=cfg.theta)
    W = matrixops.water_mask(D, cfg.theta2) if cfg.find_water else np.zeros_like(M)
    if cfg.close_holes:
        M = components.close_small_holes(M, cfg.close_holes)
        if cfg.find_water:
            W = components.close_small_holes(W, cfg.close_holes)

    Z = region.mask(cfg.grid_height, cfg.grid_width)
    return C, B, D, M, Z, area_mod.intersect(Z, M), W, area_mod.intersect(Z, W)


def run(video_path: str | Path, cfg: Config, out_dir: str | Path,
        judge: LinearJudge | None = None,
        locator: gps.Locator | None = None,
        session: str = "",
        max_frames: int | None = None,
        progress=print) -> SessionResult:
    """영상 한 편을 분석하고 결과 파일을 out_dir 에 쓴다."""
    video_path = Path(video_path)
    out_dir = Path(out_dir)
    (out_dir / "frames").mkdir(parents=True, exist_ok=True)
    session = session or video_path.stem

    for warning in cfg.check():
        progress(f"  [설정 경고] {warning}")

    info = video.probe(video_path)
    progress(f"  영상: {info.describe()}")

    if locator is None:
        locator = gps.from_video(video_path)
    progress(f"  GPS: {locator.describe()}")

    region = cfg.region()
    progress("  보행 구간 부등식:")
    for line in region.describe():
        progress(f"    {line}")

    Z = region.mask(cfg.grid_height, cfg.grid_width)
    zone_cells = area_mod.count_in(Z)
    if zone_cells == 0:
        raise ValueError("보행 구간이 비어 있다. 설정의 roi 꼭짓점을 확인해야 한다.")
    # 행마다 칸 하나의 넓이(5-5). 소실점을 쓸 수 있으면 세로 길이까지 보정한다.
    row_cell_area = area_mod.normalize_cell_area(
        area_mod.row_cell_area_simple(region, cfg.grid_height, cfg.real_width_m),
        Z, cfg.real_width_m, cfg.real_length_m)
    cell_area, method = area_mod.cell_area_table(
        region, cfg.grid_height, Z, cfg.real_width_m, cfg.real_length_m, cfg.area_method)

    # 행마다 "카메라에서 몇 m 앞인지". 포트홀 자리를 지도에 찍는 데 쓴다.
    persp = region.perspective(cfg.grid_height, cfg.real_width_m, cfg.real_length_m)
    if persp is not None:
        progress(f"  원근: {persp.describe()}")
        row_forward = persp.forward_m
    else:
        progress("  원근: 두 변이 나란해 소실점이 없다. 5-5의 폭 보정만 쓴다.")
        row_forward = (region.row_forward_m(cfg.grid_height, cfg.real_length_m)
                       + cfg.near_edge_m)
    if method == "row":
        progress("  넓이는 계획서 5-5의 방법(칸을 정사각형으로 봄)으로 잰다.")

    if locator.is_empty or locator.is_single_point:
        progress("  [주의] GPS 점이 하나뿐이거나 없어 포트홀 위치를 앞으로 밀어 줄 수 없다."
                 " 모든 지점이 같은 좌표로 찍힌다.")

    if judge is None and cfg.use_judge:
        progress("  [주의] 학습된 판정기가 없어 5-6 손상/착각 구별을 건너뛴다.")

    result = SessionResult(session=session, video_path=video_path, out_dir=out_dir,
                           video_info=info, locator=locator, region=region,
                           zone_cells=zone_cells, started_at=info.start_time)

    raw: list[dict] = []
    frame_images: dict[int, np.ndarray] = {}

    def record(blob, kind: str, frame, C, z: float, frame_ratio: float) -> dict:
        """덩어리 하나를 결과 한 줄로 만든다."""
        row = min(max(int(round(blob.center_row)), 0), cfg.grid_height - 1)
        forward_m = float(row_forward[row])
        lateral_m = region.lateral_m(blob.center_row, blob.center_col, cfg.real_width_m)
        coord = locator.project(frame.time_sec, forward_m, lateral_m)

        stamp = ""
        if info.start_time is not None:
            stamp = (info.start_time
                     + dt.timedelta(seconds=frame.time_sec)).isoformat(timespec="seconds")

        # 6-2. 이 자리를 몇 도로 내려다보고 있는지. 브루스터 각(53°)에 가까울수록
        # 편광 필터로 수면 반사를 잘 지울 수 있다.
        theta_in = physics.incidence_angle(forward_m, cfg.camera_height_m)

        return {
            "session": session,
            "video": video_path.name,
            "kind": kind,
            "frame_index": frame.index,
            "time_sec": round(frame.time_sec, 3),
            "timestamp": stamp,
            "lat": coord[0] if coord else None,
            "lon": coord[1] if coord else None,
            "area_m2": area_mod.cells_area(blob.cells_by_row, cell_area),
            "area_row_m2": area_mod.cells_area(blob.cells_by_row, row_cell_area),
            "area_simple_m2": (blob.n_cells / zone_cells) * cfg.real_width_m * cfg.real_length_m,
            "frame_ratio": round(frame_ratio, 5),
            "cells": blob.n_cells,
            "z_score": round(z, 4),
            "center_row": round(blob.center_row, 2),
            "center_col": round(blob.center_col, 2),
            "forward_m": round(forward_m, 2),
            "lateral_m": round(lateral_m, 2),
            "incidence_deg": round(theta_in, 1),
            "polarization": round(physics.polarization_degree(theta_in), 3),
            "row_min": blob.row_min, "col_min": blob.col_min,
            "row_max": blob.row_max, "col_max": blob.col_max,
            "fill": round(blob.fill, 3),
            "aspect": round(blob.aspect, 3),
            "_patch": classify.extract_patch(C, blob.center_row, blob.center_col, cfg.patch),
        }

    for frame in video.iter_frames(video_path, every_sec=cfg.sample_sec,
                                   max_frames=max_frames):
        result.frames_read += 1
        C, B, D, M, Z, ZM, W, ZW = analyze_frame(frame.rgb, cfg, region)

        damage_blobs = components.find_blobs(ZM, min_cells=cfg.min_cells)
        water_blobs = (components.find_blobs(ZW, min_cells=cfg.water_min_cells)
                       if cfg.find_water else [])
        if not damage_blobs and not water_blobs:
            continue

        frame_ratio = area_mod.count_in(ZM) / zone_cells
        kept_damage, kept_water = [], []

        # 5-3 + 5-6. 주변보다 어두운 덩어리를 가중합으로 한 번 더 걸러낸다.
        for blob in damage_blobs:
            result.candidates += 1
            patch = classify.extract_patch(C, blob.center_row, blob.center_col, cfg.patch)
            if judge is not None and cfg.use_judge:
                is_damage, z = judge.judge_patch(patch)
                if not is_damage:
                    result.rejected_by_judge += 1
                    continue
            else:
                z = 0.0
            raw.append(record(blob, KIND_DAMAGE, frame, C, z, frame_ratio))
            kept_damage.append(blob)

        # 6-5. 주변보다 아주 밝은 덩어리는 물 고임 후보로 따로 표시한다.
        # 가중합 판정기는 어두운 조각으로 배운 것이라 여기에는 쓰지 않는다.
        for blob in water_blobs:
            if blob.fill < cfg.water_min_fill:
                continue                       # 길쭉한 것은 페인트 선일 가능성이 크다
            result.water_candidates += 1
            raw.append(record(blob, KIND_WATER, frame, C, 0.0, frame_ratio))
            kept_water.append(blob)

        if kept_damage or kept_water:
            picture = report.matrix_to_rgb(C)
            picture = report.tint(picture, ZM, (235, 70, 70), 0.55)
            if cfg.find_water:
                picture = report.tint(picture, ZW, (60, 130, 220), 0.55)
            picture = report.draw_region_outline(picture, region, (70, 190, 120))
            for blob in kept_damage:
                picture = report.draw_rect(picture, blob.row_min - 1, blob.col_min - 1,
                                           blob.row_max + 1, blob.col_max + 1,
                                           (250, 210, 40), 1)
            for blob in kept_water:
                picture = report.draw_rect(picture, blob.row_min - 1, blob.col_min - 1,
                                           blob.row_max + 1, blob.col_max + 1,
                                           (120, 220, 255), 1)
            frame_images[frame.index] = report.upscale(picture, cfg.upscale)

    progress(f"  프레임 {result.frames_read}장에서 손상 후보 {result.candidates}개, "
             f"착각으로 버린 것 {result.rejected_by_judge}개"
             + (f", 물 고임 후보 {result.water_candidates}개" if cfg.find_water else ""))

    merged = _merge(raw, cfg, locator) if cfg.dedupe else list(raw)
    result.merged_away = len(raw) - len(merged)
    if cfg.dedupe:
        progress(f"  같은 포트홀로 합친 것 {result.merged_away}개 -> 지점 {len(merged)}곳")

    # 결과 정리와 파일 저장
    merged.sort(key=lambda d: d["time_sec"])
    for n, d in enumerate(merged, start=1):
        d["id"] = f"{session}-{n:03d}"
        # 물이 고이는 지점은 넓이와 상관없이 우선 신고 대상이다(계획서 7장).
        d["risk"] = (KIND_WATER if d["kind"] == KIND_WATER
                     else risk_of(d["area_m2"], cfg))

        patch = d.pop("_patch")
        crop_rgb = report.upscale(report.matrix_to_rgb(patch, 0.0, 1.0), cfg.crop_upscale)
        crop_path = out_dir / "frames" / f"{d['id']}_crop.png"
        report.write_png(crop_path, crop_rgb)
        d["crop_png"] = crop_path.relative_to(out_dir).as_posix()
        d["crop_uri"] = report.data_uri(crop_rgb)

        picture = frame_images.get(d["frame_index"])
        if picture is not None:
            frame_path = out_dir / "frames" / f"{d['id']}_frame.png"
            report.write_png(frame_path, picture)
            d["frame_png"] = frame_path.relative_to(out_dir).as_posix()
            d["frame_uri"] = d["frame_png"]
        else:
            d["frame_png"] = ""
            d["frame_uri"] = ""
        for key in ("area_m2", "area_row_m2", "area_simple_m2"):
            d[key] = round(float(d[key]), 5)

    result.detections = merged
    _write_outputs(result, cfg)
    return result


def _merge(raw: list[dict], cfg: Config, locator: gps.Locator) -> list[dict]:
    """같은 포트홀이 여러 프레임에 찍힌 것을 한 지점으로 합친다.

    GPS 점이 여러 개면 좌표 거리로 묶는다(가장 정확하다). 좌표가 없거나 한 점뿐이면
    "시간이 가까우면서 사진 안 위치도 가까운 것"끼리 묶는다.
    """
    use_gps = (locator is not None and len(locator.fixes) > 1
               and any(d["lat"] is not None for d in raw))
    clusters: list[dict] = []        # {"items": [...], "lat": 평균, "lon": 평균, "last_t": ...}

    for item in raw:
        target = None
        for cluster in clusters:
            if _same_pothole(cluster, item, cfg, use_gps):
                target = cluster
                break
        if target is None:
            clusters.append({"items": [item], "lat": item["lat"], "lon": item["lon"],
                             "last_t": item["time_sec"]})
            continue

        target["items"].append(item)
        target["last_t"] = item["time_sec"]
        if item["lat"] is not None:                 # 묶인 것들의 평균 자리로 옮긴다
            located = [d for d in target["items"] if d["lat"] is not None]
            target["lat"] = sum(d["lat"] for d in located) / len(located)
            target["lon"] = sum(d["lon"] for d in located) / len(located)

    merged = []
    for cluster in clusters:
        items = cluster["items"]
        best = dict(max(items, key=lambda d: d["area_m2"]))   # 가장 크게 찍힌 장면을 대표로
        best["seen_in_frames"] = len(items)
        if cluster["lat"] is not None:
            best["lat"], best["lon"] = cluster["lat"], cluster["lon"]
        merged.append(best)
    return merged


def _same_pothole(cluster: dict, item: dict, cfg: Config, use_gps: bool) -> bool:
    """이미 묶어 둔 덩어리에 이 후보를 넣어도 되는지."""
    if cluster["items"][0]["kind"] != item["kind"]:
        return False                       # 손상과 물 고임은 따로 센다
    gap = item["time_sec"] - cluster["last_t"]

    if use_gps and cluster["lat"] is not None and item["lat"] is not None:
        # 같은 포트홀은 여러 프레임에 걸쳐 찍히지만 한 번 지나가면 다시 나오지 않는다.
        if gap > max(8.0, cfg.sample_sec * 10):
            return False
        return gps.haversine(cluster["lat"], cluster["lon"],
                             item["lat"], item["lon"]) <= cfg.dedupe_m

    if gap > cfg.sample_sec * 2.5:
        return False
    last = cluster["items"][-1]
    d_row = item["center_row"] - last["center_row"]
    d_col = item["center_col"] - last["center_col"]
    return (d_row * d_row + d_col * d_col) ** 0.5 <= cfg.track_cells


def _write_outputs(result: SessionResult, cfg: Config) -> None:
    out_dir = result.out_dir
    report.write_detections_csv(out_dir / "detections.csv", result.detections)
    cfg.save(out_dir / "config.used.json")

    info = result.video_info
    counts = result.counts_by_risk()
    locator = result.locator

    persp = result.region.perspective(cfg.grid_height, cfg.real_width_m, cfg.real_length_m)
    theta_b = physics.brewster_angle()

    summary = [
        f"영상 {result.video_path.name} · {info.width}x{info.height} · {info.duration_sec:.0f}초"
        f" · 분석 격자 {cfg.grid_width}x{cfg.grid_height}칸",
        f"프레임 {result.frames_read}장 ({cfg.sample_sec}초 간격) · 손상 후보 {result.candidates}개 ·"
        f" 착각으로 버린 것 {result.rejected_by_judge}개"
        + (f" · 물 고임 후보 {result.water_candidates}개" if cfg.find_water else "")
        + f" · 같은 지점으로 합친 것 {result.merged_away}개",
        f"설정 k={cfg.k}, θ={cfg.theta}"
        + (f", θ₂={cfg.theta2}" if cfg.find_water else "")
        + f", 최소 {cfg.min_cells}칸 ·"
        f" 구간 {cfg.real_width_m}m x {cfg.real_length_m}m = {cfg.real_width_m * cfg.real_length_m:.1f}㎡"
        f" (구간 안 {result.zone_cells}칸)",
        f"GPS {locator.describe() if locator else '없음'}",
    ]
    summary += ["보행 구간 부등식  " + "  ·  ".join(result.region.describe())]
    if persp is not None:
        near = physics.incidence_angle(persp.near_m, cfg.camera_height_m)
        far = physics.incidence_angle(persp.far_m, cfg.camera_height_m)
        summary += [f"카메라 높이 {cfg.camera_height_m} m 기준 입사각 "
                    f"{near:.0f}° ~ {far:.0f}° (브루스터 각 {theta_b:.0f}°). "
                    f"브루스터 각에 가까운 쪽일수록 편광 필터로 수면 반사를 잘 지운다."]

    stats = [
        (str(sum(1 for d in result.detections if d.get("kind") != KIND_WATER)), "찾은 손상 지점"),
        (str(result.priority_count()), "우선 신고 대상"),
        (str(counts.get(KIND_WATER, 0)), "물 고임 후보"),
        (f"{result.total_area():.2f}", "손상 넓이 합계 (㎡)"),
    ]

    notes = [
        "이 지도는 프로그램이 자동으로 만든 참고 자료다. 프로그램이 틀릴 수 있으므로"
        " 보수 여부는 담당 기관이 판단한다. 신고는 안전신문고 등 공식 창구로만 한다.",
        "저장된 사진은 모두 분석 격자(가로 %d칸)에서 만든 것이고 원본 영상 프레임은"
        " 저장하지 않는다. 사람 얼굴이나 번호판은 식별되지 않는다." % cfg.grid_width,
        "넓이는 줄자로 잰 구간 넓이 %.1f㎡를 기준으로 행마다 원근을 보정해 환산한 값이다."
        % (cfg.real_width_m * cfg.real_length_m),
    ]
    if cfg.find_water:
        notes.append(
            "파란 표식은 '주변보다 아주 밝은 곳'(c − b > θ₂)이다. 물이 고이면 수면이"
            " 하늘을 정반사해 포트홀이 밝게 찍히므로, 어두운 곳만 찾는 5-3으로는"
            " 가장 위험한 순간을 놓친다. 다만 흰 페인트 선도 여기 걸릴 수 있어"
            " 손상으로 확정하지 않고 후보로만 표시한다. 편광 필터를 끼우고 다시 찍어"
            " 확인하는 것이 가장 확실하다(6-5).")
        notes.append(
            "물이 고인 곳은 바닥이 실제보다 얕아 보인다. 굴절 때문에 보이는 깊이가"
            " 실제의 1/1.33 이므로, 보기에 4.5 cm면 실제로는 6 cm다. 얕아 보여"
            " 밟았다가 발을 헛디딜 수 있으니 넓이와 상관없이 우선 신고 대상으로 둔다(6-4).")

    report.write_map_html(
        out_dir / "map.html",
        f"통학로 노면 손상 지도 — {result.session}",
        summary, result.detections,
        locator.track() if locator else [],
        stats, notes)
