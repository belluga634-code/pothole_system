"""공개 노면 사진 데이터셋을 받아 5-6 학습 조각으로 바꾼다.

직접 찍은 영상만으로는 학습 조각을 모으기 어렵다. 한 조각씩 눈으로 보고 손으로
나누는 일이 오래 걸리기 때문이다. 그래서 인터넷에 공개된 "정답이 달린" 노면
사진을 받아 조각을 자동으로 만든다.

조각을 만드는 방법이 중요하다. 아무 데나 잘라 쓰면 안 된다. 이 프로그램이
실제로 판정기에 넘기는 조각은 **5-3의 부등식(D = B - C > θ)에 이미 걸린 것**뿐이다.
그래서 여기서도 똑같이 5-2 · 5-3을 돌려 후보 덩어리를 찾은 뒤, 데이터셋에
들어 있는 정답 마스크와 겹치는지로 답을 매긴다.

    덩어리가 정답 마스크와 많이 겹친다  ->  손상  (+1)
    덩어리가 정답 마스크와 거의 안 겹친다 ->  착각  (-1)

이렇게 하면 "어둡게 찍혀서 걸리기는 하지만 포트홀은 아닌 것"(그림자 · 균열 ·
맨홀 뚜껑 · 얼룩)이 저절로 착각 쪽에 모인다. 판정기가 실제로 가려야 하는 것이
바로 그것이다.

받은 자료의 출처와 라이선스는 SOURCE.txt 에 함께 적어 둔다. 보고서에 반드시
밝혀야 한다.
"""

from __future__ import annotations

import json
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import components, matrixops

_UA = {"User-Agent": "pothole-system/2.1 (high-school research project)"}
_ROWS_API = "https://datasets-server.huggingface.co/rows"


@dataclass
class DatasetInfo:
    """받을 수 있는 공개 데이터셋.

    kind 가 정답을 어떻게 적어 두었는지를 말한다.
        "hf-mask"   허깅페이스 · 포트홀 칸이 255인 마스크 그림
        "yolo-box"  Kaggle 로 받은 YOLO 형식 · 사진마다 txt 에 상자 (class cx cy w h)
        "yolo-seg"  Kaggle 로 받은 YOLOv8 형식 · txt 에 다각형 (class x1 y1 x2 y2 ...)
    """

    key: str
    repo: str
    license: str
    origin: str
    note: str
    kind: str = "hf-mask"
    config: str = "default"
    split: str = "train"
    image_column: str = "image"
    mask_column: str = "label"
    local_dir: str = ""           # yolo-* : 받아 둔 폴더 (datasets/ 아래 상대 경로)

    @property
    def url(self) -> str:
        if self.kind == "hf-mask":
            return f"https://huggingface.co/datasets/{self.repo}"
        return f"https://www.kaggle.com/datasets/{self.repo}"

    def citation(self) -> str:
        return (f"{self.repo} ({self.url})\n"
                f"  라이선스: {self.license}\n"
                f"  원 출처 : {self.origin}")


# 눈으로 직접 확인하고 고른 것만 올려 둔다.
# 고속도로 블랙박스 영상처럼 노면이 멀리 작게 찍힌 것은 이 탐구에 맞지 않아 뺐다.
DATASETS: dict[str, DatasetInfo] = {
    "road-pothole": DatasetInfo(
        key="road-pothole",
        repo="hf-vision/road-pothole-segmentation",
        kind="hf-mask",
        license="CC BY 4.0",
        origin=("Roboflow Universe · imacs-pothole-detection-wo8mu/pothole-detection-irkz9 "
                "(Pothole Detection, Dataset_90)"),
        note=("사람이 서서 찍은 근접 노면 사진 79장. 포트홀이 픽셀 단위 마스크로 "
              "표시되어 있고, 그림자 · 균열 · 맨홀 뚜껑 · 페인트 선도 함께 찍혀 있어 "
              "5-6이 가려야 할 착각이 그대로 들어 있다. 사진마다 대표 포트홀 하나만 "
              "표시되어 있다."),
    ),
    # 아래 셋은 Kaggle 에서 받는다. kaggle.json(무료 API 열쇠)이 있어야 한다.
    "pothrgbd": DatasetInfo(
        key="pothrgbd",
        repo="mahyeks/pothrgbd-rgb-and-depth-images-of-potholes",
        kind="yolo-seg",
        local_dir="kaggle/pothrgbd/PUBLIC POTHOLE DATASET",
        license="MIT",
        origin="PothRGBD (Intel RealSense D415 로 촬영, Roboflow 로 라벨링)",
        note=("640x480 근접 사진 1,000장 + 같은 자리의 깊이(.npy). 포트홀이 다각형으로 "
              "표시되어 있다. 근접 촬영이라 보행 시점과 가장 비슷하고, 깊이 자료로 "
              "6-4(겉보기 깊이)도 검증할 수 있다."),
    ),
    "kaggle-970": DatasetInfo(
        key="kaggle-970",
        repo="rawatshubham09/pothole-dataset",
        kind="yolo-box",
        local_dir="kaggle/pothole-dataset",
        license="CC BY 4.0",
        origin="Roboflow Universe · brain-tumor-images-rzocf/pothole-detection-471eg",
        note=("웹에서 모은 사진 970장(640x640), 상자 라벨. 근접 · 원경 · 차량이 섞여 "
              "있고 물이 고인 포트홀도 여럿이다. 출처가 달라 교차 검증에 좋다."),
    ),
    "chitholian-665": DatasetInfo(
        key="chitholian-665",
        repo="prathmeshnikam821/pothole-detection-dataset-roboflow",
        kind="yolo-box",
        local_dir="kaggle/pothole-detection-dataset-roboflow",
        license="ODbL v1.0",
        origin="Atikur Rahman Chitholian 학부 논문 (github.com/chitholian/Potholes-Detection)",
        note=("웹에서 모은 사진 665장(크기 제각각), 상자 라벨. 물이 고인 포트홀 포함."),
    ),
}


# ---------------------------------------------------------------------------
# 내려받기
# ---------------------------------------------------------------------------

def _get(url: str, timeout: int = 90) -> bytes:
    request = urllib.request.Request(url, headers=_UA)
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def _rows(info: DatasetInfo, offset: int, length: int) -> dict:
    url = (f"{_ROWS_API}?dataset={urllib.parse.quote(info.repo)}"
           f"&config={urllib.parse.quote(info.config)}"
           f"&split={urllib.parse.quote(info.split)}"
           f"&offset={offset}&length={length}")
    return json.loads(_get(url).decode("utf-8"))


def _write_source(out_dir: Path, info: DatasetInfo, saved: int) -> Path:
    source = out_dir / "SOURCE.txt"
    source.write_text(
        "이 폴더의 사진은 직접 찍은 것이 아니라 인터넷에 공개된 데이터셋을 받은 것이다.\n"
        "보고서와 발표에 아래 출처를 반드시 밝혀야 한다.\n\n"
        + info.citation()
        + f"\n\n설명: {info.note}\n"
        + f"받은 장수: {saved}\n",
        encoding="utf-8")
    return source


def pairs_local(info: DatasetInfo, root: Path) -> list[tuple[Path, Path]]:
    """Kaggle 로 받아 둔 YOLO 형식 폴더에서 (사진, 라벨 txt) 짝을 모은다.

    train/ valid/ test/ 로 나뉘어 있든 images/ labels/ 하나뿐이든 모두 찾는다.
    """
    base = root / info.local_dir
    if not base.exists():
        raise FileNotFoundError(
            f"받아 둔 폴더가 없다: {base}\n"
            f"  먼저 kaggle 로 받아야 한다:\n"
            f"  kaggle datasets download {info.repo} -p datasets/{info.local_dir.split('/')[0]} --unzip")
    pairs = []
    for img_dir in sorted(base.rglob("images")):
        if not img_dir.is_dir():
            continue
        lab_dir = img_dir.parent / "labels"
        for img in sorted(img_dir.iterdir()):
            if img.suffix.lower() not in (".jpg", ".jpeg", ".png"):
                continue
            lab = lab_dir / (img.stem + ".txt")
            if lab.exists():
                pairs.append((img, lab))
    return pairs


def fetch(key: str, out_dir: str | Path, limit: int | None = None,
          progress=print) -> Path:
    """데이터셋을 받아 images/ 와 masks/ 에 png로 저장한다.

    이미 받아 둔 것이 있으면 다시 받지 않는다.
    Kaggle 데이터셋(yolo-*)은 kaggle 명령으로 미리 받아 둔 폴더를 그대로 쓴다.
    """
    if key not in DATASETS:
        raise ValueError(f"모르는 데이터셋이다: {key}\n"
                         f"  쓸 수 있는 것: {', '.join(DATASETS)}")
    info = DATASETS[key]
    out_dir = Path(out_dir)

    if info.kind != "hf-mask":
        pairs = pairs_local(info, out_dir.parent)
        progress(f"  {info.repo} (라이선스 {info.license}) · 받아 둔 사진 {len(pairs)}장")
        out_dir.mkdir(parents=True, exist_ok=True)
        _write_source(out_dir, info, len(pairs))
        return out_dir
    img_dir, msk_dir = out_dir / "images", out_dir / "masks"
    img_dir.mkdir(parents=True, exist_ok=True)
    msk_dir.mkdir(parents=True, exist_ok=True)

    progress(f"  {info.repo} 에서 받는다 (라이선스 {info.license})")
    first = _rows(info, 0, 1)
    total = int(first.get("num_rows_total") or 0)
    if limit:
        total = min(total, limit)
    progress(f"  모두 {total}장")

    saved = 0
    offset = 0
    while offset < total:
        payload = _rows(info, offset, min(20, total - offset))
        rows = payload.get("rows", [])
        if not rows:
            break
        for item in rows:
            idx = item["row_idx"]
            row = item["row"]
            img_path = img_dir / f"{idx:04d}.png"
            msk_path = msk_dir / f"{idx:04d}.png"
            if img_path.exists() and msk_path.exists():
                saved += 1
                continue
            img_path.write_bytes(_get(row[info.image_column]["src"]))
            msk_path.write_bytes(_get(row[info.mask_column]["src"]))
            saved += 1
        offset += len(rows)
        progress(f"    {saved}/{total}장")

    source = _write_source(out_dir, info, saved)
    progress(f"  저장 완료: {out_dir}  (출처는 {source.name} 에 적어 두었다)")
    return out_dir


# ---------------------------------------------------------------------------
# 상자 · 다각형 라벨 -> 정답 마스크
# ---------------------------------------------------------------------------

def _fill_polygon(mask: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> None:
    """다각형 안쪽 칸을 1로 칠한다 (짝수-홀수 규칙, 바깥 라이브러리 없이).

    행마다 다각형의 변과 만나는 x좌표를 모아 두 개씩 짝지어 그 사이를 칠한다.
    """
    h, w = mask.shape
    n = len(xs)
    for row in range(h):
        y = row + 0.5
        crossings = []
        for i in range(n):
            x0, y0 = xs[i], ys[i]
            x1, y1 = xs[(i + 1) % n], ys[(i + 1) % n]
            if (y0 <= y < y1) or (y1 <= y < y0):
                crossings.append(x0 + (y - y0) * (x1 - x0) / (y1 - y0))
        crossings.sort()
        for a, b in zip(crossings[0::2], crossings[1::2]):
            c0, c1 = max(int(np.ceil(a - 0.5)), 0), min(int(np.floor(b - 0.5)), w - 1)
            if c1 >= c0:
                mask[row, c0:c1 + 1] = 1


def truth_from_yolo(label_path: Path, width: int, height: int, kind: str) -> np.ndarray:
    """YOLO 라벨 txt 를 width x height 정답 마스크로 바꾼다.

    yolo-box :  class cx cy w h          (모두 0~1)  -> 네모를 칠한다
    yolo-seg :  class x1 y1 x2 y2 ...    (모두 0~1)  -> 다각형을 칠한다
    """
    mask = np.zeros((height, width), dtype=np.uint8)
    for line in label_path.read_text(encoding="utf-8", errors="replace").splitlines():
        vals = line.split()
        if len(vals) < 5:
            continue
        nums = [float(v) for v in vals[1:]]
        if kind == "yolo-box" or len(nums) == 4:
            cx, cy, bw, bh = nums[:4]
            r0 = max(int((cy - bh / 2) * height), 0)
            r1 = min(int(np.ceil((cy + bh / 2) * height)), height)
            c0 = max(int((cx - bw / 2) * width), 0)
            c1 = min(int(np.ceil((cx + bw / 2) * width)), width)
            mask[r0:r1, c0:c1] = 1
        else:
            xs = np.array(nums[0::2]) * width
            ys = np.array(nums[1::2]) * height
            if len(xs) >= 3:
                _fill_polygon(mask, xs, ys)
    return mask


# ---------------------------------------------------------------------------
# 조각 만들기
# ---------------------------------------------------------------------------

@dataclass
class PatchStats:
    """조각을 만든 결과."""

    images: int = 0
    blobs: int = 0
    damage: int = 0
    decoy: int = 0
    dropped: int = 0          # 애매해서 버린 것 (겹침이 중간)
    off_road: int = 0         # 노면이 아니어서 버린 것 (풀 · 낙엽 더미 · 길가)

    def summary(self) -> str:
        return (f"사진 {self.images}장에서 덩어리 {self.blobs}개 -> "
                f"손상 {self.damage}개 · 착각 {self.decoy}개 "
                f"(노면 밖 {self.off_road}개 · 애매해서 버린 것 {self.dropped}개)")


# ---------------------------------------------------------------------------
# 직접 찍은 사진 (가까이에서 노면을 내려다본 정지 사진)
# ---------------------------------------------------------------------------

@dataclass
class PhotoSettings:
    """정지 사진에서 후보를 찾는 설정.

    영상 모드와 다른 점은 **최소 크기를 사진 넓이의 비율로** 준다는 것이다.
    가까이에서 찍은 사진은 자갈 하나하나가 크게 보여, 칸 수로 정한 최소 크기(14칸)로는
    자갈 사이 그림자가 전부 후보가 된다. 직접 찍은 21장에서 재어 보니 한 장에 후보가
    92개까지 나왔고, 정상 사진 7장 중 5장을 헛잡았다. 최소 크기를 사진 넓이의 0.35%로
    두니 정상 사진 후보가 평균 1.1개로 줄었다.

    영상 모드에서는 이 기준을 쓰지 않는다. 보행 구간이 화면의 20% 남짓이라 포트홀이
    수십 칸밖에 안 되어, 같은 기준이면 다 지워진다.
    """

    width: int = 200            # 분석 격자 가로 칸 수 (세로는 사진 비율대로)
    k: int = 21
    theta: float = 0.11
    min_frac: float = 0.0035    # 후보 최소 크기 = 사진 넓이의 이 비율
    top_cut: float = 0.10       # 맨 위 이 비율은 쓰지 않는다 (먼 배경)
    patch: int = 24


def photo_candidates(path: str | Path, s: PhotoSettings | None = None):
    """사진 한 장에서 5-1 ~ 5-3으로 후보 덩어리를 찾는다. (C, 덩어리들, 격자 크기)"""
    import cv2
    s = s or PhotoSettings()
    img = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"사진을 읽지 못했다: {path}")
    h0, w0 = img.shape[:2]
    H = int(round(s.width * h0 / w0))
    C = matrixops.to_gray_matrix(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), s.width, H)
    D = matrixops.difference(matrixops.local_mean(C, s.k), C)
    M = components.close_small_holes(matrixops.damage_mask(D, s.theta), 1)
    M[: int(round(H * s.top_cut)), :] = 0
    min_cells = max(4, int(round(s.width * H * s.min_frac)))
    return C, components.find_blobs(M, min_cells=min_cells), (s.width, H)


def photo_number(path: Path) -> int | None:
    """'05_xxxx.jpg' 처럼 앞에 붙은 사진 번호. 없으면 None."""
    head = path.stem.split("_")[0]
    return int(head) if head.isdigit() else None


def make_patches_from_labels(photo_dir: str | Path, labels: dict, out_dir: str | Path,
                             s: PhotoSettings | None = None, progress=print) -> PatchStats:
    """직접 찍은 사진과 정답(labels.json)으로 학습 조각을 만든다.

    정답은 "사진번호-후보번호" 로 적혀 있다. 후보 번호는 photo_candidates 가 내놓는
    순서(큰 덩어리부터)이므로, 같은 설정이면 언제 다시 돌려도 같은 번호가 나온다.
    정상 사진의 후보는 정답 파일에 없어도 모두 착각으로 쓴다(정상 사진에는 손상이
    없으므로).
    """
    from . import classify, report
    s = s or PhotoSettings()
    photo_dir, out_dir = Path(photo_dir), Path(out_dir)
    dmg_dir, dec_dir = out_dir / "damage", out_dir / "not_damage"
    for d in (dmg_dir, dec_dir):
        d.mkdir(parents=True, exist_ok=True)

    damage = set(labels.get("damage", []))
    decoy = set(labels.get("not_damage", []))
    normal = set(labels.get("normal_photos", []))
    spot = {}
    for group in labels.get("same_spot", []):
        for n in group:
            spot[n] = "-".join(str(g) for g in group)

    stats = PatchStats()
    for p in sorted(photo_dir.iterdir()):
        if p.suffix.lower() not in (".jpg", ".jpeg", ".png"):
            continue
        num = photo_number(p)
        if num is None:
            continue
        stats.images += 1
        C, blobs, _ = photo_candidates(p, s)
        for n, b in enumerate(blobs, start=1):
            stats.blobs += 1
            key = f"{num}-{n}"
            if key in damage:
                target, stats.damage = dmg_dir, stats.damage + 1
            elif key in decoy or num in normal:
                target, stats.decoy = dec_dir, stats.decoy + 1
            else:
                stats.dropped += 1
                continue
            crop = classify.extract_patch(C, b.center_row, b.center_col, s.patch)
            # 이름 앞부분을 '자리'로 둔다 - 같은 자리를 두 번 찍은 사진은 한 묶음으로
            # 평가되어야 하기 때문이다 (load_labeled_patches 가 앞부분을 묶음으로 쓴다).
            name = f"spot{spot.get(num, str(num))}_r{int(b.center_row):03d}c{int(b.center_col):03d}_p{num:02d}b{n}"
            np.save(target / f"{name}.npy", crop)
            report.write_png(target / f"{name}.png",
                             report.upscale(report.matrix_to_rgb(crop, 0.0, 1.0), 6))
    progress(f"  {stats.summary()}")
    pack_patches(out_dir, progress=lambda *_: None)
    return stats


PACK_NAME = "patches.npz"


def pack_patches(folder: str | Path, progress=print) -> Path:
    """조각 폴더(damage/ not_damage/ 의 npy 수만 개)를 파일 하나로 묶는다.

    공개 데이터셋 하나에서 조각이 2만 개 넘게 나오는데, 작은 파일을 하나씩 여는
    데 오래 걸린다(실제로 2만 7천 개를 읽는 데 245초, 그중 계산은 27초뿐이었다).
    한 번 묶어 두면 다음부터는 1초 안에 읽힌다. png 는 눈으로 보려고 그대로 둔다.
    """
    folder = Path(folder)
    patches, labels, names = [], [], []
    for sub, lab in (("damage", 1.0), ("not_damage", -1.0)):
        files = sorted((folder / sub).glob("*.npy"))
        for n, f in enumerate(files, start=1):
            patches.append(np.load(f).astype(np.float32))
            labels.append(lab)
            names.append(f"{sub}/{f.stem}")
            if n % 5000 == 0:
                progress(f"    {folder.name}/{sub}: {n}/{len(files)}")
    out = folder / PACK_NAME
    np.savez_compressed(out, patches=np.stack(patches) if patches else np.zeros((0, 24, 24)),
                        labels=np.array(labels), names=np.array(names))
    progress(f"  묶음 저장: {out}  (조각 {len(labels)}개)")
    return out


def load_pack(folder: str | Path):
    """pack_patches 로 묶은 것을 읽는다. 없으면 None. (조각들, 정답, 이름)"""
    path = Path(folder) / PACK_NAME
    if not path.exists():
        return None
    data = np.load(path)
    return list(data["patches"].astype(np.float64)), data["labels"], [str(n) for n in data["names"]]


def _read_gray(path: Path, width: int, height: int) -> np.ndarray:
    import cv2
    buf = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"사진을 읽지 못했다: {path}")
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return matrixops.to_gray_matrix(rgb, width, height)


def road_region(height: int, width: int, top_cut: float = 0.2,
                side_cut: float = 0.0) -> np.ndarray:
    """사진에서 '노면으로 볼 부분'만 1로 둔 지도.

    왜 필요한가. 실제 파이프라인에서는 5-4의 보행 구간 부등식이 노면만 남긴다.
    그런데 받은 사진에는 길가의 풀 · 낙엽 더미 · 흙더미 · 사람 발까지 함께
    찍혀 있다. 사진 전체에 5-3을 돌리면 그런 것들이 몽땅 "착각" 조각으로
    들어가고, 판정기는 "포트홀 vs 그림자"가 아니라 "노면 vs 풀"을 배워 버린다.
    실제로 만들어 놓고 꺼내 보니 점수 높은 착각 48개가 거의 다 풀과 길가였다.

    색으로 가르려 해 봤지만 되지 않았다. 이 사진들의 풀은 마른 올리브색이라
    초록 정도(G - max(R,B))가 +0.6 ~ +36으로 아스팔트와 겹친다.

    대신 **위치**로 가른다. 사람이 노면을 내려다보고 찍으면 화면 위쪽은
    멀리 있는 길가와 지평선이다. 실제로 재어 보니

        손상 조각   5%가 60행 위, 중앙 95행  (아래쪽에 모여 있다)
        착각 조각   중앙 26행                (위쪽에 모여 있다)

    위 20%를 버리면 손상은 3%만 잃고 착각은 63%가 사라진다.
    5-4가 보행 구간을 정해 주는 것과 같은 일을, 사진 데이터셋에서는
    이 간단한 규칙으로 대신한다.
    """
    mask = np.zeros((height, width), dtype=np.uint8)
    r0 = int(round(height * top_cut))
    c0 = int(round(width * side_cut))
    c1 = width - c0 if c0 else width
    mask[r0:, c0:c1] = 1
    return mask


def _read_mask(path: Path, width: int, height: int) -> np.ndarray:
    import cv2
    buf = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"마스크를 읽지 못했다: {path}")
    small = matrixops.box_downscale(img.astype(np.float64), width, height)
    return (small > 127).astype(np.uint8)     # 0 = 배경, 255 = 포트홀


def _dilate(mask: np.ndarray, cells: int) -> np.ndarray:
    """1인 칸 둘레를 cells 칸만큼 부풀린다.

    표시된 포트홀 둘레에는 보통 깨진 아스팔트와 균열이 이어져 있다. 그것도
    사실은 손상인데 데이터셋에는 표시되어 있지 않다. 그대로 두면 "착각"으로
    잘못 배우게 되므로, 표시된 자리 둘레는 아예 쓰지 않는다.
    """
    out = mask.astype(bool)
    for _ in range(max(cells, 0)):
        padded = np.pad(out, 1, mode="constant")
        grown = out.copy()
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                h, w = out.shape
                grown |= padded[1 + di:1 + di + h, 1 + dj:1 + dj + w]
        out = grown
    return out


def samples(info: DatasetInfo, data_dir: Path, width: int, height: int):
    """데이터셋 종류에 상관없이 (사진 경로, 정답 마스크를 읽는 함수) 짝을 낸다."""
    if info.kind == "hf-mask":
        img_dir, msk_dir = data_dir / "images", data_dir / "masks"
        if not img_dir.exists():
            raise FileNotFoundError(f"받은 사진이 없다: {img_dir}\n"
                                    f"  먼저 run.py fetch 로 받아야 한다.")
        for img in sorted(img_dir.glob("*.png")):
            msk = msk_dir / img.name
            if msk.exists():
                yield img, (lambda m=msk: _read_mask(m, width, height))
    else:
        for img, lab in pairs_local(info, data_dir.parent):
            yield img, (lambda l=lab: truth_from_yolo(l, width, height, info.kind))


def make_patches(data_dir: str | Path, out_dir: str | Path, patch: int = 24,
                 width: int = 200, height: int = 200, k: int = 21,
                 theta: float = 0.11, min_cells: int = 14,
                 damage_overlap: float = 0.35, decoy_overlap: float = 0.05,
                 decoy_margin: int = 12, close_holes: int = 1,
                 top_cut: float = 0.2, road_overlap: float = 0.8,
                 info: DatasetInfo | None = None,
                 progress=print) -> PatchStats:
    """받은 사진에 5-2 · 5-3을 돌려 후보를 찾고, 정답 마스크로 답을 매긴다.

    damage_overlap  덩어리의 이 비율 이상이 정답 마스크 안이면 손상
    decoy_overlap   이 비율 이하면 착각. 그 사이는 애매해서 버린다
    decoy_margin    표시된 포트홀에서 이 칸 수 안쪽에 있는 덩어리는 착각으로도
                    쓰지 않는다. 이 데이터셋은 사진마다 대표 포트홀 하나만
                    표시해 두어서, 그 둘레의 균열까지 "착각"으로 배우면 안 된다.
    top_cut         사진 위쪽 이 비율은 노면으로 보지 않는다(길가 · 지평선).
                    0으로 두면 사진 전체를 쓴다. road_region 설명 참고.
    road_overlap    덩어리의 이 비율 이상이 노면 안이어야 쓴다
    """
    data_dir = Path(data_dir)
    out_dir = Path(out_dir)
    info = info or DATASETS["road-pothole"]

    dmg_dir = out_dir / "damage"
    dec_dir = out_dir / "not_damage"
    for d in (dmg_dir, dec_dir):
        d.mkdir(parents=True, exist_ok=True)

    from . import classify, report

    stats = PatchStats()
    for img_path, read_truth in samples(info, data_dir, width, height):
        C = _read_gray(img_path, width, height)
        truth = read_truth()

        # 5-2 · 5-3 을 그대로 적용한다. 사진 전체가 노면이므로 보행 구간(5-4)은 없다.
        B = matrixops.local_mean(C, k)
        D = matrixops.difference(B, C)
        M = matrixops.damage_mask(D, theta)
        if close_holes:
            M = components.close_small_holes(M, close_holes)

        near_truth = _dilate(truth, decoy_margin)
        road = road_region(height, width, top_cut) if top_cut > 0 else None

        stats.images += 1
        for blob in components.find_blobs(M, min_cells=min_cells):
            stats.blobs += 1

            # 노면 위가 아니면(풀 · 낙엽 더미 · 길가 흙) 아예 쓰지 않는다
            if road is not None:
                on_road = sum(1 for i, j in blob.cells if road[i, j]) / blob.n_cells
                if on_road < road_overlap:
                    stats.off_road += 1
                    continue

            inside = sum(1 for i, j in blob.cells if truth[i, j])
            overlap = inside / blob.n_cells

            if overlap >= damage_overlap:
                target, stats.damage = dmg_dir, stats.damage + 1
            elif overlap <= decoy_overlap:
                # 표시된 포트홀 둘레는 균열이 이어져 있을 가능성이 커서 버린다
                if any(near_truth[i, j] for i, j in blob.cells):
                    stats.dropped += 1
                    continue
                target, stats.decoy = dec_dir, stats.decoy + 1
            else:
                stats.dropped += 1
                continue

            crop = classify.extract_patch(C, blob.center_row, blob.center_col, patch)
            name = f"{img_path.stem}_r{int(blob.center_row):03d}c{int(blob.center_col):03d}"
            np.save(target / f"{name}.npy", crop)
            report.write_png(target / f"{name}.png",
                             report.upscale(report.matrix_to_rgb(crop, 0.0, 1.0), 6))

        if stats.images % 20 == 0:
            progress(f"    {stats.images}장 처리 · {stats.summary()}")

    progress(f"  {stats.summary()}")
    pack_patches(out_dir, progress=lambda *_: None)     # 다음부터 빨리 읽히게 묶어 둔다
    return stats
