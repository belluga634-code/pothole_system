# 통학로 포트홀 감지 시스템

**고1 수학 · 물리만으로 만든 노면 손상 감지 프로그램.**
걸으며 찍은 영상에서 포트홀을 찾고, 넓이를 재고, GPS 좌표를 붙여 지도로 만든다.

[![test](https://github.com/belluga634-code/pothole_system/actions/workflows/test.yml/badge.svg)](https://github.com/belluga634-code/pothole_system/actions/workflows/test.yml)
![python](https://img.shields.io/badge/python-3.12-blue)
![license](https://img.shields.io/badge/license-MIT-green)

탐구계획서 「행렬 · 부등식의 영역과 빛의 편광으로 만드는 노면 손상 감지 프로그램」을
실제로 구현한 것이다. **AI 라이브러리는 쓰지 않는다.** 모든 계산을 numpy로 직접 짰다.
OpenCV는 영상을 읽을 때만, Leaflet은 지도를 그릴 때만 쓴다.

<p align="center">
  <img src="docs/images/map_wet.png" width="49%" alt="비 온 다음 날 영상에서 찾은 손상 지도">
  <img src="docs/images/physics.png" width="49%" alt="프레넬 식으로 그린 입사각별 반사율">
</p>

---

## 무엇을 하나

| 단계 | 쓰는 개념 | 하는 일 |
|---|---|---|
| 5-1 ~ 5-3 | 행렬의 덧셈 · 실수배 · 뺄셈, 부등식 | 사진을 밝기 행렬로 바꾸고, 주변보다 어두운 칸을 손상 후보로 |
| 5-4 | 직선의 방정식, 부등식의 영역 | 부등식 네 개로 보행 구간만 남기기 |
| 5-5 | 집합의 원소의 개수 | 원근에 따라 칸 넓이를 보정해 손상 넓이 재기 |
| 5-6 | 가중합, 이차함수의 최솟값(경사하강법) | 손상과 착각(그림자 · 맨홀 · 페인트) 구별 |
| 6-2 ~ 6-5 | 프레넬 식, 브루스터 각, 말뤼스 법칙, 스넬 법칙 | **물이 고인 포트홀** 잡기, 촬영 각도 정하기 |

물이 고이면 수면이 하늘을 반사해 포트홀이 오히려 **밝게** 찍힌다. 수학만으로는
가장 위험한 순간에 하나도 못 잡는다. 이것을 두 가지 물리로 되살린다.

- **편광 필터** — 브루스터 각(수평면에서 37° 내려다봄)에서 찍으면 수면 반사가 지워진다
- **반대쪽 부등식** — 주변보다 아주 밝은 곳을 물 고임 후보로 따로 표시한다

## 빠르게 시작하기

```bash
git clone https://github.com/belluga634-code/pothole_system.git
cd pothole_system
pip install -r requirements.txt

python run.py selftest     # 계획서의 손 계산 40가지를 프로그램이 같은 값으로 내는지 확인
python run.py demo         # 광학 계산으로 연습용 영상 · 사진 만들기
python run.py train --synthetic
python run.py detect demo/demo_walk.mp4 --config demo/demo_config.json --gpx demo/demo_walk.gpx --out demo/result
python run.py evaldemo demo/result
```

`demo/result/map.html` 을 브라우저로 열면 지도가 나온다.
직접 찍은 사진은 `python run.py photos <사진폴더> --out out/photos` 로 돌린다.

명령 17가지와 옵션 · 촬영 요령 · 실험 방법은 **[docs/GUIDE.md](docs/GUIDE.md)** 에 있다.

## 결과

### 연습용 영상 (물리 효과 확인)

| 조건 | 5-3 + 5-6 재현율 | 물 고임 후보로 더 잡음 |
|---|---|---|
| 맑은 날 | 60% | — |
| 비 온 다음 날 · 필터 없음 | **0%** | 포트홀 3개 |
| 비 온 다음 날 · 편광 필터 90° | **60%** | — |

### 직접 찍은 통학로 사진 21장 (포트홀 14 · 정상 7)

자리를 하나씩 빼고 학습해, 뺀 자리로 잰 점수다.

| 학습 데이터 | 후보 AUC | 재현율 | 정밀도 | 포트홀 사진 | 정상 사진 |
|---|---|---|---|---|---|
| 공개 데이터만 | 0.86 | 72% | 91% | 11/14 | 6/7 |
| **공개 + 직접 찍은 사진** (`model/judge_ours.npz`) | **0.91** | **97%** | **88%** | **13/14** | **6/7** |

> **이 점수를 과장하지 않는다.** 사진이 21장뿐이라 후보 1~2개가 바뀌면 정밀도가 몇 %씩
> 움직인다. 같은 판정기를 출처가 다른 공개 데이터셋으로 옮겨 재면 AUC가 0.55 ~ 0.78로
> 떨어진다. 남은 실패: 가는 균열(후보가 안 나옴), 자동차, 난간의 줄무늬 그림자.
> 자세한 분석은 [GUIDE 5-4](docs/GUIDE.md#5-4-판정기-학습-5-6) 참고.

## 폴더 구성

```
run.py               명령줄 도구 (selftest · demo · detect · photos · train · physics …)
potholemath/         계산 모듈 — 계획서 5장 · 6장과 1:1
  matrixops.py         5-1 ~ 5-3, 6-5   행렬 C · B · D, 손상 후보 M, 물 고임 후보 W
  region.py            5-4              직선 · 부등식 · 보행 구간 · 소실점
  area.py              5-5              넓이 보정
  classify.py          5-6              가중합 · 경사하강법 · 질감 특징 11개
  physics.py           6장              프레넬 · 브루스터 · 말뤼스 · 스넬 · 겉보기 깊이
  tracking.py          11장             주별 넓이 증가량 추적
model/               학습된 판정기 (.npz)
datasets/ours/       직접 찍은 통학로 사진 21장 + 정답(labels.json)
datasets/*/SOURCE.txt  공개 데이터셋 출처 · 라이선스
notebooks/           Google Colab용 노트북
docs/GUIDE.md        상세 설명서
```

## 데이터 출처

판정기 학습에 아래 공개 데이터셋을 썼다. 사진 자체는 레포에 없다
(`python run.py fetch --list` 로 다시 받는다). Kaggle 데이터셋을 받으려면 Kaggle API 열쇠가 필요하다.

| 데이터셋 | 출처 | 라이선스 |
|---|---|---|
| road-pothole | Hugging Face `hf-vision/road-pothole-segmentation` | CC BY 4.0 |
| pothrgbd | Kaggle `mahyeks/pothrgbd-rgb-and-depth-images-of-potholes` | MIT |
| kaggle-970 | Kaggle `rawatshubham09/pothole-dataset` | CC BY 4.0 |
| chitholian-665 | Kaggle `prathmeshnikam821/pothole-detection-dataset-roboflow` | ODbL v1.0 |

## 쓸 때 지킬 것

- 촬영은 **보행로 위에서만**, 두 명이 한 조로 한다. 비 온 직후에는 웅덩이에 들어가지 않는다.
- 프로그램은 **원본 프레임을 저장하지 않는다.** 분석 격자로 줄인 그림만 남겨 얼굴 · 번호판이 남지 않게 한다.
- **결과는 참고 자료다.** 보수 여부는 담당 기관이 판단한다. 신고는 안전신문고 등 공식 창구로만 한다.

## 라이선스

[MIT](LICENSE). 공개 데이터셋은 각 데이터셋의 라이선스를 따른다.
