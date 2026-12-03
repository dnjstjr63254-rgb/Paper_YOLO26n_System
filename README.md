# YOLO26n 기반 엣지 AI 재활용품 자동 분류 시스템 — 재현 패키지

스마트미디어저널 2026년 7월 특별호 게재 논문의 소프트웨어 평가를
로컬에서 재현하기 위한 자료 묶음.

- 위치: `C:/trash/Paper_YOLO26n_System`
- 총 용량: 약 47 GB (데이터셋 포함)
- 환경: Windows 11, Python 3.11, Ultralytics 8.4.42, PyTorch 2.5.1+cu121, NVIDIA RTX 4080 16GB

---

## 폴더 구조

```
Paper_YOLO26n_System/
├── scripts/              # 데이터·학습·평가·데모 (9개)
├── configs/              # data_aihub_only_70k.yaml, data_aihub_val_v2.yaml
├── weights/
│   ├── pretrained/       # 학습 시작점 (4개)
│   └── trained/          # 논문 학습 완료 (4개)
├── data/
│   ├── aihub_train_70k/  # 학습 70,000장
│   └── aihub_val_v2/     # 검증 10,297장 (train과 0% 중복)
├── logs/
│   ├── val_results.txt               # 로컬 RTX 4080 val 결과
│   ├── jetson_inference_received.txt # Jetson 추론시간 (외부 측정)
│   └── results_csv/                  # epoch별 학습 로그 4종
├── figures/
│   ├── class_samples/    # 논문 그림 3 (클래스별 샘플)
│   └── grid_captures/    # 논문 그림 4 (데이터셋 그리드)
└── README.md
```

---

## 클래스 (7개)

| ID | 이름 | 원본 ZIP 키워드 |
|---|---|---|
| 0 | 금속캔 | 캔류 |
| 1 | 종이 | 종이류 |
| 2 | 페트병 | 페트병 |
| 3 | 플라스틱 | 플라스틱류 |
| 4 | 스티로폼 | 스티로폼 |
| 5 | 비닐 | 비닐 |
| 6 | 유리병 | 유리병 |

---

## 데이터셋

### 원본 출처
- AI Hub "생활폐기물 이미지" (https://aihub.or.kr)
- 로컬 경로: `E:/데이터/생활 폐기물 이미지/Training/`
  - `Training_라벨링데이터.zip` — JSON 라벨
  - `T원천*.zip` — 이미지 (클래스·서브카테고리별 ZIP)

### 공통 변환 규칙
1. `T원천*.zip`에서 `.jpg` 리스트 수집
2. `Training_라벨링데이터.zip`에서 같은 이름의 JSON 매칭
3. JSON `Bounding[]`의 (x1,y1,x2,y2) → YOLO 포맷 (cx,cy,w,h 정규화)
4. 해상도는 JSON `RESOLUTION` 필드 사용 (없으면 1920×1440)

### 데이터셋 구성 규칙

| 데이터셋 | 장수 | 생성 스크립트 | seed | 규칙 |
|---|---|---|---|---|
| aihub_val_v2 | 10,297 | create_aihub_val.py | 123 | 서브카테고리당 최대 500장, 클래스당 1,471장 |
| aihub_train_70k | 70,000 | create_aihub_train.py | 77 | val_v2에 없는 파일 중 클래스당 10,000장 |

### 비중복 보장 사슬
```
AIHub 원본 ZIP (E:/데이터/, 609,927장)
      │
      │ convert_aihub.py (seed=42) → aihub_converted (17,036장, 중간 산출물)
      │                              └─ val_v2 중복 체크용 pool. 패키지에선 삭제됨
      │
      │ create_aihub_val.py (seed=123, converted 제외)
      ▼
aihub_val_v2 (검증, 10,297장)
      │
      │ create_aihub_train.py (seed=77, val_v2 제외)
      ▼
aihub_train_70k (학습, 70,000장)
```
→ **train ∩ val = ∅** 보장. 세 스크립트 전부 서브카테고리별 균등 샘플링.
→ 처음부터 재현 시 `convert_aihub.py`가 1단계로 `aihub_converted`를 재생성함.

---

## 모델 (Ablation 4종)

| 모델 | Params | GFLOPs | Pretrained | Trained |
|---|---|---|---|---|
| YOLOv8n | 3.01M | 8.2 | `weights/pretrained/yolov8n.pt` | `weights/trained/YOLOv8n_best.pt` |
| YOLOv10n | 2.71M | 8.4 | `weights/pretrained/yolov10n.pt` | `weights/trained/YOLOv10n_best.pt` |
| YOLOv11n | 2.59M | 6.4 | `weights/pretrained/yolo11n.pt` | `weights/trained/YOLOv11n_best.pt` |
| **YOLO26n** | **2.51M** | **5.3** | `weights/pretrained/yolo26n.pt` | `weights/trained/YOLO26n.pt` |

공통 학습 설정: 100 epoch, batch 64, imgsz 640, optimizer auto, lr0=0.01, lrf=0.01, warmup 3 epoch, fliplr 0.5

---

## 평가 결과

### 7클래스 성능 (RTX 4080, val 10,297장, FP32)

| 모델 | P | R | mAP50 | mAP50-95 |
|---|---|---|---|---|
| **YOLO26n** | **0.9719** | 0.9649 | 0.9830 | 0.9374 |
| YOLOv8n | 0.9617 | 0.9606 | 0.9829 | 0.9373 |
| YOLOv10n | 0.9641 | **0.9688** | **0.9843** | **0.9415** |
| YOLOv11n | 0.9668 | 0.9643 | 0.9840 | 0.9407 |

출처: `logs/val_results.txt`

### Jetson Orin Nano Super 추론시간 (외부 측정)

| 모델 | Pre(ms) | Inf(ms) | Post(ms) | Total(ms) | FPS |
|---|---|---|---|---|---|
| YOLOv8n | 3.12 | 9.45 | 3.29 | 15.86 | 105.8 |
| YOLOv10n | 3.66 | 10.56 | 2.22 | 16.44 | 94.7 |
| YOLOv11n | 3.78 | 10.69 | 3.67 | 18.13 | 93.5 |
| **YOLO26n** | 3.75 | **10.40** | 3.67 | 17.83 | **96.1** |

출처: `logs/jetson_inference_received.txt` (로컬 재측정 불가)

---

## 스크립트 (9개)

| 파일 | 단계 | 역할 |
|---|---|---|
| convert_aihub.py | 데이터 | AIHub ZIP → aihub_converted (seed=42) |
| create_aihub_val.py | 데이터 | → aihub_val_v2 (seed=123, converted와 비중복) |
| create_aihub_train.py | 데이터 | → aihub_train_70k (seed=77, val_v2와 비중복) |
| visualize_aihub.py | 데이터 | 변환 결과 BBOX 시각화 (검증용) |
| train_aihub_only_70k.py | 학습 | YOLO26n 학습 (메인) |
| train_all_ablation.py | 학습 | YOLOv8n/10n/11n 순차 학습 |
| check_params.py | 평가 | 모델 파라미터 개수 출력 |
| run_val_all.py | 평가 | 4개 모델 val → P/R/mAP + 추론시간 |
| realtime_camera_test.py | 데모 | 웹캠/Jetson 카메라 실시간 추론 |

---

## 재현 실행

### 학습된 가중치로 평가만 (수 분)
```powershell
cd C:\trash\Paper_YOLO26n_System\scripts
python run_val_all.py
```

### 처음부터 (E:/데이터/ 원본 AIHub ZIP 필요, 수십 시간)
```powershell
python convert_aihub.py
python create_aihub_val.py
python create_aihub_train.py
python train_aihub_only_70k.py
python train_all_ablation.py
python run_val_all.py
```

### 실시간 데모
```powershell
python realtime_camera_test.py
```

---

## 시스템 설계 (논문 Ⅲ장)

```
카메라 (USB) → Jetson Orin Nano Super → USB Serial → Arduino Uno R3
                                                       ├─ 서보 2 (SG90): 가이드 회전 (0°/90°/180°)
                                                       └─ 서보 1 (SG90): 플랫폼 틸트
```

- 순차 제어: 서보 2 먼저 (가이드 위치 결정) → 서보 1 나중 (낙하)
- 전원: Jetson DC 12V/2.5A, 서보 모듈 별도 전원 (전원 격리)
- 분류통 3개 (0°/90°/180° 대응)

하드웨어 자체는 시스템 설계 제안이며 수치 측정은 재현 범위 밖.

---

## 다른 PC로 옮길 때

폴더 통째로 이동한 뒤 아래 경로를 새 위치로 수정:
- `configs/*.yaml` 의 `C:/trash/Paper_YOLO26n_System/...`
- `scripts/*.py` 내부 하드코딩된 절대경로
