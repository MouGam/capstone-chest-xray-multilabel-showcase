# 서빙 파이프라인 설계

## 1. 전체 구조

```
Docker Container
├── FastAPI (:8000)          ← 추론 엔진 (ONNX Runtime)
│   ├── POST /predict        ← 이미지 → 14개 질환 확률 + Grad-CAM
│   └── GET /health          ← 상태 확인
│
├── Streamlit (:8501)        ← UI
│   ├── [시연용 탭]           ← best 모델 고정, Top-1 Grad-CAM, 단순 UI
│   └── [테스트용 탭]         ← 모델/fold/threshold/Grad-CAM 모델 선택 가능
│
└── 모델 가중치
    ├── .onnx               ← ONNX Runtime 추론용 (빠름)
    └── .pth                ← PyTorch Grad-CAM용 (lazy load)
```

FastAPI와 Streamlit은 같은 컨테이너 내에서 localhost로 통신.
Streamlit → `http://localhost:8000/predict` 호출.

### 1.1 설계 원본 대비 변경점

| 항목 | 원본 설계 | 현재 구현 | 변경 이유 |
|------|-----------|-----------|-----------|
| 추론 엔진 | PyTorch 직접 | **ONNX Runtime** | CPU에서 20~40% 빠름. 추론 316ms (기준 500ms 이내 달성) |
| Grad-CAM | 추론과 함께 | **추론과 분리 측정** | 요구사항의 500ms는 "추론 시간"이므로 Grad-CAM은 별도 측정 |
| Grad-CAM 모델 | DenseNet 고정 | **DenseNet/EfficientNet 선택 가능** | 테스트 탭에서 모델별 Grad-CAM 비교 가능 |
| 전처리 | 모델마다 독립 | **CLAHE 1회 → 두 크기 resize** | Ensemble 시 CLAHE 중복 제거 (~10ms 절약) |
| 시연용 Grad-CAM | 탐지 질환 전체 | **Top-1만** | 시연 UI 단순화 |
| 질환 표시 | 영문만 | **한국어 + 영문** | UI에서 "심비대증 (Cardiomegaly)" 형식 표시 |
| Bool 파라미터 | FastAPI `bool` Form | **`str` → 수동 변환** | `bool("false")==True` 버그 회피 |
| 가중치 형식 | .pth만 | **.pth + .onnx** | .onnx는 추론, .pth는 Grad-CAM(backward 필요)에 사용 |
| 모델 로드 | 시작 시 전체 | **ONNX warm-up + PyTorch lazy load** | Grad-CAM 미요청 시 PyTorch 미로드로 메모리 절약 |
| 응답 필드 | inference_time_ms | **inference_time_ms + gradcam_time_ms + log** | 추론/Grad-CAM 시간 분리 + 단계별 처리 로그 |

---

## 2. 테스트용 탭 설계

보고서 작성을 위해 다양한 설정으로 추론하고 결과를 비교하는 용도.

### 2.1 사이드바 설정 항목

```
[모델 선택] (radio)
  ○ DenseNet-121 단독
  ○ EfficientNet-B4 단독
  ○ Ensemble (DenseNet + EfficientNet)

[Fold 선택] (selectbox)
  - Best fold (기본값)
  - Fold 0 / 1 / 2 / 3 / 4
  - All folds soft voting

[Threshold 방식] (radio)
  ○ 기본값 (thresholds.json 또는 0.5)
  ○ 고정 0.5
  ○ 커스텀 슬라이더 (0.0 ~ 1.0)

[TTA] (checkbox)
  □ H-Flip TTA 적용

[Grad-CAM] (checkbox)
  □ Grad-CAM 표시

[Grad-CAM 모델] (radio, ensemble 선택 시에만 표시)
  ○ DenseNet-121 (224px)
  ○ EfficientNet-B4 (380px)
```

### 2.2 메인 영역

```
┌─────────────────────────────────────────────────┐
│ [이미지 업로드 / 드래그앤드롭]                      │
├─────────────────────────────────────────────────┤
│  📋 백엔드 처리 로그 (접기/펼치기)                  │
│    0ms — 이미지 수신                              │
│    7ms — 전처리 (CLAHE)                          │
│  316ms — ONNX 추론 완료 — Ensemble + TTA (316ms)  │
│  324ms — Grad-CAM 시작 — [Cardiomegaly]          │
│ 2380ms — Grad-CAM 완료 (2055ms)                  │
├─────────────────────────────────────────────────┤
│                                                 │
│  원본 이미지        Grad-CAM 오버레이              │
│  ┌──────────┐     ┌──────────┐                  │
│  │          │     │          │                  │
│  │          │     │  (히트맵)  │                  │
│  │          │     │          │                  │
│  └──────────┘     └──────────┘                  │
│                                                 │
│  추론: 316ms + Grad-CAM: 2055ms                  │
│  모델: ensemble | fold: best                     │
│  TTA: ON | Threshold: fixed                     │
│  Grad-CAM: densenet121                          │
│                                                 │
├─────────────────────────────────────────────────┤
│  14개 질환 확률 막대그래프 (한국어 + 영문)           │
│                                                 │
│ 🔴 **심비대증 (Cardiomegaly)**  ████████  0.968  │
│ 🟡 섬유증 (Fibrosis)           █████     0.535  │
│ 🟢 무기폐 (Atelectasis)        ████      0.404  │
│  ...                                           │
│                                                 │
└─────────────────────────────────────────────────┘
```

### 2.3 FastAPI 요청 스펙

```
POST /predict
Content-Type: multipart/form-data

Parameters:
  file: 이미지 파일 (PNG/JPEG)
  model: "densenet" | "efficientnet" | "ensemble"
  fold: "best" | "0" | "1" | "2" | "3" | "4" | "all"
  threshold_mode: "default" | "fixed" | "custom"
  threshold_value: float (custom일 때만)
  tta: "true" | "false"              ← str로 수신 (bool 파싱 버그 회피)
  gradcam: "true" | "false"
  gradcam_model: "densenet" | "efficientnet"   ← ensemble 시 Grad-CAM 모델 선택
  gradcam_top1_only: "true" | "false"          ← 시연용: top-1만

Response:
{
  "predictions": {
    "Atelectasis": 0.504,
    "Cardiomegaly": 0.968,
    ...
  },
  "thresholds": {
    "Atelectasis": 0.5,
    ...
  },
  "detected": ["Cardiomegaly", "Fibrosis", ...],
  "gradcam_base64": {                     // dict (질환명 → base64 PNG)
    "Cardiomegaly": "iVBORw0KGgo..."
  },
  "inference_time_ms": 316,               // ONNX 추론만 (500ms 기준)
  "gradcam_time_ms": 2055,                // Grad-CAM만 (별도 측정)
  "log": [                                // 단계별 처리 로그
    {"step": "이미지 수신", "elapsed_ms": 0},
    {"step": "ONNX 추론 완료 — Ensemble + TTA (316ms)", "elapsed_ms": 324},
    ...
  ],
  "config": {
    "model": "ensemble",
    "fold": "best",
    "tta": true,
    "threshold_mode": "fixed",
    "gradcam_model": "densenet121"
  }
}
```

### 2.4 모델 가중치 구조

```
models/
├── densenet121/
│   ├── fold0.pth ~ fold4.pth       ← PyTorch (Grad-CAM backward용, lazy load)
│   ├── fold0.onnx ~ fold4.onnx     ← ONNX Runtime (빠른 추론용)
│   ├── fold0.onnx.data ~ ...       ← ONNX 외부 가중치
│   └── thresholds.json              ← Youden's J (선택, 없으면 0.5)
│
└── efficientnet_b4/
    ├── fold0.pth ~ fold4.pth
    ├── fold0.onnx ~ fold4.onnx
    ├── fold0.onnx.data ~ ...
    └── thresholds.json
```

HuggingFace 소스 (gamma=0.0):
- DenseNet: `MouGam/nih-chestxray14-densenet121` → `outputs/gamma_0.0/fold_{0..4}.pth`
- EfficientNet: `MouGam/nih-chestxray14-efficientnet-B4` → `outputs_effb4_380/gamma_0.0/fold_{0..4}.pth`

Docker build 시 다운로드 + ONNX 변환 자동 실행.

### 2.5 추론 흐름

```
이미지 업로드
  │
  ▼
전처리: CLAHE 1회 적용
  │
  ├── Resize 224x224 → numpy (DenseNet용)
  └── Resize 380x380 → numpy (EfficientNet용)
  │
  ▼
ONNX Runtime 추론 (inference_time_ms 측정 시작)
  ├── DenseNet: ONNX forward (+ H-Flip TTA)
  ├── EfficientNet: ONNX forward (+ H-Flip TTA)
  └── Ensemble: Soft Voting (확률 평균)
  │                              (inference_time_ms 측정 종료)
  ▼
Threshold 적용 → 양성/음성 판정
  │
  ▼
Grad-CAM 요청 시 (gradcam_time_ms 측정 시작)
  ├── PyTorch 모델 lazy load (최초 1회만)
  ├── forward 1회 + backward N회 (탐지 질환별)
  │   └── 시연용: Top-1만, 테스트용: 전체 또는 선택
  └── 히트맵 → base64 PNG
  │                              (gradcam_time_ms 측정 종료)
  ▼
결과 반환 (확률, 판정, Grad-CAM, 추론시간, 로그)
```

---

## 3. 시연용 탭과의 차이

| 항목 | 시연용 탭 | 테스트용 탭 |
|---|---|---|
| 모델 | Ensemble 고정 | 선택 가능 |
| Fold | Best 고정 (DenseNet f0 + EfficientNet f2) | 선택 가능 |
| Threshold | 기본값 (thresholds.json 또는 0.5) | 3가지 방식 |
| TTA | ON 고정 | ON/OFF |
| Grad-CAM | **Top-1만 표시** | ON/OFF + 모델 선택 + 전체/Top-1 |
| Grad-CAM 모델 | DenseNet 고정 | DenseNet/EfficientNet 선택 |
| UI | 단순, 깔끔 | 설정 패널 + 상세 정보 + 로그 |
| 추론 시간 | 표시 (추론 + Grad-CAM 분리) | 표시 (추론 + Grad-CAM 분리) |

---

## 4. Docker 구성

```dockerfile
FROM python:3.12-slim
WORKDIR /workspace

RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 libsm6 libxext6 libxrender-dev curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app/ /workspace/app/
COPY start.sh /workspace/
RUN chmod +x /workspace/start.sh

# 모델 다운로드 + ONNX 변환 (build 시점)
RUN python -m app.download_models

EXPOSE 8000 8501
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1
CMD ["/workspace/start.sh"]
```

```bash
docker build -t chestxray-cad .
docker run -p 8000:8000 -p 8501:8501 chestxray-cad
# 대시보드: http://localhost:8501
# Swagger: http://localhost:8000/docs
```

---

## 5. 성능 측정 결과

| 시나리오 | 추론 시간 (ONNX) | Grad-CAM 시간 | 총 시간 |
|---------|-----------------|--------------|---------|
| Ensemble + TTA (no CAM) | **207ms** | - | 207ms |
| Ensemble + TTA + Top-1 CAM | **316ms** | 2055ms | 2380ms |
| DenseNet 단독 (no TTA, no CAM) | ~80ms | - | ~80ms |

- 추론 500ms 기준 **달성** (ONNX Runtime)
- Grad-CAM은 PyTorch backward 필요 → 별도 측정
