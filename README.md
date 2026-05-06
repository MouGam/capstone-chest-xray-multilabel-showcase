# CXR-CAD: Chest X-ray AI Detection System

NIH ChestX-ray14 기반 14개 흉부 질환 Multi-label Classification 시스템.

> ⚠️ **교육 목적으로 개발된 시스템이며 실제 임상 진단에 사용할 수 없습니다.**
> AI 예측 결과는 참고용이며 최종 진단은 의료 전문가가 수행해야 합니다.

---

## 시스템 구조

```
Docker Container
├── FastAPI (:8000)          ← 추론 엔진
│   ├── GET  /health         ← 서버 상태 확인
│   └── POST /predict        ← 이미지 → 14개 질환 확률 + Grad-CAM
│
├── Streamlit (:8501)        ← 판독 보조 대시보드
│   ├── 🎯 시연용 탭          ← Ensemble + TTA + Grad-CAM 고정
│   └── 🔬 테스트용 탭        ← 모델/fold/threshold/TTA 선택 가능
│
└── 모델 가중치 (.pth)        ← HuggingFace에서 자동 다운로드
```

---

## 빠른 시작

### Docker로 실행 (권장)

```bash
docker build -t chestxray-cad .
docker run -p 8000:8000 -p 8501:8501 chestxray-cad
```

접속:
- 대시보드: http://localhost:8501
- API: http://localhost:8000
- Swagger: http://localhost:8000/docs

### 로컬 실행

```bash
# 1. 의존성 설치
pip install -r requirements.txt

# 2. 모델 다운로드 (최초 1회, ~475MB)
python -m app.download_models

# 3. FastAPI + Streamlit 동시 실행
bash start.sh
```

---

## 설정 변경 방법

모든 설정값은 `app/config.py` 한 곳에서 관리합니다.

### Threshold 업데이트 (미확정 → 확정 시)

현재는 모든 질환에 0.5가 기본값으로 적용됩니다.
Youden's J 기반 최적 threshold 확정 후 아래 방법으로 업데이트하세요.

**방법 1: thresholds.json 파일 추가 (권장)**

```json
// models/densenet121/thresholds.json
{
  "Atelectasis": 0.42,
  "Cardiomegaly": 0.35,
  "Consolidation": 0.38,
  "Edema": 0.41,
  "Effusion": 0.45,
  "Emphysema": 0.29,
  "Fibrosis": 0.33,
  "Hernia": 0.21,
  "Infiltration": 0.48,
  "Mass": 0.36,
  "Nodule": 0.39,
  "Pleural_Thickening": 0.37,
  "Pneumonia": 0.32,
  "Pneumothorax": 0.28
}
```

파일이 있으면 서버 재시작 시 자동으로 로드됩니다.

**방법 2: config.py 직접 수정**

```python
# app/config.py
DEFAULT_THRESHOLDS = {
    "Atelectasis": 0.42,
    # ... 나머지 질환
}
```

### Best fold 변경

```python
# app/config.py
BEST_FOLDS = {
    "densenet121": 0,       # fold 0이 Test AUROC 0.8351로 최고
    "efficientnet_b4": 2,   # fold 2가 Val AUROC 0.8331로 최고
}
```

---

## 모델 성능

### 모델별 Test AUROC (gamma=0, NIH ChestX-ray14 기준)

| 모델 | 단독 Best fold AUROC | 5-fold Ensemble AUROC |
|------|---------------------|----------------------|
| DenseNet-121 | 0.8351 (fold 0) | 0.8475 |
| EfficientNet-B4 (380px) | 0.8459 (fold 2) | - |
| **2-Model Ensemble** | - | **0.8520** |

### DenseNet-121 Fold별 성능 (Test set, gamma=0)

| Fold | AUROC | AUPRC | ECE |
|------|-------|-------|-----|
| **0 (best)** | **0.8351** | 0.2475 | 0.2298 |
| 1 | 0.8320 | 0.2510 | 0.2157 |
| 2 | 0.8326 | 0.2403 | 0.2174 |
| 3 | 0.8319 | 0.2533 | 0.2462 |
| 4 | 0.8327 | 0.2509 | 0.2323 |

### EfficientNet-B4 Fold별 성능 (CV, gamma=0)

| Fold | Val AUROC | AUPRC | ECE |
|------|-----------|-------|-----|
| 0 | 0.8289 | 0.2315 | 0.2407 |
| 1 | 0.8301 | 0.2395 | 0.2606 |
| **2 (best)** | **0.8331** | 0.2599 | 0.2331 |
| 3 | 0.8289 | 0.2520 | 0.2394 |
| 4 | 0.8320 | 0.2479 | 0.2538 |

---

## API 명세

### GET /health

```json
{
  "status": "healthy",
  "model_loaded": true,
  "models_available": {
    "densenet121": [0, 1, 2, 3, 4],
    "efficientnet_b4": [0, 1, 2, 3, 4]
  },
  "timestamp": "2026-01-28T10:30:00Z"
}
```

### POST /predict

**파라미터 (multipart/form-data):**

| 파라미터 | 타입 | 기본값 | 설명 |
|---------|------|--------|------|
| `file` | file | - | PNG/JPEG 이미지 (필수) |
| `model` | str | `ensemble` | `ensemble` \| `densenet` \| `efficientnet` |
| `fold` | str | `best` | `best` \| `0`~`4` \| `all` |
| `threshold_mode` | str | `default` | `default` \| `fixed` \| `custom` |
| `threshold_value` | float | `0.5` | `custom` 모드일 때 사용 (0.0~1.0) |
| `tta` | bool | `true` | H-Flip TTA 적용 여부 |
| `gradcam` | bool | `true` | Grad-CAM 생성 여부 |

**응답 예시:**

```json
{
  "predictions": {
    "Cardiomegaly": 0.968,
    "Fibrosis": 0.735,
    ...
  },
  "thresholds": {"Cardiomegaly": 0.5, ...},
  "detected": ["Cardiomegaly", "Fibrosis"],
  "gradcam_base64": {
    "Cardiomegaly": "iVBORw0KGgo...",
    "Fibrosis": "iVBORw0KGgo..."
  },
  "inference_time_ms": 312,
  "config": {"model": "ensemble", "fold": "best", "tta": true, "threshold_mode": "default"}
}
```

---

## 테스트

```bash
# 유닛 테스트 실행 (32개)
pytest tests/ -v

# 특정 카테고리만
pytest tests/ -v -k "Preprocessing"
pytest tests/ -v -k "API"
```

### 테스트 항목

| 카테고리 | 항목 수 | 내용 |
|---------|---------|------|
| 전처리 (`TestPreprocessing`) | 8 | 이미지 shape, dtype, 정규화 범위, 에러 처리, TTA |
| 질환 라벨 (`TestDiseaseLabels`) | 6 | 14개 라벨, 알파벳순, 중복 없음, threshold 검증 |
| API 스키마 (`TestAPISchema`) | 8 | /health, /predict, Swagger, 에러 응답 |
| 설정 (`TestConfig`) | 5 | best fold, 입력 크기, 색상 경계, 정규화 상수 |
| 모델 아키텍처 (`TestModelArchitecture`) | 5 | 구조 검증, 출력 크기, Sigmoid 범위 |

---

## 파일 구조

```
capstone-chest-xray-multilabel-showcase/
├── app/
│   ├── config.py          # 설정값 단일 관리 (미확정 값 포함)
│   ├── models.py          # build_model() — 학습 코드와 동일 구조
│   ├── preprocessing.py   # CLAHE + resize + normalize
│   ├── inference.py       # 추론 엔진 (TTA, Ensemble, Grad-CAM)
│   ├── schemas.py         # Pydantic 스키마
│   ├── api.py             # FastAPI 서버
│   ├── dashboard.py       # Streamlit UI
│   └── download_models.py # HuggingFace 다운로드
├── models/                # 가중치 파일 (gitignore)
│   ├── densenet121/       # fold0~4.pth, thresholds.json (선택)
│   └── efficientnet_b4/   # fold0~4.pth, thresholds.json (선택)
├── tests/
│   └── test_api.py        # pytest 유닛 테스트 (32개)
├── reference/             # 학습 코드 (참고용)
├── doc/                   # 요구사항, 설계 문서
├── Dockerfile
├── requirements.txt
└── start.sh
```

---

## 기술 스택

- **추론 서버**: FastAPI + Uvicorn
- **대시보드**: Streamlit
- **모델**: DenseNet-121, EfficientNet-B4 (torchvision, PyTorch)
- **전처리**: OpenCV (CLAHE), torchvision transforms
- **컨테이너**: Docker
- **모델 가중치**: HuggingFace Hub
