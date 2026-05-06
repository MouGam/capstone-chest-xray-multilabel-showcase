"""
Streamlit 판독 보조 대시보드

탭 구성:
  1. 시연용 (Demo)   — Ensemble best fold + TTA + Grad-CAM 고정, 단순 UI
  2. 테스트용 (Test) — 모델/fold/threshold/TTA/Grad-CAM 선택 가능

Streamlit은 모델 파일을 직접 로드하지 않고 반드시 FastAPI와 HTTP 통신만 사용 (MSA 준수).
"""

import base64
import io

import requests
import streamlit as st
from PIL import Image

from app.config import (
    DISEASE_LABELS,
    DISEASE_LABELS_KO,
    RED_THRESHOLD,
    STREAMLIT_API_URL,
    YELLOW_THRESHOLD,
)

st.set_page_config(
    page_title="CXR-CAD: Chest X-ray AI Detection",
    page_icon="🫁",
    layout="wide",
)

API_URL = STREAMLIT_API_URL


# ─────────────────────────────────────────────
# 공통 유틸리티
# ─────────────────────────────────────────────

def check_api_status() -> tuple[bool, str]:
    """API 서버 상태 확인."""
    try:
        resp = requests.get(f"{API_URL}/health", timeout=5)
        if resp.status_code == 200:
            data = resp.json()
            return data.get("model_loaded", False), "연결됨"
        return False, f"오류 (HTTP {resp.status_code})"
    except requests.exceptions.ConnectionError:
        return False, "연결 실패"
    except Exception as e:
        return False, f"오류: {e}"


def get_risk_color(prob: float) -> str:
    if prob >= RED_THRESHOLD:
        return "🔴"
    if prob >= YELLOW_THRESHOLD:
        return "🟡"
    return "🟢"


def get_bar_color(prob: float) -> str:
    if prob >= RED_THRESHOLD:
        return "#FF4B4B"
    if prob >= YELLOW_THRESHOLD:
        return "#FFA500"
    return "#21C354"


def call_predict_api(
    image_bytes: bytes,
    filename: str,
    model: str = "ensemble",
    fold: str = "best",
    threshold_mode: str = "default",
    threshold_value: float = 0.5,
    tta: bool = True,
    gradcam: bool = True,
    gradcam_model: str = "densenet",
    gradcam_top1_only: bool = False,
) -> dict | None:
    """POST /predict 호출."""
    try:
        resp = requests.post(
            f"{API_URL}/predict",
            files={"file": (filename, image_bytes, "image/png")},
            data={
                "model": model,
                "fold": fold,
                "threshold_mode": threshold_mode,
                "threshold_value": str(threshold_value),
                "tta": str(tta).lower(),
                "gradcam": str(gradcam).lower(),
                "gradcam_model": gradcam_model,
                "gradcam_top1_only": str(gradcam_top1_only).lower(),
            },
            timeout=120,
        )
        if resp.status_code == 200:
            return resp.json()
        st.error(f"API 오류 ({resp.status_code}): {resp.json().get('detail', '알 수 없는 오류')}")
        return None
    except requests.exceptions.ConnectionError:
        st.error("FastAPI 서버에 연결할 수 없습니다. 서버가 실행 중인지 확인하세요.")
        return None
    except Exception as e:
        st.error(f"요청 오류: {e}")
        return None


def render_log(log: list[dict]):
    """백엔드 처리 로그를 expander 안에 표시한다."""
    if not log:
        return
    with st.expander("📋 백엔드 처리 로그", expanded=False):
        for entry in log:
            elapsed = entry.get("elapsed_ms", 0)
            step = entry.get("step", "")
            st.markdown(f"`{elapsed:>5}ms` — {step}")


def render_results(result: dict, image_bytes: bytes):
    """추론 결과를 시각화한다."""
    predictions = result["predictions"]
    thresholds = result["thresholds"]
    detected = result["detected"]
    gradcam_dict = result.get("gradcam_base64", {})
    inference_ms = result["inference_time_ms"]
    cfg = result.get("config", {})
    log = result.get("log", [])

    # 백엔드 로그 (결과 상단에 표시)
    render_log(log)

    # 탐지 결과 요약
    if detected:
        detected_ko = [DISEASE_LABELS_KO.get(d, d) for d in detected]
        st.warning(f"⚠️ **탐지된 질환 ({len(detected)}개):** {', '.join(detected_ko)}")
    else:
        st.success("✅ 탐지된 질환 없음 (모든 질환이 threshold 미만)")

    gradcam_ms = result.get("gradcam_time_ms", 0)
    gradcam_label = cfg.get("gradcam_model", "-")
    st.caption(
        f"추론: {inference_ms}ms + Grad-CAM: {gradcam_ms}ms | "
        f"모델: {cfg.get('model', '-')} | "
        f"fold: {cfg.get('fold', '-')} | "
        f"TTA: {'ON' if cfg.get('tta') else 'OFF'} | "
        f"Threshold: {cfg.get('threshold_mode', '-')} | "
        f"Grad-CAM: {gradcam_label}"
    )

    # 이미지 + Grad-CAM 표시
    original_img = Image.open(io.BytesIO(image_bytes))
    if gradcam_dict:
        # 원본 + 탐지 질환별 Grad-CAM을 행 단위로 표시 (한 행에 최대 4개)
        items = [("원본 X-ray", original_img)] + [
            (f"Grad-CAM: {DISEASE_LABELS_KO.get(d, d)}", Image.open(io.BytesIO(base64.b64decode(b64))))
            for d, b64 in gradcam_dict.items()
        ]
        for row_start in range(0, len(items), 4):
            row = items[row_start:row_start + 4]
            cols = st.columns(len(row))
            for col, (caption, img) in zip(cols, row):
                col.image(img, caption=caption, use_container_width=True)
    else:
        st.image(original_img, caption="원본 X-ray", width=400)

    st.markdown("---")

    # 14개 질환 확률 막대그래프
    st.subheader("질환별 예측 확률")

    # 확률 내림차순 정렬
    sorted_diseases = sorted(DISEASE_LABELS, key=lambda d: predictions[d], reverse=True)

    for disease in sorted_diseases:
        prob = predictions[disease]
        threshold = thresholds.get(disease, 0.5)
        color = get_risk_color(prob)
        is_detected = disease in detected
        display_name = DISEASE_LABELS_KO.get(disease, disease)

        label = f"**{display_name}**" if is_detected else display_name
        col1, col2, col3 = st.columns([3, 6, 1])
        col1.markdown(f"{color} {label}")
        col2.progress(prob, text="")
        col3.markdown(f"`{prob:.3f}`")

        if is_detected:
            st.caption(f"  threshold: {threshold:.3f}")


# ─────────────────────────────────────────────
# 메인 UI
# ─────────────────────────────────────────────

def main():
    st.title("🫁 CXR-CAD: Chest X-ray AI Detection System")
    st.caption("교육 목적으로 개발된 시스템. 실제 임상 진단에 사용 불가.")

    # API 상태 표시 (사이드바)
    with st.sidebar:
        model_loaded, status_msg = check_api_status()
        status_icon = "🟢" if model_loaded else "🔴"
        st.markdown(f"**API 상태:** {status_icon} {status_msg}")
        if not model_loaded:
            st.warning(
                "모델이 로드되지 않았습니다.\n\n"
                "`python -m app.download_models` 실행 후 서버를 재시작하세요."
            )
        st.markdown("---")
        st.markdown(f"**API URL:** `{API_URL}`")

    tab_demo, tab_test = st.tabs(["🎯 시연용 (Demo)", "🔬 테스트용 (Testing)"])

    # ─── 시연용 탭 ───
    with tab_demo:
        st.markdown(
            "**Ensemble(DenseNet best + EfficientNet best) + TTA + Grad-CAM** 고정 설정으로 분석합니다."
        )

        uploaded = st.file_uploader(
            "흉부 X-ray 이미지 업로드 (PNG / JPEG)",
            type=["png", "jpg", "jpeg"],
            key="demo_upload",
        )

        if uploaded is not None:
            image_bytes = uploaded.read()

            with st.status("분석 중...", expanded=True) as status:
                st.write("📤 이미지 전송 중...")
                result = call_predict_api(
                    image_bytes=image_bytes,
                    filename=uploaded.name,
                    model="ensemble",
                    fold="best",
                    threshold_mode="default",
                    tta=True,
                    gradcam=True,
                    gradcam_model="densenet",
                    gradcam_top1_only=True,
                )
                if result:
                    st.write(f"✅ 분석 완료 ({result['inference_time_ms']}ms)")
                    status.update(label="분석 완료", state="complete", expanded=False)
                else:
                    status.update(label="분석 실패", state="error", expanded=True)

            if result:
                render_results(result, image_bytes)

    # ─── 테스트용 탭 ───
    with tab_test:
        st.markdown("다양한 설정으로 추론 결과를 비교하여 보고서 작성에 활용하세요.")

        with st.sidebar:
            st.markdown("### 🔬 테스트 설정")

            model_choice = st.radio(
                "모델 선택",
                options=["ensemble", "densenet", "efficientnet"],
                format_func=lambda x: {
                    "ensemble": "Ensemble (DenseNet + EfficientNet)",
                    "densenet": "DenseNet-121 단독",
                    "efficientnet": "EfficientNet-B4 단독",
                }[x],
                key="test_model",
            )

            fold_choice = st.selectbox(
                "Fold 선택",
                options=["best", "0", "1", "2", "3", "4", "all"],
                format_func=lambda x: {
                    "best": "Best fold (기본값)",
                    "all": "All folds soft voting",
                }.get(x, f"Fold {x}"),
                key="test_fold",
            )

            threshold_mode = st.radio(
                "Threshold 방식",
                options=["default", "fixed", "custom"],
                format_func=lambda x: {
                    "default": "기본값 (thresholds.json 또는 0.5)",
                    "fixed": "고정 0.5",
                    "custom": "커스텀 슬라이더",
                }[x],
                key="test_threshold_mode",
            )

            threshold_value = 0.5
            if threshold_mode == "custom":
                threshold_value = st.slider(
                    "커스텀 Threshold",
                    min_value=0.0,
                    max_value=1.0,
                    value=0.5,
                    step=0.01,
                    key="test_threshold_value",
                )

            use_tta = st.checkbox("H-Flip TTA 적용", value=True, key="test_tta")
            use_gradcam = st.checkbox("Grad-CAM 표시", value=True, key="test_gradcam")

            gradcam_model_choice = "densenet"
            if use_gradcam and model_choice == "ensemble":
                gradcam_model_choice = st.radio(
                    "Grad-CAM 모델 (ensemble 시)",
                    options=["densenet", "efficientnet"],
                    format_func=lambda x: "DenseNet-121 (224px)" if x == "densenet" else "EfficientNet-B4 (380px)",
                    key="test_gradcam_model",
                )

        uploaded_test = st.file_uploader(
            "흉부 X-ray 이미지 업로드 (PNG / JPEG)",
            type=["png", "jpg", "jpeg"],
            key="test_upload",
        )

        if uploaded_test is not None:
            image_bytes = uploaded_test.read()

            with st.status("분석 중...", expanded=True) as status:
                st.write("📤 이미지 전송 중...")
                result = call_predict_api(
                    image_bytes=image_bytes,
                    filename=uploaded_test.name,
                    model=model_choice,
                    fold=fold_choice,
                    threshold_mode=threshold_mode,
                    threshold_value=threshold_value,
                    tta=use_tta,
                    gradcam=use_gradcam,
                    gradcam_model=gradcam_model_choice,
                )
                if result:
                    st.write(f"✅ 분석 완료 ({result['inference_time_ms']}ms)")
                    status.update(label="분석 완료", state="complete", expanded=False)
                else:
                    status.update(label="분석 실패", state="error", expanded=True)

            if result:
                render_results(result, image_bytes)


if __name__ == "__main__":
    main()
