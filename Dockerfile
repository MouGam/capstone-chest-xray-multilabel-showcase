FROM python:3.12-slim

WORKDIR /workspace

# 시스템 의존성 (OpenCV headless용)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Python 의존성
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 소스 코드 + 워밍업용 샘플 이미지
COPY app/ /workspace/app/
COPY start.sh /workspace/
COPY sample_xray.png /workspace/

# start.sh 실행 권한
RUN chmod +x /workspace/start.sh

# 모델 다운로드 (build 시점)
RUN python -m app.download_models

EXPOSE 8000 8501

# 헬스체크
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

CMD ["/workspace/start.sh"]
