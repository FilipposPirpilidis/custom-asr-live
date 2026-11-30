FROM python:3.12-slim
WORKDIR /app
COPY requirements-gateway.txt .
RUN pip install --no-cache-dir -r requirements-gateway.txt && useradd --uid 10001 --create-home asr
COPY custom_asr /app/custom_asr
USER asr
EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=8s --start-period=120s CMD python -c "import json,urllib.request; assert json.load(urllib.request.urlopen('http://127.0.0.1:8080/health'))['ready']"
CMD ["uvicorn", "custom_asr.gateway:app", "--host", "0.0.0.0", "--port", "8080", "--ws-max-size", "65536", "--ws-max-queue", "8", "--no-proxy-headers"]
