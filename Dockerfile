FROM python:3.12-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY src ./src
RUN mkdir -p /app/data /app/reports /app/mlflow
CMD ["uvicorn", "src.serving:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
