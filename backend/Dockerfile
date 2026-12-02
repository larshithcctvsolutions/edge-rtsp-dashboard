FROM python:3.11-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libglib2.0-0 libgl1 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt psycopg2-binary
COPY backend ./backend
COPY config/default_config.yaml ./config/default_config.yaml
COPY yolov8n.pt ./yolov8n.pt
COPY weights ./weights
ENV PYTHONUNBUFFERED=1 DATA_DIR=/app/data
EXPOSE 8000
CMD ["python", "backend/main.py"]
