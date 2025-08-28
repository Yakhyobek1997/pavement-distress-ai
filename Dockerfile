
FROM python:3.11-slim

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y git && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# pull yolov5 and patch SELayer
COPY scripts/setup_yolov5.sh ./scripts/setup_yolov5.sh
RUN bash scripts/setup_yolov5.sh || true

# copy project code
COPY configs ./configs
COPY src ./src
COPY ui ./ui

EXPOSE 3000 8501

CMD ["bash", "-lc", "uvicorn src.serving.app:app --host 0.0.0.0 --port 3000"]
