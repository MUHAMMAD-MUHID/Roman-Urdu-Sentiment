FROM python:3.10-slim
RUN apt-get update \
    && apt-get install -y --no-install-recommends openjdk-21-jre-headless procps \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY sentiment ./sentiment
COPY scripts ./scripts
COPY data/challenge.jsonl ./data/challenge.jsonl
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 KAFKA_BROKER=kafka:19092
EXPOSE 8000
CMD ["python", "-m", "sentiment", "serve", "--host", "0.0.0.0"]
