FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        gcc \
        g++ \
        libc6-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY . /app

RUN pip install --no-cache-dir . \
    && tomato-grading train \
    && tomato-grading export-plc --verify-compile

EXPOSE 8000

CMD ["tomato-grading", "hmi", "--host", "0.0.0.0", "--port", "8000"]
