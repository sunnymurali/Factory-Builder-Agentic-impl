FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends curl && rm -rf /var/lib/apt/lists/*

COPY vectorservice/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

RUN python -c "import lancedb;  print('lancedb  ok')" && \
    python -c "import uvicorn;  print('uvicorn  ok')" && \
    python -c "import fastapi;  print('fastapi  ok')" && \
    python -c "import pyarrow;  print('pyarrow  ok')" && \
    python -c "import tantivy;  print('tantivy  ok')"

COPY vectorservice/app/ ./app/

RUN mkdir -p /app/storage

ENV LANCEDB_STORAGE_PATH=/app/storage

EXPOSE 6333

CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "6333", "--workers", "1"]
