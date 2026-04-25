FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends curl && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

RUN python -c "import fastapi;    print('fastapi    ok')" && \
    python -c "import uvicorn;    print('uvicorn    ok')" && \
    python -c "import langgraph;  print('langgraph  ok')" && \
    python -c "import openai;     print('openai     ok')"

COPY app/ ./app/
COPY start_server.py .

EXPOSE 8001

CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8001", "--workers", "1"]
