FROM python:3.10-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY ingest/ ./ingest/
COPY src/ ./src/
COPY data/ ./data/

# Run ingestion on start (or manually)
CMD ["python", "ingest/ingest_csv_to_weaviate.py"] && ["python", "src/app.py"]