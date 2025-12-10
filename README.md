# VoiceBot for Indian Government Schemes (Hindi + Punjabi)

A voice-enabled RAG bot for rural/semi-urban users to ask about government schemes in Hindi/Punjabi.

## Features
- Voice input (Live mic + file)
- AI4Bharat Indic STT & TTS
- Multilingual
- Regular updates via `ingest_csv_to_weaviate.py`
- Confidence & hallucination guard

## Quick Start
```bash

# run docker-compose
docker compose up -d
# 1. Ingest data
python ingest/ingest_csv_to_weaviate.py

# 2. Run demo
python src/app.py