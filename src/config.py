import os
from dotenv import load_dotenv

load_dotenv()
# Env vars
HF_TOKEN = os.getenv("HF_TOKEN")
if not HF_TOKEN:
    raise ValueError("HF_TOKEN not found in environment variables.")


# Models
EMBEDDING_MODEL = "intfloat/multilingual-e5-large"
STT_MODEL = "small" # "openai/whisper-small"
# STT_MODEL = "ai4bharat/indic-conformer-600m-multilingual"
TTS_MODEL = "ai4bharat/indic-parler-tts"
# TTS_MODEL = "facebook/mms-tts-hin"
# TTS_MODEL = "sarvam-ai/indic-tts-v1"
TRANSLATION_MODEL = "ai4bharat/indictrans2-en-indic-1B"
# TRANSLATION_MODEL = "facebook/nllb-200-distilled-600M"
GENERATION_MODEL = "ai4bharat/IndicBART"
REASONING_LLM = "mistralai/Mistral-7B-Instruct-v0.2"
# REASONING_LLM = "mistralai/Ministral-3-3B-Instruct-2512"

# Vector DB
WEAVIATE_URL = "http://localhost:8080"
INDEX_NAME = "SchemesIndex"

# RAG Config
CHUNK_SIZE = 800
CHUNK_OVERLAP = 200
SIMILARITY_THRESHOLD = 0.7
MEMORY_TURNS = 3
TOP_K = 5
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"