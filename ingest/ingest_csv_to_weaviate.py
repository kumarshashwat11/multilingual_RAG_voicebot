import pandas as pd
from langchain_community.document_loaders import CSVLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_experimental.text_splitter import SemanticChunker
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Weaviate
import weaviate
# import weaviate.classes as wvc
# from weaviate.classes.config import Configure, Property, DataType
# from weaviate.connect import ConnectionParams
import os
import time

# Config
CSV_PATH = "data/schemes.csv"
WEAVIATE_URL = "http://localhost:8080"
WEAVIATE_PORT = 8080  
HF_MODEL = "intfloat/multilingual-e5-large"
CHUNK_SIZE = 800
CHUNK_OVERLAP = 200
INDEX_NAME = "SchemesIndex"

# Connect to Docker version of Weaviate
client = weaviate.Client(
    url = WEAVIATE_URL,
    # ConnectionParams(
    # http={
    #         "host": "localhost",
    #         "port": 8080,
    #         "secure": False,
    #     },
    # grpc={
    #         "host": "localhost",
    #         "port": 50051,
    #         "secure": False,
    #     }
    )

    # additional_headers={"X-OpenAI-Api-Key": ""}
    # embedded_options=weaviate.connect_to_embedded(
    #     persistence_data_path="./.weaviate_embedded",
    #     port=8081,
    #     grpc_port=50061

# client.connect()
# Increase startup timeout (default is 30s → too short on some machines)
# start_time = time.time()
# while not client.is_ready():
#     if time.time() - start_time > 120:  # Wait up to 2 minutes
#         raise TimeoutError("Weaviate Embedded failed to start in 120s")
#     print("   Waiting for Weaviate to be ready...")
#     time.sleep(5)

print(f"Weaviate Embedded is READY!")
# print(f"   HTTP: {client._connection._http_url}")
# print(f"   gRPC: {client._connection._grpc_url}")
# Delete existing index if exists
if client.schema.exists(INDEX_NAME):
    client.schema.delete_class(INDEX_NAME)
    print(f"Deleted old class: {INDEX_NAME}")

# Ingest
def ingest_csv():
    loader = CSVLoader(file_path=CSV_PATH, encoding="utf-8")
    docs = loader.load()
    # Concat multilingual content
    for doc in docs:
        kv = {}

        for line in doc.page_content.split("\n"):
            if ": " in line:
                key, val = line.split(": ", 1)
                kv[key.strip().lower()] = val.strip()

        # Combine multilingual fields
        combined = (
            f"English: {kv.get('english', '')}\n"
            f"Hindi: {kv.get('hindi', '')}\n"
            f"Punjabi: {kv.get('punjabi', '')}"
        )

        doc.page_content = combined.strip()
        doc.metadata.update({
            "scheme_name": kv.get("scheme_name", ""),
            "category": kv.get("category", ""),
            "url": kv.get("url", ""),
            "Sl": kv.get("Sl", ""),
        })

    return docs

# Hybrid Chunking: Recursive + Semantic
embeddings = HuggingFaceEmbeddings(model_name=HF_MODEL)
def hybrid_split(docs):
    rec_splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE,
                                                  chunk_overlap=CHUNK_OVERLAP)
    chunks = rec_splitter.split_documents(docs)
    sem_splitter = SemanticChunker(embeddings=embeddings)    
    return sem_splitter.split_documents(chunks)  # Refine with semantic

# Create Weaviate Schema
schema = {
    "classes": [
        {
            "class": INDEX_NAME,
            "vectorizer": "none",
            "properties": [
                {"name": "text", "dataType": ["text"]},
                {"name": "scheme_name", "dataType": ["text"]},
                {"name": "category", "dataType": ["text"]},
                {"name": "url", "dataType": ["text"]},
                {"name": "sid", "dataType": ["text"]},
            ],
        }
    ]
}

client.schema.create(schema)
print("Schema created.")

  


if __name__ == "__main__":
    docs = ingest_csv()
    # Index into Weaviate Embedded
    chunks = hybrid_split(docs)
    vectorstore = Weaviate.from_documents(
            documents = chunks,
            embedding= embeddings,
            client=client, 
            index_name=INDEX_NAME,
            text_key="text",
            by_text=False
              
            # attributes = ["scheme_name", "category", "url", "sid"],
            
        )
    print("Ingestion complete.") 


#docker compose up -d
#uv run python ingest/ingest_csv_to_weaviate.py