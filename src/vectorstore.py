import weaviate
from langchain_community.vectorstores import Weaviate
from embeddings import get_embeddings
from config import WEAVIATE_URL, INDEX_NAME

def get_vectorstore():
    client = weaviate.Client(WEAVIATE_URL)
    embeddings = get_embeddings()
    return Weaviate(
        client = client, 
        index_name=INDEX_NAME, 
        text_key="text", 
        embedding=embeddings,
        by_text=False
        )