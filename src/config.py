import os
from dotenv import load_dotenv
import streamlit as st

load_dotenv()

def get_api_key():
    # 1. Try fetching from Streamlit Cloud Secrets
    try:
        if "GROQ_API_KEY" in st.secrets:
            return st.secrets["GROQ_API_KEY"]
    except Exception:
        pass
    # 2. Fallback to local environment variable / .env file
    return os.getenv("GROQ_API_KEY", "")

class Config:
    # API Keys & DB Locations
    GROQ_API_KEY = get_api_key()
    QDRANT_LOCATION = os.getenv("QDRANT_LOCATION", ":memory:")
    
    # Models & Embeddings
    EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
    LLM_MODEL = "llama-3.3-70b-versatile"
    
    # Text Splitter & Retrieval Settings
    CHUNK_SIZE = 500
    CHUNK_OVERLAP = 50
    TOP_K = 3
    
    # Evaluation Quality Gate Thresholds
    MIN_FAITHFULNESS = 0.75
    MIN_CONTEXT_RECALL = 0.75
    MIN_ANSWER_RELEVANCY = 0.75