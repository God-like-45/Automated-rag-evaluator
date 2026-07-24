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
    GROQ_API_KEY = get_api_key()
    QDRANT_LOCATION = os.getenv("QDRANT_LOCATION", ":memory:")