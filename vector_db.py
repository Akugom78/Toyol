import os
import chromadb
import streamlit as st
import zipfile

# CRITICAL: Fix for Streamlit Cloud Linux SQLite compatibility
try:
    import pysqlite3
    import sys
    sys.modules['sqlite3'] = pysqlite3
except ImportError:
    pass

DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "chroma_db")
ZIP_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "chroma_db.zip")
COLLECTION_NAME = "atc_knowledge"

# AUTO-EXTRACT ON CLOUD: If DB folder is missing but ZIP exists, extract it
if not os.path.exists(DB_PATH) and os.path.exists(ZIP_PATH):
    print("Extracting database for cloud deployment...")
    with zipfile.ZipFile(ZIP_PATH, 'r') as zip_ref:
        zip_ref.extractall(os.path.dirname(os.path.abspath(__file__)))

@st.cache_resource
def get_chroma_collection():
    client = chromadb.PersistentClient(path=DB_PATH)
    return client.get_or_create_collection(name=COLLECTION_NAME)

def get_unique_documents():
    try:
        collection = get_chroma_collection()
        results = collection.get(include=["metadatas"])
        unique_sources = {
            meta["source"] for meta in results["metadatas"] if meta and "source" in meta
        }
        return sorted(list(unique_sources))
    except Exception as e:
        print(f"Error fetching documents: {e}")
        return []
