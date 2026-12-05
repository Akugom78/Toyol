import os
import chromadb
import streamlit as st

try:
    import pysqlite3
    import sys
    sys.modules['sqlite3'] = pysqlite3
except ImportError:
    pass

DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "chroma_db")
COLLECTION_NAME = "atc_knowledge"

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
