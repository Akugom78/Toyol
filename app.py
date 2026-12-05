import streamlit as st
import os
from dotenv import load_dotenv
import vector_db
import rag_chain
import pymupdf

load_dotenv()
st.set_page_config(page_title="ATC RAG Assistant", layout="wide")

# 1. AUTHENTICATION
if "authenticated" not in st.session_state:
    st.session_state.authenticated = False

if not st.session_state.authenticated:
    st.title("🔒 Login")
    username = st.text_input("Username")
    password = st.text_input("Password", type="password")
    if st.button("Login"):
        users = st.secrets.get("users", {})
        if username in users and users[username] == password:
            st.session_state.authenticated = True
            st.rerun()
        else:
            st.error("Invalid username or password")
    st.stop()

# 2. SIDEBAR
st.sidebar.title("✈️ ATC RAG Assistant")

if st.sidebar.button("🗑️ Clear Chat"):
    st.session_state.messages = []
    st.session_state.uploaded_text = ""
    if "uploaded_file_name" in st.session_state:
        del st.session_state.uploaded_file_name
    st.rerun()

docs = vector_db.get_unique_documents()
with st.sidebar.expander("📚 Knowledge Base", expanded=False):
    if docs:
        st.success(f"Found {len(docs)} documents")
        search_query = st.text_input("🔍 Search documents...", key="doc_search")
        filtered_docs = [doc for doc in docs if search_query.lower() in doc.lower()]
        if filtered_docs:
            for doc in filtered_docs:
                st.text(f"📄 {doc}")
        else:
            st.info("No documents match your search.")
    else:
        st.warning("No documents found. Run build_database.py first.")

st.sidebar.markdown("---")
st.sidebar.subheader("📎 Upload Document")
uploaded_file = st.sidebar.file_uploader("Upload a PDF for ad-hoc tasks", type=["pdf"])

uploaded_text = ""
if uploaded_file is not None:
    if "uploaded_file_name" not in st.session_state or st.session_state.uploaded_file_name != uploaded_file.name:
        st.session_state.uploaded_file_name = uploaded_file.name
        with st.spinner("Processing uploaded document..."):
            try:
                doc = pymupdf.open(stream=uploaded_file.read(), filetype="pdf")
                uploaded_text = "".join(page.get_text() for page in doc).strip()
                st.session_state.uploaded_text = uploaded_text
                st.sidebar.success(f"✅ Processed: {uploaded_file.name}")
            except Exception as e:
                st.sidebar.error(f"Failed to read PDF: {e}")
                st.session_state.uploaded_text = ""
    else:
        uploaded_text = st.session_state.get("uploaded_text", "")

# 3. MAIN CHAT
st.title("✈️ ATC RAG Assistant")

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if prompt := st.chat_input("Ask a question about ATC procedures..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    
    with st.chat_message("assistant"):
        with st.spinner("Searching documents and thinking..."):
            collection = vector_db.get_chroma_collection()
            results = collection.query(query_texts=[prompt], n_results=10, include=["documents", "metadatas"])
            docs_list = results["documents"][0]
            metas_list = results["metadatas"][0]
            context_with_refs = []
            for i, doc in enumerate(docs_list):
                meta = metas_list[i]
                source = meta.get("source", "Unknown Source")
                context_with_refs.append(f"[Source: {source}]\n{doc}")
            db_context = "\n\n---\n\n".join(context_with_refs)
            
            # CRITICAL FIX: Use st.write_stream to consume the generator
            response_text = st.write_stream(rag_chain.query_rag(
                chat_history=st.session_state.messages,
                context_with_refs=db_context,
                uploaded_text=uploaded_text
            ))
                
    st.session_state.messages.append({"role": "assistant", "content": response_text})
