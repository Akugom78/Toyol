import streamlit as st
import os
from dotenv import load_dotenv
import vector_db
import rag_chain
import pymupdf

load_dotenv()
st.set_page_config(page_title="Knowledge Assistance", layout="wide")

# ==========================================
# 1. AUTHENTICATION
# ==========================================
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

# ==========================================
# 2. SIDEBAR
# ==========================================
logo_path = next((p for p in ["caam_logo.png", "assets/caam_logo.png", "logo.png"]
                  if os.path.exists(p)), None)
if logo_path:
    st.sidebar.image(logo_path, width=80)
st.sidebar.title("Knowledge Assistance")

is_drafting_mode = st.sidebar.toggle(
    "📝 Document Drafting Mode",
    help="Turn ON to draft SRAs, UOIs, ROIs, memos, etc."
)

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

# ==========================================
# 3. MAIN HEADER + WELCOME NOTE
# ==========================================
col_logo, col_title = st.columns([1, 10])
with col_logo:
    if logo_path:
        st.image(logo_path, width=70)
with col_title:
    st.title("Knowledge Assistance")

if "messages" not in st.session_state:
    st.session_state.messages = []

if not st.session_state.messages:
    st.markdown(
        """
        > Welcome! I am your **AI-powered ATC & Safety Documentation assistant**,
        > grounded in the CAAM knowledge base. Here's what I can do:

        - 📚 **Answer** questions from indexed manuals (MATS, CADs, AIP, etc.) **with source citations**.
        - 🔍 **Cross-reference** proposals (SRA / UOI / ROI) against regulations and flag violations.
        - 📝 **Draft** documents — toggle *Document Drafting Mode* in the sidebar.
        - 🌐 **Fallback to ICAO** standards online when the answer isn't in the local documents.

        *Tip: Upload a PDF in the sidebar to ask ad-hoc questions about it, and use the*
        *📚 Knowledge Base* *expander to browse indexed documents.*
        """
    )
    st.markdown("---")

# ==========================================
# 4. CHAT INTERFACE
# ==========================================
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if prompt := st.chat_input("Ask a question or request a draft..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        # --- Spinner ONLY around the slow retrieval, NOT around the stream ---
        with st.spinner("Searching documents..."):
            abbreviation_map = {
                'svfr': 'Special VFR', 'ifr': 'Instrument Flight Rules',
                'vfr': 'Visual Flight Rules', 'atco': 'Air Traffic Control Officer',
                'uoi': 'Unit Operation Instruction', 'roi': 'Regional Operation Instruction',
                'sra': 'Safety Risk Assessment', 'notam': 'Notice to Airmen',
                'ssr': 'Secondary Surveillance Radar', 'ils': 'Instrument Landing System',
                'smc': 'Surface Movement Control', 'adc': 'Aerodrome Control',
                'tora': 'Take-Off Run Available', 'toda': 'Take-Off Distance Available',
                'asda': 'Accelerate-Stop Distance Available', 'lda': 'Landing Distance Available',
            }
            search_query = prompt
            for abbr, full_text in abbreviation_map.items():
                if abbr in prompt.lower():
                    search_query += f" {full_text}"

            collection = vector_db.get_chroma_collection()
            results = collection.query(query_texts=[search_query], n_results=12,
                                       include=["documents", "metadatas"])
            docs_list = results["documents"][0]
            metas_list = results["metadatas"][0]
            context_with_refs = []
            for i, doc in enumerate(docs_list):
                meta = metas_list[i]
                source = meta.get("source", "Unknown Source")
                context_with_refs.append(f"[Source: {source}]\n{doc}")
            db_context = "\n\n---\n\n".join(context_with_refs)

        # --- Stream OUTSIDE the spinner to prevent the faded ghost text ---
        response_text = st.write_stream(rag_chain.query_rag(
            chat_history=st.session_state.messages,
            context_with_refs=db_context,
            uploaded_text=uploaded_text,
            is_drafting_mode=is_drafting_mode
        ))

    st.session_state.messages.append({"role": "assistant", "content": response_text})
