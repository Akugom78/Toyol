import os
import streamlit as st
from openai import OpenAI
from duckduckgo_search import DDGS

def get_qwen_client():
    api_key = os.getenv("QWEN_API_KEY") or st.secrets.get("QWEN_API_KEY")
    base_url = os.getenv("QWEN_BASE_URL") or st.secrets.get("QWEN_BASE_URL")
    return OpenAI(api_key=api_key, base_url=base_url)

def search_internet(query: str) -> str:
    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(f"ICAO SARP OR aviation standard procedure: {query}", max_results=3))
            if results:
                return "\n\n".join([f"Source: {r['href']}\nSnippet: {r['body']}" for r in results])
    except Exception as e:
        return f"Web search failed: {e}"
    return "No web search results found."

# CRITICAL FIX: Added is_drafting_mode=False to the function signature
def query_rag(chat_history, context_with_refs, uploaded_text="", is_drafting_mode=False):
    client = get_qwen_client()
    model_name = os.getenv("QWEN_MODEL_NAME") or st.secrets.get("QWEN_MODEL_NAME", "qwen3.8-max")

    needs_web_search = len(context_with_refs.strip()) < 150
    web_context = ""
    if needs_web_search:
        with st.spinner("Local KB incomplete. Searching ICAO/Aviation standards online..."):
            web_context = search_internet(chat_history[-1]["content"])

    full_context = "--- Local Knowledge Base ---\n"
    full_context += context_with_refs if context_with_refs.strip() else "No local documents found."
    if uploaded_text:
        full_context += "\n\n--- Uploaded Document ---\n" + uploaded_text
    if web_context:
        full_context += "\n\n--- Internet Search (ICAO/Aviation Standards) ---\n" + web_context

    if is_drafting_mode:
        system_prompt = """You are a Senior CAAM ATC Document Drafter and Safety Expert.
Your goal is to draft professional, structured aviation documents (SRAs, UOIs, ROIs, Memos) based on the user's request and the provided context.

CRITICAL RULES:
1. ABBREVIATIONS: You inherently understand aviation abbreviations (e.g., SVFR = Special VFR, ATCO = Air Traffic Control Officer). When using context, map abbreviations to their full terms.
2. DRAFTING: Use formal CAAM/ICAO terminology. Structure documents with clear headings, purpose, background, and mitigation measures.
3. FALLBACK TIERS:
   - Tier 1: Use Local/Uploaded documents.
   - Tier 2: If not found, use the Internet Search (ICAO SARPs) context.
   - Tier 3: If truly nowhere, you may draft based on general aviation knowledge, BUT you MUST start your response with: 
     "⚠️ DRAFT WARNING: The following is a generated draft based on general aviation principles. It is not a verified CAAM regulation. Please verify with the relevant authority."
4. Cite sources where applicable."""
    else:
        system_prompt = """You are a Senior CAAM Air Traffic Control Expert and Document Assistant.
Your goal is to answer ATC queries accurately and professionally.

CRITICAL RULES:
1. ABBREVIATIONS: You inherently understand aviation abbreviations (e.g., SVFR = Special VFR, ATCO = Air Traffic Control Officer). When reading context, map abbreviations to their full terms.
2. FALLBACK TIERS:
   - Tier 1: Answer STRICTLY from the Local/Uploaded documents. Cite sources.
   - Tier 2: If the local context lacks the answer, use the Internet Search (ICAO SARPs) context.
   - Tier 3: If the answer is truly nowhere, you may provide a general aviation answer, BUT you MUST start with:
     "⚠️ GENERAL KNOWLEDGE WARNING: This information is based on general aviation principles and is not a specific CAAM regulation. Please verify with official documents."
3. Maintain a formal, safety-first tone."""

    messages = [{"role": "system", "content": system_prompt}]
    for msg in chat_history[:-1]:
        messages.append({"role": msg["role"], "content": msg["content"]})
    
    last_user_msg = chat_history[-1]["content"]
    messages.append({"role": "user", "content": f"{full_context}\n\nUser Question: {last_user_msg}"})

    try:
        response = client.chat.completions.create(
            model=model_name,
            messages=messages,
            temperature=0.1,
            stream=True
        )
        for chunk in response:
            if chunk.choices and len(chunk.choices) > 0:
                if chunk.choices[0].delta and chunk.choices[0].delta.content is not None:
                    yield chunk.choices[0].delta.content
    except Exception as e:
        yield f"Error querying the AI: {e}"
