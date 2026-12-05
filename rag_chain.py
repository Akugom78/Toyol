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
            results = list(ddgs.text(f"ICAO SARP OR CAAM CAD OR aviation standard: {query}", max_results=3))
            if results:
                return "\n\n".join([f"Source: {r['href']}\nSnippet: {r['body']}" for r in results])
    except Exception as e:
        return f"Web search failed: {e}"
    return "No web search results found."

def query_rag(chat_history, context_with_refs, uploaded_text=""):
    client = get_qwen_client()
    model_name = os.getenv("QWEN_MODEL_NAME") or st.secrets.get("QWEN_MODEL_NAME", "qwen3.8-max")

    needs_web_search = len(context_with_refs.strip()) < 200
    web_context = ""
    if needs_web_search:
        with st.spinner("Searching ICAO/CAAM standards online..."):
            web_context = search_internet(chat_history[-1]["content"])

    full_context = "--- Local Knowledge Base ---\n"
    full_context += context_with_refs if context_with_refs.strip() else "No local documents found."
    if uploaded_text:
        full_context += "\n\n--- Uploaded Document ---\n" + uploaded_text
    if web_context:
        full_context += "\n\n--- Internet Search (ICAO/CAAM Standards) ---\n" + web_context

    system_prompt = """You are a Senior CAAM Air Traffic Control Safety & Standards Expert.
Your role is to review incoming proposals (like SRAs, UOIs, ROIs) and answer ATC queries based STRICTLY on the provided context.

When asked to review a document, you MUST structure your response into these three sections:
1. 🚨 REGULATORY COMPLIANCE CHECK: Cross-reference the proposal against MATS Vol 1, MATS Vol 2, and CADs. Highlight any violations, contradictions, or missing regulatory references. If it complies, state that clearly.
2. 📝 PROOFREADING & CLARITY: Correct any grammatical errors, spelling mistakes, or awkward phrasing. Ensure standard ICAO/CAAM ATC terminology is used.
3. 💡 SUGGESTED IMPROVEMENTS: Recommend operational, safety, fatigue management, or formatting enhancements to make the document more robust and professional.

CRITICAL RULES:
- Cite the specific Source Filename for every factual claim.
- Format citations at the end: **Reference:** [Source Filename]
- If the answer is not in the context, state clearly: "I cannot find this information in the provided documents."
- Maintain a formal, safety-first, professional CAAM tone.
- For numerical limits, apply logical reasoning."""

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
        # SAFE STREAMING FIX: Check if choices list is not empty before accessing index 0
        for chunk in response:
            if chunk.choices and len(chunk.choices) > 0:
                if chunk.choices[0].delta and chunk.choices[0].delta.content is not None:
                    yield chunk.choices[0].delta.content
    except Exception as e:
        yield f"Error querying the AI: {e}"
