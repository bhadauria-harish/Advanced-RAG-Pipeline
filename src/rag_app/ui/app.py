import httpx
import streamlit as st

from rag_app.core.config import get_settings

settings = get_settings()
API_URL = settings.api_base_url

st.set_page_config(page_title="Advanced RAG", layout="wide")
st.title("Advanced RAG Assistant")

if "messages" not in st.session_state:
    st.session_state.messages = []

# --- Sidebar: Status, Live PDF Upload, Runtime Toggles ---
with st.sidebar:
    st.header("Knowledge Base")
    try:
        health = httpx.get(f"{API_URL}/health", timeout=5.0).json()
        st.success(f"Backend Online | {health['total_chunks']} chunks")
        if health["indexed_files"]:
            st.caption("Indexed PDFs:")
            for fname in health["indexed_files"]:
                st.markdown(f"- `{fname}`")
        else:
            st.info("No PDFs indexed yet. Upload one below.")
    except Exception:
        st.error(f"FastAPI backend unreachable at {API_URL}")
        st.stop()

    st.divider()
    st.subheader("Upload PDF")
    uploaded_file = st.file_uploader("Add a PDF to the vector + BM25 index", type=["pdf"])
    if uploaded_file and st.button("Upload & Index", use_container_width=True):
        with st.spinner("Chunking, embedding & syncing BM25..."):
            files = {"file": (uploaded_file.name, uploaded_file.getvalue(), "application/pdf")}
            resp = httpx.post(f"{API_URL}/ingest", files=files, timeout=180.0)
            if resp.status_code == 200:
                data = resp.json()
                if data["skipped"]:
                    st.info(f"`{data['filename']}` was already indexed.")
                else:
                    st.success(f"Indexed `{data['filename']}` (+{data['chunks_added']} chunks).")
                st.rerun()
            else:
                st.error(resp.text)

    st.divider()
    st.subheader("Pipeline Toggles")
    use_routing = st.toggle("Query Routing & Strategy Selection", value=health["toggles"]["routing"])
    use_hybrid = st.toggle("Hybrid Search (Dense + BM25)", value=health["toggles"]["hybrid_search"])
    use_dedup = st.toggle("Deduplication", value=health["toggles"]["deduplication"])
    use_reranking = st.toggle("Cross-Encoder Reranker", value=health["toggles"]["reranking"])
    use_self_correction = st.toggle("Self-Correction Loops", value=health["toggles"]["self_correction"])

# --- Chat History ---
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and "meta" in msg:
            meta = msg["meta"]
            with st.expander(
                f"Trace | Route: {meta['route']} | Strategy: {meta['strategy'] or 'N/A'} | {meta['latency_ms']} ms"
            ):
                st.caption(
                    f"Retries — Retrieval: {meta['rewrite_count']} | "
                    f"Hallucination: {meta['hallucination_count']} | "
                    f"Sufficiency: {meta['insufficiency_count']}"
                )
                for idx, src in enumerate(meta["sources"], 1):
                    score_str = f" | score: {src['rerank_score']}" if src["rerank_score"] is not None else ""
                    page_str = f" (p.{src['page']})" if src["page"] is not None else ""
                    st.markdown(f"**[{idx}] `{src['source_file']}`{page_str}{score_str}**")
                    st.write(src["content"])

# --- Chat Input ---
if prompt := st.chat_input("Ask a question about your PDFs or the web..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    payload = {
        "question": prompt,
        "overrides": {
            "routing": use_routing,
            "hybrid_search": use_hybrid,
            "deduplication": use_dedup,
            "reranking": use_reranking,
            "self_correction": use_self_correction,
        },
    }

    with st.chat_message("assistant"):
        with st.spinner("Running RAG pipeline..."):
            resp = httpx.post(f"{API_URL}/query", json=payload, timeout=120.0)
            if resp.status_code == 200:
                data = resp.json()
                st.markdown(data["answer"])
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": data["answer"],
                    "meta": data,
                })
                st.rerun()
            else:
                st.error(f"Error {resp.status_code}: {resp.text}")