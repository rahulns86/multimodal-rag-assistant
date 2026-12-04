"""Streamlit chat UI. It only talks to the REST API, like any real front end would.

Run:  streamlit run ui/app.py      (the API must be running on RAG_API_URL)
"""

import os

import httpx
import streamlit as st

API_URL = os.getenv("RAG_API_URL", "http://localhost:8000")
HEADERS = {"X-API-Key": os.getenv("RAG_API_KEY", "")} if os.getenv("RAG_API_KEY") else {}
TYPE_ICONS = {"pdf": "📄", "pdf-image": "🖼️", "image": "🖼️", "text": "📝", "web": "🌐"}

st.set_page_config(page_title="Multimodal RAG Assistant", page_icon="🔎", layout="wide")
client = httpx.Client(base_url=API_URL, headers=HEADERS, timeout=300)

# ---------------------------------------------------------------- sidebar: knowledge base
with st.sidebar:
    st.header("Knowledge base")
    try:
        health = client.get("/health").json()
        st.success(f"API online, {health['chunks']} chunks indexed")
    except Exception:
        st.error(f"API not reachable at {API_URL}")
        st.stop()

    uploads = st.file_uploader(
        "Add files (PDF, TXT, MD, PNG, JPG)",
        type=["pdf", "txt", "md", "png", "jpg", "jpeg", "webp", "csv"],
        accept_multiple_files=True,
    )
    if uploads and st.button("Ingest files", use_container_width=True):
        with st.spinner("Reading, chunking and embedding..."):
            r = client.post("/ingest/files", files=[("files", (f.name, f.getvalue())) for f in uploads])
        if r.is_success:
            st.success(f"Added {r.json()['chunks']} chunks")
        else:
            st.error(r.text)

    url = st.text_input("Add a web page", placeholder="https://...")
    if url and st.button("Ingest URL", use_container_width=True):
        with st.spinner("Fetching page..."):
            r = client.post("/ingest/url", json={"url": url})
        if r.is_success:
            st.success(f"Added {r.json()['chunks']} chunks")
        else:
            st.error(r.json().get("detail", r.text))

    st.subheader("Sources")
    for s in client.get("/sources").json():
        st.caption(f"{TYPE_ICONS.get(s['source_type'], '•')} {s['source']}  ({s['chunks']} chunks)")

    st.subheader("Search settings")
    types = st.multiselect("Only search these types", list(TYPE_ICONS), default=[])
    top_k = st.slider("Sources per answer", 1, 10, 5)

# ---------------------------------------------------------------- main: chat
st.title("🔎 Multimodal RAG Assistant")
st.caption("Answers come only from your documents, with numbered citations.")

if "history" not in st.session_state:
    st.session_state.history = []

for turn in st.session_state.history:
    with st.chat_message(turn["role"]):
        st.markdown(turn["content"])


def show_citations(citations: list[dict]) -> None:
    with st.expander(f"Sources ({len(citations)})"):
        for c in citations:
            page = f", page {c['page']}" if c.get("page") else ""
            st.markdown(f"**[{c['number']}] {TYPE_ICONS.get(c['source_type'], '')} {c['source']}{page}**")
            st.caption(c["snippet"] + "...")


if question := st.chat_input("Ask about your documents..."):
    st.session_state.history.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Searching and thinking..."):
            r = client.post("/query", json={"question": question, "top_k": top_k, "source_types": types or None})
        if not r.is_success:
            st.error(r.text)
        else:
            data = r.json()
            st.markdown(data["text"])
            if data["citations"]:
                show_citations(data["citations"])
            for w in data.get("warnings", []):
                st.warning(w)
            st.caption(f"{data['latency_ms']} ms")
            st.session_state.history.append({"role": "assistant", "content": data["text"]})
