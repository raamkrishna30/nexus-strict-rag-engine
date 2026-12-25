import streamlit as st
from src.ingestion import extract_text_from_file, chunk_text
from src.vector_db import index_chunks, query_vector_db, get_chunk_count, reset_vector_db
from src.rag_engine import generate_rag_response

st.set_page_config(page_title="Nexus Strict RAG Engine", page_icon="⚡", layout="wide")

if "messages" not in st.session_state:
    st.session_state.messages = []

if "loaded_docs" not in st.session_state:
    st.session_state.loaded_docs = []

# Sidebar Control Panel
with st.sidebar:
    st.title("⚡ Control Panel")

    if st.button("🔄 Reset / New Session", use_container_width=True, type="primary"):
        reset_vector_db()
        st.session_state.messages = []
        st.session_state.loaded_docs = []
        st.rerun()

    st.divider()
    chunk_count = get_chunk_count()
    st.metric(label="ACTIVE VECTOR CHUNKS IN DB", value=chunk_count)

    st.divider()
    st.subheader("📎 Upload Knowledge Base")
    uploaded_files = st.file_uploader(
        "Upload PDF / Image Files",
        type=["pdf", "png", "jpg", "jpeg"],
        accept_multiple_files=True
    )

    if st.button("🚀 Process & Index Files", use_container_width=True):
        if uploaded_files:
            with st.spinner("Extracting text and indexing vectors..."):
                for file in uploaded_files:
                    raw_text = extract_text_from_file(file)
                    if raw_text:
                        chunks = chunk_text(raw_text)
                        index_chunks(chunks, file.name)
                        if file.name not in st.session_state.loaded_docs:
                            st.session_state.loaded_docs.append(file.name)
            st.success("Files indexed successfully!")
            st.rerun()
        else:
            st.warning("Please upload at least one file first.")

    if st.session_state.loaded_docs:
        st.info("Loaded Documents:\n" + "\n".join([f"- {d}" for d in st.session_state.loaded_docs]))
    else:
        st.info("No documents loaded yet.")

# Main Chat Interface
st.title("Nexus Strict RAG Engine")
st.caption("Zero-Hallucination Document QA System with Live Web Search Fallback")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if prompt := st.chat_input("Ask anything from your documents or general query..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Analyzing context and generating verified response..."):
            context = query_vector_db(prompt)
            reply = generate_rag_response(prompt, context, st.session_state.messages[:-1])
            st.markdown(reply)

    st.session_state.messages.append({"role": "assistant", "content": reply})
