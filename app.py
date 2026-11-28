import os
import tempfile
import streamlit as st
from rag_agent import build_vectorstore, run_agentic_rag

st.set_page_config(page_title="Agentic RAG Enterprise Assistant", layout="wide")
st.title("Agentic RAG-Based Enterprise Knowledge Assistant")
st.caption("Context-grounded enterprise document Q&A with relevance verification and structured outputs.")

if not os.getenv("GOOGLE_API_KEY"):
    st.warning("Set your GOOGLE_API_KEY in a .env file or environment variable before running queries.")

uploaded_files = st.file_uploader(
    "Upload Enterprise PDFs (Policies, SOPs, Manuals)",
    type=["pdf"],
    accept_multiple_files=True,
)

if uploaded_files:
    file_names = [f.name for f in uploaded_files]
    if st.session_state.get("indexed_files") != file_names:
        with st.spinner("Chunking documents and building FAISS vector index..."):
            temp_paths = []
            for uploaded in uploaded_files:
                temp_dir = tempfile.mkdtemp()
                file_path = os.path.join(temp_dir, uploaded.name)
                with open(file_path, "wb") as f:
                    f.write(uploaded.read())
                temp_paths.append(file_path)

            st.session_state.vectorstore = build_vectorstore(temp_paths)
            st.session_state.indexed_files = file_names
        st.success(f"Indexed {len(uploaded_files)} document(s): {', '.join(file_names)}")

query = st.text_input("Ask a question about your uploaded enterprise documents:")

if query and "vectorstore" in st.session_state:
    with st.spinner("Retrieving context, verifying relevance, and generating grounded response..."):
        result = run_agentic_rag(query, st.session_state.vectorstore)

    st.subheader("Grounded Answer")
    st.write(result.answer)

    col1, col2 = st.columns(2)
    with col1:
        st.metric("Grounded in Context", "Yes" if result.is_grounded else "No")
    with col2:
        st.metric("Confidence Level", result.confidence)

    st.subheader("Structured Output (JSON)")
    st.json(result.model_dump())
