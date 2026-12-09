import hashlib
import os
import secrets
from pathlib import Path
from tempfile import TemporaryDirectory

import streamlit as st

from rag_agent import build_vectorstore, run_agentic_rag

st.set_page_config(page_title="Enterprise Knowledge Assistant", layout="wide")
st.title("Enterprise Knowledge Assistant")
st.caption("Ask questions about PDF policies and get an answer with source references.")

access_token = os.getenv("DEMO_ACCESS_TOKEN", "")
hosted = bool(os.getenv("RENDER") or os.getenv("REQUIRE_DEMO_TOKEN"))
if hosted and not access_token.strip():
    st.warning("This hosted demo isn't configured for private access yet.")
    st.stop()

if access_token and not st.session_state.get("demo_unlocked"):
    with st.form("demo_login", clear_on_submit=True):
        token = st.text_input("Private demo access token", type="password")
        if st.form_submit_button("Unlock demo"):
            if secrets.compare_digest(token.encode(), access_token.encode()):
                st.session_state.demo_unlocked = True
                st.rerun()
            st.error("Invalid demo access token.")
    st.stop()

if not os.getenv("GOOGLE_API_KEY", "").strip():
    st.warning("Set GOOGLE_API_KEY in your private environment before running queries.")
    st.stop()

st.info("Use the fictional sample policy or upload non-sensitive PDFs only. Document excerpts and questions are sent to Gemini.")
sample = Path(__file__).parent / "docs" / "sample_policy.pdf"
using_sample = st.toggle("Use the sample policy", value=True)
if using_sample:
    files = [(sample.name, sample.read_bytes())]
else:
    uploads = st.file_uploader("Upload up to three PDFs (10 MB each)", type=["pdf"], accept_multiple_files=True)
    files = [(Path(f.name.replace(chr(92), "/")).name[:120], f.getvalue()) for f in uploads]

if not files:
    st.session_state.pop("vectorstore", None)
    st.session_state.pop("indexed_files", None)
    st.stop()
if len(files) > 3 or any(len(data) > 10 * 1024 * 1024 for _, data in files):
    st.error("Use up to three PDFs, no larger than 10 MB each.")
    st.stop()

fingerprint = tuple((name, hashlib.sha256(data).hexdigest()) for name, data in files)
if st.session_state.get("indexed_files") != fingerprint:
    try:
        with st.spinner("Building the document index..."), TemporaryDirectory() as tmp:
            paths, labels = [], {}
            for i, (name, data) in enumerate(files):
                path = Path(tmp) / f"{i}.pdf"
                path.write_bytes(data)
                paths.append(str(path))
                labels[str(path)] = name
            st.session_state.vectorstore = build_vectorstore(paths, labels)
            st.session_state.indexed_files = fingerprint
    except ValueError as exc:
        st.error(str(exc))
        st.stop()
    except Exception:
        st.error("Could not index the PDFs. Check that the files are readable and the Gemini API key and quota are valid.")
        st.stop()

st.success(f"Indexed {len(files)} document(s).")
with st.form("ask"):
    query = st.text_input("Ask about the documents", placeholder="Who approves a work-from-home request?", max_chars=1200)
    submitted = st.form_submit_button("Ask")
if submitted and query.strip():
    try:
        with st.spinner("Retrieving context and preparing an answer..."):
            result = run_agentic_rag(query.strip(), st.session_state.vectorstore)
    except Exception:
        st.error("Gemini could not complete the request. Check your model access and API quota.")
        st.stop()
    st.subheader("Answer")
    st.write(result.answer)
    col1, col2 = st.columns(2)
    col1.metric("Model-reported grounding", "Yes" if result.is_grounded else "No")
    col2.metric("Model-reported confidence", result.confidence)
    st.subheader("Structured output")
    st.json(result.model_dump())
