# Agentic RAG-Based Enterprise Knowledge Assistant

An enterprise document Q&A assistant built with **Python**, **LangChain**, **FAISS**, and **Streamlit** that grounds LLM responses strictly in retrieved company documents using a self-correcting retrieval loop, structured JSON outputs, and automated prompt evaluation.

---

## Key Features

- **Agentic Retrieval & Query Rewriting:** Evaluates retrieved context relevance before answering; if initial chunks are insufficient, automatically rewrites the query and re-queries the FAISS vector index.
- **Strict Context Grounding:** Enforces negative prompt constraints so responses rely solely on retrieved enterprise documents, reducing unsupported claims and hallucinations.
- **Structured JSON Outputs:** Uses Pydantic schemas (`answer`, `citations`, `confidence`, `is_grounded`) for predictable, verifiable downstream integration.
- **Chunking & Retrieval Tuning:** Configurable chunk sizes (`800` chars) and overlap (`120` chars) to balance semantic completeness and retrieval precision.
- **Interactive Streamlit UI:** Upload multiple PDFs (policies, SOPs, manuals), inspect grounded responses, and view structured metadata in real time.
- **Prompt & Hallucination Evaluation:** Includes an automated test suite (`eval.py`) to benchmark in-domain recall and out-of-domain rejection accuracy.

---

## Architecture Workflow

```text
User Query
   │
   ▼
FAISS Vector Search (Top-k Chunks)
   │
   ▼
Agentic Relevance Grader ──(Insufficient Context)──► Query Rewriter ──► Re-retrieve
   │
(Relevant Context)
   ▼
Context-Grounded Prompt + Structured Output Schema (Pydantic)
   │
   ▼
Verified Answer + Source/Page Citations + Grounding Flag

## Run Locally

Requires Python 3.12 and a Gemini API key. Copy .env.example to .env, set GOOGLE_API_KEY privately, then run:

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

Use the built-in fictional policy and ask **Who approves a work-from-home request?**
Do not upload confidential documents; excerpts and questions are processed by Gemini.

## Deploy on Render

Create a Blueprint from this repository using render.yaml. Set GOOGLE_API_KEY and a strong, private DEMO_ACCESS_TOKEN in the Render Dashboard. The hosted app blocks document upload and queries until the demo token is entered. It does not need a database or a persistent disk.
