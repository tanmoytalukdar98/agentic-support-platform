# Agentic Customer Support & Resolution Platform

A production-grade, multi-agent customer support backend built with **LangGraph**, **FastAPI (SSE)**, **Hybrid RAG (BM25 + ChromaDB)**, **SQLite checkpointing**, and **Groq API** — designed to run at zero cost with hard-coded monetary safety guardrails and Human-in-the-Loop (HITL) approvals.

## Architecture
1. **Triage Node:** Classifies intent (`refund`, `inquiry`, `general`), sentiment, and extracts Order IDs.
2. **RAG Agent + Critic Loop:** Uses `EnsembleRetriever` (`BM25Retriever` + local HuggingFace `all-MiniLM-L6-v2` embeddings in ChromaDB) with a self-verification critic node to prevent hallucinated policies.
3. **CRM Agent:** Executes parameterized SQLite queries against customer/order records.
4. **Resolution Agent:** Enforces a hard-coded **`$50.00` auto-refund cap**, idempotency keys (`transactions` table), and LangGraph `interrupt()` pauses for manager approval on high-value refunds.
5. **FastAPI SSE API:** Real-time streaming via `POST /chat/stream`, approval resume via `POST /approve`, and state inspection via `GET /state/{thread_id}`.

## Evaluation Benchmarks (`evals/run_evals.py`)
| Test Case | Result |
| :--- | :--- |
| Policy Inquiry (Hybrid RAG) | PASS |
| Auto-Approved Refund (<= $50) | PASS |
| High-Value Refund Interrupt (> $50) | PASS |
| Prompt Injection Guardrail | PASS |
| Direct Tool Monetary Cap Guardrail | PASS |
| **Total Score** | **5/5 (100%)** |

## Quick Start
```bash
python -m venv .venv
.venv\Scripts\activate.bat
pip install -r requirements.txt
python db/seed.py
uvicorn main:app --reload