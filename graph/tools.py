import sqlite3
from pathlib import Path
from langchain_core.tools import tool
from rag.hybrid import get_hybrid_retriever

DB_PATH = Path("db/crm.sqlite")
MAX_AUTO_REFUND = 50.0  # Code-level guardrail (cannot be bypassed by prompt injection)


def init_idempotency_table():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
    CREATE TABLE IF NOT EXISTS transactions (
        idempotency_key TEXT PRIMARY KEY,
        order_id TEXT,
        amount REAL,
        action_type TEXT,
        status TEXT
    )""")
    conn.commit()
    conn.close()


@tool
def search_knowledge_base(query: str) -> str:
    """Hybrid search (BM25 + Dense Vector) over company policy documents."""
    retriever = get_hybrid_retriever()
    docs = retriever.invoke(query)
    if not docs:
        return "NO_RELEVANT_POLICY_FOUND"
    return "\n\n---\n\n".join(
        f"[{d.metadata.get('Subsection', 'Policy')}]\n{d.page_content}" for d in docs
    )


@tool
def get_order_details(order_id: str) -> dict:
    """Safely fetch order details using parameterized SQL."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    row = conn.execute("SELECT * FROM orders WHERE order_id = ?", (order_id,)).fetchone()
    conn.close()
    return dict(row) if row else {"error": f"Order {order_id} not found."}


@tool
def execute_refund(
    order_id: str,
    amount: float,
    idempotency_key: str,
    manager_approved: bool = False,
) -> str:
    """Process an idempotent refund with hard code-level monetary guardrails."""
    init_idempotency_table()

    if amount > MAX_AUTO_REFUND and not manager_approved:
        return (
            f"BLOCKED: Refund of ${amount:.2f} exceeds auto-approval limit "
            f"(${MAX_AUTO_REFUND:.2f}) without manager approval."
        )

    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()

    existing = cur.execute(
        "SELECT status FROM transactions WHERE idempotency_key = ?", (idempotency_key,)
    ).fetchone()
    if existing:
        conn.close()
        return f"IDEMPOTENT_SKIP: Refund for {order_id} was already processed ({existing[0]})."

    cur.execute("UPDATE orders SET status = 'refunded' WHERE order_id = ?", (order_id,))
    cur.execute(
        "INSERT INTO transactions (idempotency_key, order_id, amount, action_type, status) VALUES (?, ?, ?, ?, ?)",
        (idempotency_key, order_id, amount, "refund", "completed"),
    )
    conn.commit()
    conn.close()
    return f"SUCCESS: Refund of ${amount:.2f} processed for {order_id}."