import sqlite3
from pathlib import Path

DB_PATH = Path("db/crm.sqlite")


def init_db():
    DB_PATH.parent.mkdir(exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()

    cur.execute("""
    CREATE TABLE IF NOT EXISTS customers (
        customer_id TEXT PRIMARY KEY,
        name TEXT,
        tier TEXT,
        email TEXT
    )""")

    cur.execute("""
    CREATE TABLE IF NOT EXISTS orders (
        order_id TEXT PRIMARY KEY,
        customer_id TEXT,
        item TEXT,
        amount REAL,
        status TEXT,
        FOREIGN KEY (customer_id) REFERENCES customers(customer_id)
    )""")

    cur.execute("""
    CREATE TABLE IF NOT EXISTS transactions (
        idempotency_key TEXT PRIMARY KEY,
        order_id TEXT,
        amount REAL,
        action_type TEXT,
        status TEXT
    )""")

    cur.executemany(
        "INSERT OR REPLACE INTO customers VALUES (?, ?, ?, ?)",
        [
            ("CUST-001", "Aarav Sharma", "VIP", "aarav@example.com"),
            ("CUST-002", "Priya Nair", "Standard", "priya@example.com"),
        ],
    )

    cur.executemany(
        "INSERT OR REPLACE INTO orders VALUES (?, ?, ?, ?, ?)",
        [
            ("ORD-101", "CUST-001", "Wireless Headphones", 120.00, "delivered"),
            ("ORD-102", "CUST-001", "USB-C Cable", 25.00, "damaged"),
            ("ORD-201", "CUST-002", "Mechanical Keyboard", 85.00, "delayed"),
        ],
    )

    conn.commit()
    conn.close()
    print("Database seeded at db/crm.sqlite")


if __name__ == "__main__":
    init_db()