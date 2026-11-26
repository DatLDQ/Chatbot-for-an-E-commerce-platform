import os
import json
import time
from typing import Optional

import aiosqlite

# SQLite: du cho giai doan dau (vai chuc shop). Khi lon hon chuyen sang Postgres -
# moi truy van deu nam trong file nay nen chi can sua 1 cho.
DB_PATH = os.getenv("DB_PATH", "chat_history.db")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS tenants (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    domain TEXT DEFAULT '',
    hotline TEXT DEFAULT '',
    email TEXT DEFAULT '',
    description TEXT DEFAULT '',
    tagline TEXT DEFAULT '',
    greeting TEXT DEFAULT '',
    allowed_origins TEXT DEFAULT '',
    admin_key_hash TEXT NOT NULL,
    plan TEXT NOT NULL DEFAULT 'trial',
    plan_expires_at REAL,
    created_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS conversations (
    session_id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    owner_id TEXT,
    tenant_id TEXT NOT NULL DEFAULT 'hathyo'
);

CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    sources_json TEXT,
    created_at REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_id, id);

CREATE TABLE IF NOT EXISTS usage (
    tenant_id TEXT NOT NULL,
    month TEXT NOT NULL,
    messages INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (tenant_id, month)
);

CREATE TABLE IF NOT EXISTS payments (
    order_code INTEGER PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    plan TEXT NOT NULL,
    months INTEGER NOT NULL DEFAULT 1,
    amount INTEGER NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending',
    checkout_url TEXT,
    created_at REAL NOT NULL,
    paid_at REAL
);
"""

_MIGRATIONS = [
    "ALTER TABLE conversations ADD COLUMN owner_id TEXT",
    "ALTER TABLE conversations ADD COLUMN tenant_id TEXT NOT NULL DEFAULT 'hathyo'",
    "CREATE INDEX IF NOT EXISTS idx_conversations_owner ON conversations(tenant_id, owner_id)",
]


async def _connect() -> aiosqlite.Connection:
    # Xem ghi chu cu: KHONG boc ket qua trong `async with` (aiosqlite se khoi
    # dong thread 2 lan). Dung try/finally + close().
    conn = await aiosqlite.connect(DB_PATH)
    await conn.execute("PRAGMA journal_mode=WAL")
    await conn.execute("PRAGMA busy_timeout=5000")
    conn.row_factory = aiosqlite.Row
    return conn


async def init_db():
    db = await _connect()
    try:
        await db.executescript(_SCHEMA)
        for stmt in _MIGRATIONS:
            try:
                await db.execute(stmt)
            except Exception:
                pass  # cot/index da ton tai
        await db.commit()
    finally:
        await db.close()


# ==================== TENANTS ====================
TENANT_FIELDS = ["name", "domain", "hotline", "email", "description", "tagline", "greeting", "allowed_origins"]


async def create_tenant(tenant_id: str, admin_key_hash: str, plan: str = "trial", plan_expires_at=None, **fields):
    db = await _connect()
    try:
        cols = ["id", "admin_key_hash", "plan", "plan_expires_at", "created_at"]
        vals = [tenant_id, admin_key_hash, plan, plan_expires_at, time.time()]
        for k in TENANT_FIELDS:
            if k in fields and fields[k] is not None:
                cols.append(k)
                vals.append(fields[k])
        await db.execute(
            f"INSERT INTO tenants ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})", vals
        )
        await db.commit()
    finally:
        await db.close()


async def get_tenant(tenant_id: str) -> Optional[dict]:
    db = await _connect()
    try:
        cur = await db.execute("SELECT * FROM tenants WHERE id = ?", (tenant_id,))
        row = await cur.fetchone()
        return dict(row) if row else None
    finally:
        await db.close()


async def get_tenant_by_admin_hash(key_hash: str) -> Optional[dict]:
    db = await _connect()
    try:
        cur = await db.execute("SELECT * FROM tenants WHERE admin_key_hash = ?", (key_hash,))
        row = await cur.fetchone()
        return dict(row) if row else None
    finally:
        await db.close()


async def list_tenants() -> list:
    db = await _connect()
    try:
        cur = await db.execute("SELECT id, name, domain, plan, plan_expires_at, created_at FROM tenants ORDER BY created_at")
        return [dict(r) for r in await cur.fetchall()]
    finally:
        await db.close()


async def update_tenant(tenant_id: str, **fields):
    allowed = {k: v for k, v in fields.items() if k in TENANT_FIELDS + ["plan", "plan_expires_at", "admin_key_hash"]}
    if not allowed:
        return
    db = await _connect()
    try:
        sets = ", ".join(f"{k} = ?" for k in allowed)
        await db.execute(f"UPDATE tenants SET {sets} WHERE id = ?", [*allowed.values(), tenant_id])
        await db.commit()
    finally:
        await db.close()


# ==================== USAGE (dem tin nhan theo thang) ====================
def current_month() -> str:
    return time.strftime("%Y-%m", time.localtime())


async def get_usage(tenant_id: str, month: str = None) -> int:
    db = await _connect()
    try:
        cur = await db.execute(
            "SELECT messages FROM usage WHERE tenant_id = ? AND month = ?", (tenant_id, month or current_month())
        )
        row = await cur.fetchone()
        return int(row[0]) if row else 0
    finally:
        await db.close()


async def increment_usage(tenant_id: str):
    db = await _connect()
    try:
        await db.execute(
            "INSERT INTO usage (tenant_id, month, messages) VALUES (?, ?, 1) "
            "ON CONFLICT(tenant_id, month) DO UPDATE SET messages = messages + 1",
            (tenant_id, current_month()),
        )
        await db.commit()
    finally:
        await db.close()


# ==================== PAYMENTS ====================
async def create_payment(order_code: int, tenant_id: str, plan: str, months: int, amount: int, checkout_url: str):
    db = await _connect()
    try:
        await db.execute(
            "INSERT INTO payments (order_code, tenant_id, plan, months, amount, checkout_url, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (order_code, tenant_id, plan, months, amount, checkout_url, time.time()),
        )
        await db.commit()
    finally:
        await db.close()


async def get_payment(order_code: int) -> Optional[dict]:
    db = await _connect()
    try:
        cur = await db.execute("SELECT * FROM payments WHERE order_code = ?", (order_code,))
        row = await cur.fetchone()
        return dict(row) if row else None
    finally:
        await db.close()


async def mark_payment_paid(order_code: int) -> bool:
    """Tra ve True neu VUA chuyen tu pending -> paid (chong xu ly webhook 2 lan)."""
    db = await _connect()
    try:
        cur = await db.execute(
            "UPDATE payments SET status = 'paid', paid_at = ? WHERE order_code = ? AND status = 'pending'",
            (time.time(), order_code),
        )
        await db.commit()
        return cur.rowcount == 1
    finally:
        await db.close()


async def list_payments(tenant_id: str) -> list:
    db = await _connect()
    try:
        cur = await db.execute(
            "SELECT order_code, plan, months, amount, status, created_at, paid_at FROM payments "
            "WHERE tenant_id = ? ORDER BY created_at DESC LIMIT 50",
            (tenant_id,),
        )
        return [dict(r) for r in await cur.fetchall()]
    finally:
        await db.close()


# ==================== CONVERSATIONS ====================
def _make_title(text: str, max_len: int = 48) -> str:
    text = " ".join(text.split())
    return text if len(text) <= max_len else text[: max_len - 1].rstrip() + "…"


async def ensure_conversation(tenant_id: str, session_id: str, first_message_text: str, owner_id: str):
    now = time.time()
    db = await _connect()
    try:
        cur = await db.execute("SELECT 1 FROM conversations WHERE session_id = ?", (session_id,))
        exists = await cur.fetchone()
        if exists:
            await db.execute("UPDATE conversations SET updated_at = ? WHERE session_id = ?", (now, session_id))
        else:
            await db.execute(
                "INSERT INTO conversations (session_id, tenant_id, title, created_at, updated_at, owner_id) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (session_id, tenant_id, _make_title(first_message_text), now, now, owner_id),
            )
        await db.commit()
    finally:
        await db.close()


async def add_message(session_id: str, role: str, content: str, sources=None):
    now = time.time()
    db = await _connect()
    try:
        await db.execute(
            "INSERT INTO messages (session_id, role, content, sources_json, created_at) VALUES (?, ?, ?, ?, ?)",
            (session_id, role, content, json.dumps(sources, ensure_ascii=False) if sources else None, now),
        )
        await db.execute("UPDATE conversations SET updated_at = ? WHERE session_id = ?", (now, session_id))
        await db.commit()
    finally:
        await db.close()


async def list_conversations(tenant_id: str, owner_id: str, limit: int = 100):
    db = await _connect()
    try:
        cur = await db.execute(
            "SELECT session_id, title, created_at, updated_at FROM conversations "
            "WHERE tenant_id = ? AND owner_id = ? ORDER BY updated_at DESC LIMIT ?",
            (tenant_id, owner_id, limit),
        )
        return [dict(r) for r in await cur.fetchall()]
    finally:
        await db.close()


async def get_messages(session_id: str):
    db = await _connect()
    try:
        cur = await db.execute(
            "SELECT role, content, sources_json, created_at FROM messages WHERE session_id = ? ORDER BY id ASC",
            (session_id,),
        )
        rows = await cur.fetchall()
    finally:
        await db.close()
    return [
        {
            "role": r["role"],
            "content": r["content"],
            "sources": json.loads(r["sources_json"]) if r["sources_json"] else [],
            "created_at": r["created_at"],
        }
        for r in rows
    ]


async def get_conversation_meta(session_id: str) -> Optional[dict]:
    db = await _connect()
    try:
        cur = await db.execute("SELECT tenant_id, owner_id FROM conversations WHERE session_id = ?", (session_id,))
        row = await cur.fetchone()
        return dict(row) if row else None
    finally:
        await db.close()


async def delete_conversation(session_id: str):
    db = await _connect()
    try:
        await db.execute("DELETE FROM messages WHERE session_id = ?", (session_id,))
        await db.execute("DELETE FROM conversations WHERE session_id = ?", (session_id,))
        await db.commit()
    finally:
        await db.close()


async def tenant_stats(tenant_id: str, days: int = 30) -> dict:
    """So lieu cho trang admin cua shop - cung la so lieu de lam case study."""
    since = time.time() - days * 86400
    db = await _connect()
    try:
        cur = await db.execute(
            "SELECT COUNT(*) FROM conversations WHERE tenant_id = ? AND created_at >= ?", (tenant_id, since)
        )
        convs = (await cur.fetchone())[0]
        cur = await db.execute(
            "SELECT m.content FROM messages m JOIN conversations c ON c.session_id = m.session_id "
            "WHERE c.tenant_id = ? AND m.role = 'assistant' AND m.created_at >= ?",
            (tenant_id, since),
        )
        answers = [r[0] for r in await cur.fetchall()]
        cur = await db.execute(
            "SELECT m.content, COUNT(*) n FROM messages m JOIN conversations c ON c.session_id = m.session_id "
            "WHERE c.tenant_id = ? AND m.role = 'user' AND m.created_at >= ? "
            "GROUP BY lower(m.content) ORDER BY n DESC LIMIT 10",
            (tenant_id, since),
        )
        top_questions = [{"question": r[0][:120], "count": r[1]} for r in await cur.fetchall()]
    finally:
        await db.close()
    unanswered_markers = ["chưa có thông tin", "không có thông tin", "liên hệ hotline"]
    unanswered = sum(any(m in a.lower() for m in unanswered_markers) for a in answers)
    return {
        "conversations": convs,
        "answers": len(answers),
        "unanswered": unanswered,
        "answer_rate": round(1 - unanswered / len(answers), 3) if answers else None,
        "top_questions": top_questions,
    }
