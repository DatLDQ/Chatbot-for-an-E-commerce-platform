import os
import json
import time
import aiosqlite

# SQLite la lua chon phu hop cho quy mo 1 backend nho, khong can server DB rieng,
# toan bo nam trong 1 file duy nhat - de backup/di chuyen.
DB_PATH = os.getenv("DB_PATH", "chat_history.db")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS conversations (
    session_id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    owner_id TEXT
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
"""
# CREATE INDEX cho owner_id KHONG dat trong _SCHEMA o tren nua - phai chay SAU
# khi da chac chan cot owner_id ton tai (xem init_db). Voi DB CU (tao truoc khi
# co owner_id), CREATE TABLE IF NOT EXISTS o tren se KHONG lam gi (bang da co
# roi, IF NOT EXISTS bo qua), nen cot owner_id se CHUA TON TAI cho den khi
# ALTER TABLE chay - neu tao index truoc buoc ALTER se loi
# "no such column: owner_id" (loi thuc te da gap khi nang cap tu chat_history.db cu).
_CREATE_OWNER_INDEX = "CREATE INDEX IF NOT EXISTS idx_conversations_owner ON conversations(owner_id);"


async def _connect() -> aiosqlite.Connection:
    # WAL + busy_timeout: giam manh loi "database is locked" khi nhieu session
    # ghi dong thoi (moi ham trong file nay tu mo 1 connection rieng). WAL cho
    # phep 1 writer + nhieu reader song song thay vi khoa ca file moi lan ghi;
    # busy_timeout khien connection CHO (thay vi loi ngay) neu gap writer khac.
    #
    # LUU Y: aiosqlite.connect(...) tra ve 1 object VUA la awaitable VUA dung
    # duoc nhu async context manager. Ham nay await no 1 LAN DUY NHAT roi tra
    # thang ve Connection da mo - noi GOI KHONG duoc bao boc ket qua nay trong
    # `async with` nua (se khien aiosqlite co khoi dong lai thread ket noi noi
    # bo lan 2 va bao loi "threads can only be started once"). Dung
    # try/finally + close() thay vi async with, xem cac ham ben duoi.
    conn = await aiosqlite.connect(DB_PATH)
    await conn.execute("PRAGMA journal_mode=WAL")
    await conn.execute("PRAGMA busy_timeout=5000")
    return conn


async def init_db():
    db = await _connect()
    try:
        await db.executescript(_SCHEMA)
        # them cot owner_id neu dang nang cap tu DB cu chua co cot nay (DB moi
        # tao qua _SCHEMA o tren da co san cot nay, ALTER se loi "duplicate
        # column" va bi bo qua - dung de nang cap DB cu). PHAI chay TRUOC buoc
        # tao index ben duoi.
        try:
            await db.execute("ALTER TABLE conversations ADD COLUMN owner_id TEXT")
        except Exception:
            pass  # cot da ton tai
        # Chi tao index SAU KHI da chac chan cot owner_id ton tai (moi hoac cu
        # deu da co cot o buoi nay).
        await db.execute(_CREATE_OWNER_INDEX)
        await db.commit()
    finally:
        await db.close()


def _make_title(text: str, max_len: int = 48) -> str:
    # Tieu de sinh TRUC TIEP tu cau hoi dau tien bang cach cat chuoi - khong goi
    # LLM de dat ten (tiet kiem token, tuc thi, du dung cho muc dich hien thi).
    text = " ".join(text.split())
    if len(text) <= max_len:
        return text or "Cuộc trò chuyện mới"
    return text[:max_len].rstrip() + "…"


async def ensure_conversation(session_id: str, first_message_text: str, owner_id: str = None):
    now = time.time()
    db = await _connect()
    try:
        cur = await db.execute("SELECT 1 FROM conversations WHERE session_id = ?", (session_id,))
        exists = await cur.fetchone()
        if exists:
            await db.execute("UPDATE conversations SET updated_at = ? WHERE session_id = ?", (now, session_id))
        else:
            title = _make_title(first_message_text)
            await db.execute(
                "INSERT INTO conversations (session_id, title, created_at, updated_at, owner_id) "
                "VALUES (?, ?, ?, ?, ?)",
                (session_id, title, now, now, owner_id),
            )
        await db.commit()
    finally:
        await db.close()


async def add_message(session_id: str, role: str, content: str, sources=None):
    sources_json = json.dumps(sources, ensure_ascii=False) if sources else None
    now = time.time()
    db = await _connect()
    try:
        await db.execute(
            "INSERT INTO messages (session_id, role, content, sources_json, created_at) VALUES (?, ?, ?, ?, ?)",
            (session_id, role, content, sources_json, now),
        )
        await db.execute("UPDATE conversations SET updated_at = ? WHERE session_id = ?", (now, session_id))
        await db.commit()
    finally:
        await db.close()


async def list_conversations(limit: int = 100, owner_id: str = None):
    # owner_id=None (client cu chua gui X-Client-Id) -> giu hanh vi CU: tra ve
    # TAT CA hoi thoai, khong loc. Khi client co gui owner_id, CHI tra ve hoi
    # thoai cua chinh owner_id do - tranh lo lich su giua cac nguoi dung khac
    # nhau chi vi doan duoc/co duoc session_id cua nguoi khac.
    db = await _connect()
    try:
        db.row_factory = aiosqlite.Row
        if owner_id:
            cur = await db.execute(
                "SELECT session_id, title, created_at, updated_at FROM conversations "
                "WHERE owner_id = ? ORDER BY updated_at DESC LIMIT ?",
                (owner_id, limit),
            )
        else:
            cur = await db.execute(
                "SELECT session_id, title, created_at, updated_at FROM conversations "
                "ORDER BY updated_at DESC LIMIT ?",
                (limit,),
            )
        rows = await cur.fetchall()
        return [dict(r) for r in rows]
    finally:
        await db.close()


async def get_messages(session_id: str):
    db = await _connect()
    try:
        db.row_factory = aiosqlite.Row
        cur = await db.execute(
            "SELECT role, content, sources_json, created_at FROM messages "
            "WHERE session_id = ? ORDER BY id ASC",
            (session_id,),
        )
        rows = await cur.fetchall()
        result = []
        for r in rows:
            item = dict(r)
            raw_sources = item.pop("sources_json")
            item["sources"] = json.loads(raw_sources) if raw_sources else None
            result.append(item)
        return result
    finally:
        await db.close()


async def get_conversation_owner(session_id: str):
    db = await _connect()
    try:
        cur = await db.execute("SELECT owner_id FROM conversations WHERE session_id = ?", (session_id,))
        row = await cur.fetchone()
        return row[0] if row else None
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