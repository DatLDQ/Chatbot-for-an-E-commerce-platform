"""
Backend chatbot ban hang/CSKH - ban SaaS nhieu shop (multi-tenant).

Nhom endpoint:
  /api/shop/config, /api/client/token, /api/query, /api/conversations...
        -> khach cua shop (qua widget), xac thuc bang token ky HMAC
  /api/admin/...      -> chu shop, header X-Admin-Key (khoa rieng tung shop)
  /api/billing/...    -> goi cuoc + payOS
  /api/super/...      -> ban (nha cung cap), header X-Super-Key = ADMIN_API_KEY
"""

import sys
import os

# Fix loi Windows (resource module) - phai chay TRUOC khi import llama_index
if os.name == "nt":
    import types

    module = types.ModuleType("resource")
    module.RLIMIT_NOFILE = 1
    module.setrlimit = lambda *args, **kwargs: None
    module.getrlimit = lambda *args, **kwargs: (0, 0)
    sys.modules["resource"] = module

import asyncio
import json
import re
import time
import traceback
import uuid
from collections import OrderedDict
from typing import Optional

from dotenv import load_dotenv

load_dotenv()

from fastapi import FastAPI, File, Header, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from llama_index.core import Settings
from llama_index.core.chat_engine import ContextChatEngine
from llama_index.core.llms import ChatMessage, MessageRole
from llama_index.core.memory import ChatMemoryBuffer

import billing
import db
import ingest
import security
import structured as S
from llm_providers import build_default_embedding, build_llm_pool
from rerank import TopNOnly, build_rerankers
from tenants import RelativeScoreFilter, TenantRegistry, TenantRuntime, contact_text

# ==================== CAU HINH ====================
MAX_SESSIONS = int(os.getenv("MAX_SESSIONS", "500"))
SESSION_TTL_SECONDS = int(os.getenv("SESSION_TTL_SECONDS", "7200"))
SESSION_CLEANUP_INTERVAL_SECONDS = int(os.getenv("SESSION_CLEANUP_INTERVAL_SECONDS", "300"))
MEMORY_TOKEN_LIMIT = int(os.getenv("MEMORY_TOKEN_LIMIT", "1200"))
MAX_QUERY_CHARS = int(os.getenv("MAX_QUERY_CHARS", "1000"))
MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_BYTES", str(10 * 1024 * 1024)))
RATE_CLIENT_PER_MIN = int(os.getenv("RATE_CLIENT_PER_MIN", "12"))
RATE_IP_PER_MIN = int(os.getenv("RATE_IP_PER_MIN", "40"))
RATE_TENANT_PER_MIN = int(os.getenv("RATE_TENANT_PER_MIN", "300"))
DEFAULT_TENANT = os.getenv("DEFAULT_TENANT", "hathyo")
SUPER_KEY = os.getenv("ADMIN_API_KEY", "")
PUBLIC_BASE_URL = os.getenv("PUBLIC_BASE_URL", "http://localhost:8000").rstrip("/")
TENANT_ID_RE = re.compile(r"^[a-z0-9][a-z0-9-]{1,40}$")

app = FastAPI(title="Shop Chatbot SaaS")

# CORS: widget chay trong iframe CUNG origin voi backend nen KHONG can CORS. Chi
# bat khi ban tu goi API tu domain khac (ALLOWED_ORIGINS=https://a.com,https://b.com).
_allowed = [o.strip() for o in os.getenv("ALLOWED_ORIGINS", "").split(",") if o.strip() and o.strip() != "*"]
if _allowed:
    app.add_middleware(CORSMiddleware, allow_origins=_allowed, allow_methods=["*"], allow_headers=["*"])

# ==================== LLM / EMBEDDING / RERANK ====================
LLM_CANDIDATES, LLM_INSTANCES = build_llm_pool()
if not LLM_INSTANCES:
    print("[ERROR] Không khởi tạo được LLM nào! Kiểm tra LLM_PROVIDERS và *_API_KEY(S) trong .env")

embed_model, embed_info = build_default_embedding()
if embed_model is None:
    print(f"[ERROR] {embed_info}")
else:
    print(f"[*] Dùng provider '{embed_info}' cho embedding.")
    Settings.embed_model = embed_model

RERANKERS = build_rerankers()
# Loc theo diem tuong doi CHI co nghia khi diem den tu reranker that (diem RRF
# cua fusion rat sat nhau, loc theo ti le se cat nham).
_HAS_REAL_RERANK = not (len(RERANKERS) == 1 and isinstance(RERANKERS[0], TopNOnly))
POSTPROCESSORS = RERANKERS + (
    [RelativeScoreFilter(relative_threshold=float(os.getenv("RAG_RELATIVE_SCORE_THRESHOLD", "0.55")))]
    if _HAS_REAL_RERANK
    else []
)

registry = TenantRegistry(embed_model, LLM_INSTANCES[0] if LLM_INSTANCES else None)

# session_id -> {"memory", "last_used", "last_products"}
SESSIONS: "OrderedDict[str, dict]" = OrderedDict()
sessions_lock = asyncio.Lock()
REBUILD_STATUS: dict = {}  # tenant_id -> {"state", "message", "at"}


# ==================== KHOI DONG ====================
async def _session_cleanup_loop():
    while True:
        await asyncio.sleep(SESSION_CLEANUP_INTERVAL_SECONDS)
        now = time.time()
        async with sessions_lock:
            for sid in [s for s, e in SESSIONS.items() if now - e["last_used"] > SESSION_TTL_SECONDS]:
                SESSIONS.pop(sid, None)


async def _bootstrap_default_tenant():
    """Lan dau chay: tao shop mac dinh tu thu muc tenants/<DEFAULT_TENANT> (giu
    HATHYO chay nhu cu) va IN khoa admin ra log MOT LAN DUY NHAT."""
    if await db.get_tenant(DEFAULT_TENANT) is not None:
        return
    if not os.path.isdir(ingest.tenant_dir(DEFAULT_TENANT)):
        return
    key = security.new_api_key("sk_shop")
    defaults = {
        "hathyo": dict(
            name="HATHYO", domain="hathyo.com", hotline="0908 556 220", email="support@hathyo.com",
            description="sàn thương mại điện tử chuyên hàng thiết yếu (dinh dưỡng, vận động, tinh thần, hỗ trợ sức khỏe)",
            tagline="Vui Khỏe & Thịnh Vượng",
            greeting="Mình là trợ lý mua sắm của HATHYO. Hỏi mình về sản phẩm, giá cả, khuyến mãi, hoặc chính sách đổi trả - vận chuyển nhé.",
        )
    }.get(DEFAULT_TENANT, dict(name=DEFAULT_TENANT))
    await db.create_tenant(
        DEFAULT_TENANT, security.hash_api_key(key), plan="trial",
        plan_expires_at=time.time() + billing.PLANS["trial"]["days"] * 86400, **defaults,
    )
    print(f"[*] Đã tạo shop mặc định '{DEFAULT_TENANT}'. KHOÁ ADMIN (chỉ hiện 1 lần): {key}")


@app.on_event("startup")
async def on_startup():
    await db.init_db()
    await _bootstrap_default_tenant()
    asyncio.create_task(_session_cleanup_loop())


# ==================== TIEN ICH XAC THUC ====================
def _err(status: int, msg: str):
    raise HTTPException(status_code=status, detail=msg)


async def resolve_tenant(shop: Optional[str]) -> TenantRuntime:
    tenant_id = (shop or DEFAULT_TENANT).strip().lower()
    if not TENANT_ID_RE.match(tenant_id):
        _err(404, "Không tìm thấy shop.")
    rt = await registry.get(tenant_id)
    if rt is None:
        _err(404, "Không tìm thấy shop.")
    return rt


def require_client(rt: TenantRuntime, token: Optional[str]) -> str:
    client_id = security.verify_client_token(token, rt.id)
    if client_id is None:
        _err(401, "Phiên không hợp lệ, vui lòng tải lại trang.")
    return client_id


async def require_shop_admin(x_admin_key: str) -> dict:
    if not x_admin_key:
        _err(401, "Thiếu X-Admin-Key.")
    tenant = await db.get_tenant_by_admin_hash(security.hash_api_key(x_admin_key))
    if tenant is None:
        _err(403, "Khoá admin không đúng.")
    return tenant


def require_super(x_super_key: str):
    import hmac

    if not SUPER_KEY or not hmac.compare_digest(x_super_key or "", SUPER_KEY):
        _err(403, "Sai X-Super-Key.")


async def check_session_owner(session_id: str, tenant_id: str, client_id: str, allow_missing=False):
    meta = await db.get_conversation_meta(session_id)
    if meta is None:
        if allow_missing:
            return
        _err(404, "Không tìm thấy hội thoại.")
    if meta["tenant_id"] != tenant_id or meta["owner_id"] != client_id:
        _err(403, "Bạn không có quyền với hội thoại này.")


# ==================== SESSION MEMORY ====================
async def get_session_entry(session_id: str) -> dict:
    async with sessions_lock:
        entry = SESSIONS.get(session_id)
        if entry is None:
            memory = ChatMemoryBuffer.from_defaults(token_limit=MEMORY_TOKEN_LIMIT)
            for m in await db.get_messages(session_id):
                role = MessageRole.USER if m["role"] == "user" else MessageRole.ASSISTANT
                memory.put(ChatMessage(role=role, content=m["content"]))
            entry = {"memory": memory, "last_used": time.time(), "last_products": []}
            SESSIONS[session_id] = entry
            while len(SESSIONS) > MAX_SESSIONS:
                SESSIONS.popitem(last=False)
        else:
            entry["last_used"] = time.time()
            SESSIONS.move_to_end(session_id)
        return entry


def build_engine(rt: TenantRuntime, memory: ChatMemoryBuffer, llm_instance) -> ContextChatEngine:
    return ContextChatEngine.from_defaults(
        retriever=rt.retriever,
        llm=llm_instance,
        memory=memory,
        system_prompt=rt.system_prompt,
        node_postprocessors=POSTPROCESSORS,
    )


def describe_source(rt: TenantRuntime, node) -> dict:
    meta = node.node.metadata
    if meta.get("doc_type") == "product":
        item = {"label": meta.get("title", "Sản phẩm"), "url": meta.get("url") or None,
                "price": None, "discount": None, "stock": None}
        pid = meta.get("product_id")
        df = rt.products_df
        if df is not None and pid is not None:
            match = df.loc[df["id"].astype(str) == str(pid)]
            if not match.empty:
                row = match.iloc[0]
                item["price"] = row.get("current_price")
                item["discount"] = int(row.get("discount_percent", 0) or 0)
                item["stock"] = int(row.get("stock", 0) or 0)
        return item
    return {"label": meta.get("section_title", meta.get("file_name", "")), "url": None}


def sse_event(data: dict, event: str = None) -> str:
    prefix = f"event: {event}\n" if event else ""
    return f"{prefix}data: {json.dumps(data, ensure_ascii=False)}\n\n"


def friendly_llm_error_message(err: Optional[Exception], rt: TenantRuntime) -> str:
    msg = str(err).lower() if err else ""
    contact = contact_text(rt.cfg)
    if any(k in msg for k in ("429", "resource_exhausted", "quota", "rate limit", "too many requests")):
        return f"Xin lỗi bạn, hệ thống đang quá tải. Bạn thử lại sau ít phút, hoặc liên hệ {contact} để được hỗ trợ ngay nhé!"
    return f"Xin lỗi bạn, mình đang gặp trục trặc kỹ thuật. Bạn thử lại sau ít phút hoặc liên hệ {contact} nhé!"


async def astream_chat_with_fallback(rt: TenantRuntime, memory: ChatMemoryBuffer, query: str):
    if not LLM_INSTANCES:
        yield {"type": "error", "data": friendly_llm_error_message(None, rt)}
        return
    last_err = None
    for idx, llm_instance in enumerate(LLM_INSTANCES):
        engine = build_engine(rt, memory, llm_instance)
        first_token_sent = False
        try:
            t0 = time.time()
            streaming_response = await engine.astream_chat(query)
            t1 = time.time()
            async for token in streaming_response.async_response_gen():
                first_token_sent = True
                yield {"type": "token", "data": token}
            print(f"[TIMING] [{rt.id}] retrieval+rerank {t1 - t0:.2f}s, sinh {time.time() - t1:.2f}s")
            yield {"type": "final", "data": streaming_response}
            return
        except Exception as e:
            provider = LLM_CANDIDATES[idx]["provider"] if idx < len(LLM_CANDIDATES) else "?"
            if first_token_sent:
                print(f"[ERROR] Provider '{provider}' lỗi giữa chừng: {e!r}")
                yield {"type": "error", "data": friendly_llm_error_message(e, rt)}
                return
            print(f"[WARN] Provider '{provider}' (#{idx}) lỗi trước token đầu: {e!r}")
            last_err = e
    print(f"[ERROR] Tất cả provider đều lỗi. Lỗi cuối: {last_err!r}")
    yield {"type": "error", "data": friendly_llm_error_message(last_err, rt)}


REFUSAL_MARKERS = [
    "không có thông tin", "không được đề cập", "tôi không biết", "chưa có thông tin",
    "không liên quan", "ngoài phạm vi", "trợ lý mua sắm của", "không có câu chuyện",
    "không thể hỗ trợ", "không phải chuyên môn", "chỉ hỗ trợ được",
]


# ==================== XU LY CAU HOI ====================
async def response_generator(rt: TenantRuntime, query: str, session_id: str, client_id: str):
    try:
        entry = await get_session_entry(session_id)
        memory = entry["memory"]
        is_first_turn = len(memory.get_all()) == 0

        await db.ensure_conversation(rt.id, session_id, query, owner_id=client_id)
        await db.add_message(session_id, "user", query)

        async def finish_local(text: str, sources: list = None, remember_products: bool = False):
            memory.put(ChatMessage(role=MessageRole.USER, content=query))
            memory.put(ChatMessage(role=MessageRole.ASSISTANT, content=text))
            await db.add_message(session_id, "assistant", text, sources=sources or None)
            await db.increment_usage(rt.id)
            if remember_products and sources:
                entry["last_products"] = sources

        df = rt.products_df

        # Nhanh 0: hoi tiep ve san pham vua nhac ("còn hàng không", "giá bao nhiêu")
        if df is not None and not is_first_turn and entry.get("last_products"):
            if S.is_followup_reference(query) and any(k in query.lower() for k in S.FOLLOWUP_TOPIC_KEYWORDS):
                text = S.answer_followup_from_last_products(query, entry["last_products"])
                yield sse_event({"token": text})
                await finish_local(text)
                yield sse_event({}, event="done")
                return

        # Nhanh 1: dem / tong hop (uu tien truoc loc)
        if df is not None and S.detect_aggregate_intent(query):
            text = S.compute_aggregate_answer(query, df, rt.cfg.get("name") or "shop")
            yield sse_event({"token": text})
            await finish_local(text)
            yield sse_event({}, event="done")
            return

        # Nhanh 2: loc/sap xep theo gia, ton kho, thuong hieu
        if df is not None and S.detect_structured_intent(query):
            matches, total = S.structured_product_query(query, df, top_n=S.parse_requested_count(query))
            if not matches.empty:
                text = S.format_structured_answer(matches, total)
                sources = S.products_to_sources(matches)
                yield sse_event({"token": text})
                yield sse_event({"sources": sources}, event="sources")
                await finish_local(text, sources, remember_products=True)
                yield sse_event({}, event="done")
                return

        # Nhanh 3: RAG
        if rt.retriever is None:
            yield sse_event({"message": "Trợ lý của shop đang được cập nhật dữ liệu, bạn quay lại sau ít phút nhé."}, event="error")
            return

        # Cache: chi luot DAU (khong phu thuoc ngu canh) va KHONG chua thong tin
        # ca nhan (sdt/email/ma don) - tranh luu PII xuong dia & tra nham cho nguoi khac.
        cacheable = is_first_turn and not security.contains_pii(query)
        cached = rt.cache_get(query) if cacheable else None
        if cached is not None:
            yield sse_event({"token": cached})
            await finish_local(cached)
            yield sse_event({}, event="done")
            return

        full_text = ""
        async for event in astream_chat_with_fallback(rt, memory, query):
            if event["type"] == "token":
                full_text += event["data"]
                yield sse_event({"token": event["data"]})
            elif event["type"] == "error":
                yield sse_event({"message": event["data"]}, event="error")
                return
            elif event["type"] == "final":
                streaming_response = event["data"]
                is_refusal = any(p in full_text.lower() for p in REFUSAL_MARKERS)
                clean_sources, seen = [], set()
                if not is_refusal:
                    for node in streaming_response.source_nodes or []:
                        item = describe_source(rt, node)
                        label = item.get("label", "")
                        if not label or not item.get("url") or label in seen:
                            continue
                        seen.add(label)
                        clean_sources.append(item)
                top_sources = clean_sources[:3]
                if top_sources:
                    yield sse_event({"sources": top_sources}, event="sources")
                    entry["last_products"] = top_sources
                if cacheable and not is_refusal and full_text.strip():
                    rt.cache_put(query, full_text)
                await db.add_message(session_id, "assistant", full_text, sources=top_sources or None)
                await db.increment_usage(rt.id)
                yield sse_event({}, event="done")

    except Exception:
        traceback.print_exc()
        yield sse_event({"message": friendly_llm_error_message(None, rt)}, event="error")


# ==================== API CHO KHACH (WIDGET) ====================
class TokenRequest(BaseModel):
    shop: Optional[str] = None


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1)
    session_id: Optional[str] = None


@app.get("/api/shop/config")
async def shop_config(shop: Optional[str] = None):
    rt = await resolve_tenant(shop)
    c = rt.cfg
    return {"id": rt.id, "name": c.get("name"), "greeting": c.get("greeting"),
            "hotline": c.get("hotline"), "email": c.get("email"), "domain": c.get("domain")}


@app.post("/api/client/token")
async def client_token(req: TokenRequest, request: Request):
    rt = await resolve_tenant(req.shop)
    if not security.rate_limiter.allow(f"tok:{security.client_ip(request)}", 20, 3600):
        _err(429, "Quá nhiều yêu cầu, thử lại sau.")
    return {"token": security.issue_client_token(rt.id)}


@app.post("/api/query")
async def handle_query(
    req: QueryRequest,
    request: Request,
    x_shop: Optional[str] = Header(default=None),
    x_client_token: Optional[str] = Header(default=None),
):
    rt = await resolve_tenant(x_shop)
    client_id = require_client(rt, x_client_token)

    query = req.query.strip()
    if not query:
        _err(400, "Câu hỏi trống.")
    if len(query) > MAX_QUERY_CHARS:
        _err(413, f"Câu hỏi quá dài (tối đa {MAX_QUERY_CHARS} ký tự).")

    ip = security.client_ip(request)
    rl = security.rate_limiter
    if not (rl.allow(f"c:{client_id}", RATE_CLIENT_PER_MIN, 60) and rl.allow(f"ip:{ip}", RATE_IP_PER_MIN, 60)
            and rl.allow(f"t:{rt.id}", RATE_TENANT_PER_MIN, 60)):
        _err(429, "Bạn gửi hơi nhanh, đợi vài giây rồi hỏi tiếp nhé.")

    session_id = req.session_id or str(uuid.uuid4())
    if not re.fullmatch(r"[0-9a-fA-F-]{36}", session_id):
        _err(400, "session_id không hợp lệ.")
    await check_session_owner(session_id, rt.id, client_id, allow_missing=True)

    headers = {"X-Session-Id": session_id, "Cache-Control": "no-cache", "Connection": "keep-alive"}

    # Doc goi cuoc truc tiep tu DB (khong dung cfg da cache) - dung ca khi chay
    # nhieu worker va khi ban kich hoat/het han goi tu ben ngoai.
    status = billing.plan_status(await db.get_tenant(rt.id) or rt.cfg)
    if await db.get_usage(rt.id) >= status["limit"]:
        msg = f"Trợ lý tự động của {rt.cfg.get('name')} đang tạm nghỉ. Bạn vui lòng liên hệ {contact_text(rt.cfg)} để được hỗ trợ nhé!"

        async def quota_gen():
            yield sse_event({"token": msg})
            yield sse_event({}, event="done")

        return StreamingResponse(quota_gen(), media_type="text/event-stream", headers=headers)

    return StreamingResponse(
        response_generator(rt, query, session_id, client_id), media_type="text/event-stream", headers=headers
    )


@app.post("/api/session/new")
async def new_session():
    return {"session_id": str(uuid.uuid4())}


@app.get("/api/conversations")
async def api_list_conversations(x_shop: Optional[str] = Header(default=None),
                                 x_client_token: Optional[str] = Header(default=None)):
    rt = await resolve_tenant(x_shop)
    client_id = require_client(rt, x_client_token)
    return await db.list_conversations(rt.id, client_id)


@app.get("/api/conversations/{session_id}/messages")
async def api_get_messages(session_id: str, x_shop: Optional[str] = Header(default=None),
                           x_client_token: Optional[str] = Header(default=None)):
    rt = await resolve_tenant(x_shop)
    client_id = require_client(rt, x_client_token)
    await check_session_owner(session_id, rt.id, client_id)
    return await db.get_messages(session_id)


@app.delete("/api/conversations/{session_id}")
async def api_delete_conversation(session_id: str, x_shop: Optional[str] = Header(default=None),
                                  x_client_token: Optional[str] = Header(default=None)):
    rt = await resolve_tenant(x_shop)
    client_id = require_client(rt, x_client_token)
    await check_session_owner(session_id, rt.id, client_id)
    await db.delete_conversation(session_id)
    async with sessions_lock:
        SESSIONS.pop(session_id, None)
    return {"deleted": True}


# ==================== API CHO CHU SHOP ====================
class SettingsRequest(BaseModel):
    name: Optional[str] = Field(None, max_length=80)
    domain: Optional[str] = Field(None, max_length=120)
    hotline: Optional[str] = Field(None, max_length=40)
    email: Optional[str] = Field(None, max_length=120)
    description: Optional[str] = Field(None, max_length=400)
    tagline: Optional[str] = Field(None, max_length=120)
    greeting: Optional[str] = Field(None, max_length=400)
    allowed_origins: Optional[str] = Field(None, max_length=1000)


def _public_tenant(t: dict) -> dict:
    return {k: v for k, v in t.items() if k != "admin_key_hash"}


def embed_snippet(tenant_id: str) -> str:
    return f'<script src="{PUBLIC_BASE_URL}/widget.js" data-shop="{tenant_id}" async></script>'


@app.get("/api/admin/me")
async def admin_me(x_admin_key: str = Header(default="")):
    t = await require_shop_admin(x_admin_key)
    rt = await registry.get(t["id"])
    status = billing.plan_status(t)
    return {
        "tenant": _public_tenant(t),
        "plan": status,
        "usage": {"month": db.current_month(), "messages": await db.get_usage(t["id"]), "limit": status["limit"]},
        "stats_30d": await db.tenant_stats(t["id"]),
        "data": {
            "products": 0 if rt.products_df is None else len(rt.products_df),
            "has_index": rt.retriever is not None,
            "has_info": os.path.exists(os.path.join(rt.dir, "info.md")),
        },
        "rebuild": REBUILD_STATUS.get(t["id"], {"state": "idle"}),
        "embed_code": embed_snippet(t["id"]),
        "plans": billing.PLANS,
        "payos_enabled": billing.payos_configured(),
    }


@app.patch("/api/admin/settings")
async def admin_settings(req: SettingsRequest, x_admin_key: str = Header(default="")):
    t = await require_shop_admin(x_admin_key)
    fields = req.model_dump(exclude_none=True)
    if "allowed_origins" in fields:
        origins = [o.strip().rstrip("/") for o in fields["allowed_origins"].split(",") if o.strip()]
        for o in origins:
            if not re.fullmatch(r"https?://[A-Za-z0-9.\-]+(:\d+)?", o):
                _err(400, f"Domain không hợp lệ: {o} (dạng đúng: https://shopcuaban.vn)")
        fields["allowed_origins"] = ",".join(origins)
    await db.update_tenant(t["id"], **fields)
    await registry.refresh_config(t["id"])
    return {"ok": True}


async def _read_upload(file: UploadFile) -> bytes:
    raw = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(raw) > MAX_UPLOAD_BYTES:
        _err(413, f"File quá lớn (tối đa {MAX_UPLOAD_BYTES // 1024 // 1024} MB).")
    return raw


@app.post("/api/admin/products")
async def admin_upload_products(file: UploadFile = File(...), x_admin_key: str = Header(default="")):
    t = await require_shop_admin(x_admin_key)
    raw = await _read_upload(file)
    name = (file.filename or "").lower()
    try:
        if name.endswith(".csv"):
            products = ingest.products_from_csv(raw)
        else:
            data = json.loads(raw.decode("utf-8-sig"))
            products = data.get("products") if isinstance(data, dict) else data
        products = ingest.validate_products(products)
    except (ValueError, UnicodeDecodeError, json.JSONDecodeError) as e:
        _err(400, f"File không hợp lệ: {e}")
    d = ingest.tenant_dir(t["id"])
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "products.json"), "w", encoding="utf-8") as f:
        json.dump({"products": products}, f, ensure_ascii=False)
    return {"ok": True, "products": len(products), "next": "Bấm 'Cập nhật dữ liệu' để chatbot học dữ liệu mới."}


@app.post("/api/admin/info")
async def admin_upload_info(file: UploadFile = File(...), x_admin_key: str = Header(default="")):
    t = await require_shop_admin(x_admin_key)
    raw = await _read_upload(file)
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        _err(400, "File phải là văn bản UTF-8 (.md hoặc .txt).")
    d = ingest.tenant_dir(t["id"])
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "info.md"), "w", encoding="utf-8") as f:
        f.write(text)
    return {"ok": True, "chars": len(text)}


async def _run_rebuild(tenant_id: str):
    REBUILD_STATUS[tenant_id] = {"state": "running", "message": "Đang xử lý...", "at": time.time()}
    try:
        result = await asyncio.to_thread(ingest.create_knowledge_base, tenant_id, embed_model, lambda *_: None)
        await registry.reload(tenant_id)
        REBUILD_STATUS[tenant_id] = {"state": "done", "at": time.time(),
                                     "message": f"Xong: {result['documents']} tài liệu, embed mới {result['embedded']}."}
    except Exception as e:
        traceback.print_exc()
        REBUILD_STATUS[tenant_id] = {"state": "error", "at": time.time(), "message": f"Lỗi khi cập nhật: {str(e)[:200]}"}


@app.post("/api/admin/rebuild")
async def admin_rebuild(x_admin_key: str = Header(default="")):
    t = await require_shop_admin(x_admin_key)
    if embed_model is None:
        _err(503, "Máy chủ chưa cấu hình embedding.")
    if REBUILD_STATUS.get(t["id"], {}).get("state") == "running":
        _err(409, "Đang cập nhật, vui lòng đợi.")
    REBUILD_STATUS[t["id"]] = {"state": "running", "message": "Đang xử lý...", "at": time.time()}
    asyncio.create_task(_run_rebuild(t["id"]))
    return {"started": True}


@app.get("/api/admin/rebuild-status")
async def admin_rebuild_status(x_admin_key: str = Header(default="")):
    t = await require_shop_admin(x_admin_key)
    return REBUILD_STATUS.get(t["id"], {"state": "idle"})


@app.post("/api/admin/rotate-key")
async def admin_rotate_key(x_admin_key: str = Header(default="")):
    t = await require_shop_admin(x_admin_key)
    key = security.new_api_key("sk_shop")
    await db.update_tenant(t["id"], admin_key_hash=security.hash_api_key(key))
    return {"admin_key": key}


# ==================== GOI CUOC / THANH TOAN ====================
class CheckoutRequest(BaseModel):
    plan: str
    months: int = Field(1, ge=1, le=12)


@app.get("/api/billing/plans")
async def billing_plans():
    return {k: v for k, v in billing.PLANS.items() if k in billing.PAID_PLANS}


@app.post("/api/billing/checkout")
async def billing_checkout(req: CheckoutRequest, x_admin_key: str = Header(default="")):
    t = await require_shop_admin(x_admin_key)
    if req.plan not in billing.PAID_PLANS:
        _err(400, "Gói không hợp lệ.")
    if not billing.payos_configured():
        _err(503, "Chưa bật thanh toán online. Liên hệ nhà cung cấp để chuyển khoản.")
    order_code = billing.new_order_code()
    try:
        link = await asyncio.to_thread(
            billing.create_payment_link, order_code, req.plan, req.months,
            f"{PUBLIC_BASE_URL}/admin.html?paid={order_code}", f"{PUBLIC_BASE_URL}/admin.html?cancel={order_code}",
        )
    except Exception:
        traceback.print_exc()
        _err(502, "Không tạo được link thanh toán, thử lại sau.")
    await db.create_payment(order_code, t["id"], req.plan, req.months, link["amount"], link["checkout_url"])
    return {"order_code": order_code, **link}


@app.get("/api/billing/payments")
async def billing_payments(x_admin_key: str = Header(default="")):
    t = await require_shop_admin(x_admin_key)
    return await db.list_payments(t["id"])


async def activate_plan(tenant_id: str, plan: str, months: int):
    t = await db.get_tenant(tenant_id)
    await db.update_tenant(tenant_id, plan=plan, plan_expires_at=billing.new_expiry(t, plan, months))
    await registry.refresh_config(tenant_id)


@app.post("/api/billing/payos-webhook")
async def payos_webhook(request: Request):
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"success": False}, status_code=400)
    data = billing.verify_webhook(body)
    if data is None:
        return JSONResponse({"success": False}, status_code=400)
    payment = await db.get_payment(data["order_code"])
    # payOS goi thu webhook (khi confirm) voi orderCode khong ton tai -> tra 200.
    if payment is None:
        return {"success": True}
    if data["code"] == "00" and data["amount"] == payment["amount"]:
        if await db.mark_payment_paid(payment["order_code"]):
            await activate_plan(payment["tenant_id"], payment["plan"], payment["months"])
            print(f"[*] Thanh toán {payment['order_code']} thành công: {payment['tenant_id']} -> {payment['plan']}")
    return {"success": True}


# ==================== API CHO NHA CUNG CAP (BAN) ====================
class CreateTenantRequest(BaseModel):
    id: str
    name: str
    domain: str = ""
    hotline: str = ""
    email: str = ""
    description: str = ""
    tagline: str = ""
    greeting: str = ""
    allowed_origins: str = ""


class ActivateRequest(BaseModel):
    plan: str
    months: int = Field(1, ge=1, le=24)


@app.post("/api/super/tenants")
async def super_create_tenant(req: CreateTenantRequest, x_super_key: str = Header(default="")):
    require_super(x_super_key)
    tid = req.id.strip().lower()
    if not TENANT_ID_RE.match(tid):
        _err(400, "id chỉ gồm a-z, 0-9, dấu gạch ngang (2-41 ký tự).")
    if await db.get_tenant(tid):
        _err(409, "Shop đã tồn tại.")
    key = security.new_api_key("sk_shop")
    fields = req.model_dump(exclude={"id"})
    await db.create_tenant(tid, security.hash_api_key(key), plan="trial",
                           plan_expires_at=time.time() + billing.PLANS["trial"]["days"] * 86400, **fields)
    os.makedirs(ingest.tenant_dir(tid), exist_ok=True)
    return {"id": tid, "admin_key": key, "admin_url": f"{PUBLIC_BASE_URL}/admin.html", "embed_code": embed_snippet(tid)}


@app.get("/api/super/tenants")
async def super_list_tenants(x_super_key: str = Header(default="")):
    require_super(x_super_key)
    out = []
    for t in await db.list_tenants():
        t["usage_this_month"] = await db.get_usage(t["id"])
        out.append(t)
    return out


@app.post("/api/super/tenants/{tenant_id}/activate")
async def super_activate(tenant_id: str, req: ActivateRequest, x_super_key: str = Header(default="")):
    """Kich hoat tay khi khach chuyen khoan truc tiep (khong qua payOS)."""
    require_super(x_super_key)
    if req.plan not in billing.PLANS:
        _err(400, "Gói không hợp lệ.")
    if await db.get_tenant(tenant_id) is None:
        _err(404, "Không tìm thấy shop.")
    await activate_plan(tenant_id, req.plan, req.months)
    return {"ok": True, "tenant": _public_tenant(await db.get_tenant(tenant_id))}


@app.post("/api/super/payos/confirm-webhook")
async def super_confirm_webhook(x_super_key: str = Header(default="")):
    require_super(x_super_key)
    url = f"{PUBLIC_BASE_URL}/api/billing/payos-webhook"
    try:
        await asyncio.to_thread(billing.confirm_webhook, url)
    except Exception as e:
        _err(502, f"payOS từ chối webhook: {str(e)[:200]}")
    return {"ok": True, "url": url}


# ==================== TRANG WEB ====================
STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")


def _frame_ancestors(t: dict) -> str:
    origins = [o for o in (t.get("allowed_origins") or "").split(",") if o]
    return " ".join(["frame-ancestors 'self'"] + origins)


@app.get("/", response_class=HTMLResponse)
@app.get("/chat", response_class=HTMLResponse)
async def chat_page(shop: Optional[str] = None):
    rt = await resolve_tenant(shop)
    # Chi cho phep NHUNG (iframe) tren cac domain shop da dang ky - trang khac
    # khong the gan chatbot cua shop len site cua ho de dung chua quota.
    return FileResponse(os.path.join(STATIC_DIR, "index.html"),
                        headers={"Content-Security-Policy": _frame_ancestors(rt.cfg), "Cache-Control": "no-cache"})


@app.get("/admin.html", response_class=HTMLResponse)
async def admin_page():
    return FileResponse(os.path.join(STATIC_DIR, "admin.html"),
                        headers={"Content-Security-Policy": "frame-ancestors 'none'", "Cache-Control": "no-cache"})


app.mount("/", StaticFiles(directory=STATIC_DIR), name="static")

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", "8000")))
