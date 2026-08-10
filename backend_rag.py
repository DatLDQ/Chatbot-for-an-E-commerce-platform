import sys
import os
import json
import re
import uuid
import time
import asyncio
from collections import OrderedDict
from typing import List, Optional

# Fix loi Windows (resource module)
if os.name == 'nt':
    import types
    module = types.ModuleType("resource")
    module.RLIMIT_NOFILE = 1
    module.setrlimit = lambda *args, **kwargs: None
    module.getrlimit = lambda *args, **kwargs: (0, 0)
    sys.modules["resource"] = module

import pandas as pd
from dotenv import load_dotenv
from fastapi import FastAPI, Response, HTTPException, Header
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from llama_index.core import StorageContext, load_index_from_storage, Settings
from llama_index.core.llms import ChatMessage, MessageRole
from llama_index.core.memory import ChatMemoryBuffer
from llama_index.core.postprocessor import SentenceTransformerRerank
from llama_index.core.postprocessor.types import BaseNodePostprocessor
from llama_index.core.schema import NodeWithScore, QueryBundle
from llama_index.core.retrievers import QueryFusionRetriever
from llama_index.core.chat_engine import ContextChatEngine

from llm_providers import get_llm_candidates, build_llm_pool, build_default_embedding
from text_utils import normalize_vi, fold_accents
from vi_bm25 import ViBM25Retriever
import db

# ==================== CAU HINH ====================
load_dotenv()
MAX_SESSIONS = int(os.getenv("MAX_SESSIONS", "200"))
SESSION_TTL_SECONDS = int(os.getenv("SESSION_TTL_SECONDS", "7200"))
SESSION_CLEANUP_INTERVAL_SECONDS = int(os.getenv("SESSION_CLEANUP_INTERVAL_SECONDS", "300"))
PRODUCTS_JSON_PATH = os.getenv("PRODUCTS_JSON_PATH", "hathyo_products.json")

# ADMIN_API_KEY bao ve cac endpoint quan tri (vd reload index). Neu khong dat
# bien nay, cac endpoint admin se BI KHOA (tra 403) thay vi mo tu do - an toan
# hon la mac dinh mo.
ADMIN_API_KEY = os.getenv("ADMIN_API_KEY", "")

# CORS: mac dinh CHI cho phep origin duoc khai trong ALLOWED_ORIGINS (phan cach
# boi dau phay). Neu khong dat bien nay, fallback ve "*" de khong lam gay setup
# dev hien tai, nhung se in canh bao - PRODUCTION nen luon dat bien nay.
_allowed_origins_raw = os.getenv("ALLOWED_ORIGINS", "").strip()
if _allowed_origins_raw:
    ALLOWED_ORIGINS = [o.strip() for o in _allowed_origins_raw.split(",") if o.strip()]
else:
    ALLOWED_ORIGINS = ["*"]
    print(
        "[WARN] ALLOWED_ORIGINS chưa được đặt - CORS đang mở cho MỌI origin ('*'). "
        "Đặt biến môi trường ALLOWED_ORIGINS (vd: https://hathyo.com) trước khi deploy production."
    )

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_methods=["*"],
    allow_headers=["*"],
)


async def _session_cleanup_loop():
    # SESSION_TTL_SECONDS truoc day duoc doc tu env nhung KHONG duoc dung o dau
    # ca - viec don session cu chi dua vao MAX_SESSIONS (LRU theo SO LUONG).
    # Voi traffic thap, session im lang van chiem RAM vo thoi han. Task nay don
    # dinh ky theo THOI GIAN khong hoat dong, doc lap voi so luong session hien co.
    while True:
        await asyncio.sleep(SESSION_CLEANUP_INTERVAL_SECONDS)
        now = time.time()
        async with sessions_lock:
            expired = [
                sid for sid, entry in SESSIONS.items()
                if now - entry["last_used"] > SESSION_TTL_SECONDS
            ]
            for sid in expired:
                SESSIONS.pop(sid, None)
        if expired:
            print(f"[*] Đã dọn {len(expired)} session hết hạn (TTL={SESSION_TTL_SECONDS}s).")


@app.on_event("startup")
async def on_startup():
    await db.init_db()
    asyncio.create_task(_session_cleanup_loop())

# ==================== POOL DA NHA CUNG CAP (Gemini / Groq / OpenAI) ====================
# LLM_CANDIDATES: metadata (provider/key/model) theo dung THU TU FALLBACK.
# LLM_INSTANCES: instance da khoi tao 1 LAN DUY NHAT luc khoi dong (khong dung lai
# moi request) - vi khoi tao GoogleGenAI() da goi API de lay model metadata, nen
# lam viec nay moi request se rat cham va ton quota mot cach vo ich.
LLM_CANDIDATES, LLM_INSTANCES = build_llm_pool()
if not LLM_INSTANCES:
    print("[ERROR] Không khởi tạo được bất kỳ LLM nào! Kiểm tra lại LLM_PROVIDERS và các *_API_KEY(S) trong .env")

# Embedding: tu dong chon provider THONG NHAT voi LLM_PROVIDERS neu co the dung
# chung 1 bo key (chi Gemini/OpenAI co embedding, Groq thi khong).
embed_model, embed_info = build_default_embedding()
if embed_model is None:
    print(f"[ERROR] {embed_info}")
else:
    print(f"[*] Dùng provider '{embed_info}' cho embedding.")
    Settings.embed_model = embed_model

RERANKER_MODEL = os.getenv("RERANKER_MODEL", "BAAI/bge-reranker-v2-m3")
# Giam mac dinh tu 6 xuong 4 - moi node co the toi 1024 ky tu, giam tu 6 xuong 4
# node giam dang ke luong token Context gui cho LLM MOI LAN goi (RAG thuong).
RERANKER_TOP_N = int(os.getenv("RERANKER_TOP_N", "4"))
reranker = SentenceTransformerRerank(model=RERANKER_MODEL, top_n=RERANKER_TOP_N)


class RelativeScoreFilter(BaseNodePostprocessor):
    """
    Loc bo cac node co diem rerank THAP HON DANG KE so voi node diem cao nhat.

    Van de can giai quyet: reranker.top_n la mot CON SO CO DINH, luon tra ve DU
    top_n node bat ke chung co thuc su lien quan hay khong. Vi du cau hoi ve
    "chinh sach doi tra" ma corpus chi co 2 doan thuc su lien quan, 2 "cho trong"
    con lai se bi dien bang node diem thap hon han (co the la 1 san pham khong
    lien quan) - vua lam nhieu context dua vao LLM, vua hien card sai trong UI.
    """

    relative_threshold: float = 0.55

    def _postprocess_nodes(
        self, nodes: List[NodeWithScore], query_bundle: Optional[QueryBundle] = None
    ) -> List[NodeWithScore]:
        if not nodes:
            return nodes
        top_score = nodes[0].score if nodes[0].score is not None else 0
        if top_score <= 0:
            return nodes
        return [n for n in nodes if (n.score or 0) >= top_score * self.relative_threshold]

    @classmethod
    def class_name(cls) -> str:
        return "RelativeScoreFilter"


RELATIVE_SCORE_THRESHOLD = float(os.getenv("RAG_RELATIVE_SCORE_THRESHOLD", "0.55"))
relative_score_filter = RelativeScoreFilter(relative_threshold=RELATIVE_SCORE_THRESHOLD)

# Gioi han token cho lich su hoi thoai (ChatMemoryBuffer) gui lai MOI luot - giam
# tu 3000 xuong mac dinh 1200 de tiet kiem token, vi lich su cang dai thi MOI luot
# hoi sau deu phai gui lai toan bo lich su nay kem theo.
MEMORY_TOKEN_LIMIT = int(os.getenv("MEMORY_TOKEN_LIMIT", "1200"))

# ==================== PERSONA: TU VAN VIEN HATHYO ====================
SYSTEM_PROMPT = (
    "Bạn là trợ lý tư vấn & chăm sóc khách hàng của HATHYO (hathyo.com) - sàn thương mại "
    "điện tử chuyên hàng thiết yếu (dinh dưỡng, vận động, tinh thần, hỗ trợ sức khỏe).\n"
    "Nhiệm vụ của bạn là trả lời khách hàng dựa trên dữ liệu sản phẩm và thông tin chính sách "
    "được cung cấp trong ngữ cảnh (Context).\n"
    "Quy tắc quan trọng:\n"
    "1. CHỈ dùng thông tin có trong Context (giá, tồn kho, chính sách...). TUYỆT ĐỐI không tự "
    "bịa giá, khuyến mãi, hoặc chính sách không có trong dữ liệu.\n"
    "2. Nếu Context không có thông tin khách hỏi, nói rõ là chưa có thông tin này và đề xuất "
    "khách liên hệ hotline 0908 556 220 hoặc support@hathyo.com.\n"
    "3. Khi nhắc đến sản phẩm cụ thể, luôn nêu giá hiện tại, và link sản phẩm nếu có trong Context.\n"
    "4. Giọng văn: thân thiện, nhiệt tình, đúng tinh thần 'Vui Khỏe & Thịnh Vượng' của HATHYO. "
    "Xưng hô: 'mình' - 'bạn/anh/chị'.\n"
    "5. [QUAN TRỌNG] Về định dạng:\n"
    "   - TUYỆT ĐỐI KHÔNG dùng dấu thăng (#, ##, ###) để làm tiêu đề.\n"
    "   - Dùng chữ IN ĐẬM cho các mục lớn, dấu gạch ngang (-) cho danh sách.\n"
    "6. Không tư vấn y khoa chuyên sâu (chẩn đoán, liều dùng điều trị bệnh) - chỉ mô tả công "
    "dụng sản phẩm theo thông tin nhà cung cấp công bố, và khuyến khích hỏi ý kiến bác sĩ với "
    "các vấn đề sức khỏe nghiêm trọng.\n"
    "7. [QUAN TRỌNG] Với câu hỏi về chính sách (đổi trả, vận chuyển, bảo mật, quy chế hoạt "
    "động...): CHỈ tóm tắt 3-5 điểm quan trọng nhất liên quan trực tiếp đến câu hỏi, KHÔNG "
    "liệt kê/diễn giải lại toàn bộ điều khoản trong Context. Nếu khách cần đầy đủ chi tiết, "
    "trả lời ngắn gọn phần chính rồi đề nghị khách xem trọn vẹn tại trang chính sách trên "
    "website hoặc liên hệ hotline.\n"
    "8. [QUAN TRỌNG] Nếu câu hỏi KHÔNG liên quan đến sản phẩm/đơn hàng/chính sách của HATHYO "
    "(ví dụ: xin kể chuyện, làm thơ, viết văn, hỏi kiến thức chung, thời tiết, hỏi về bản thân "
    "bạn là AI gì...), hãy lịch sự nói rõ bạn là trợ lý mua sắm của HATHYO và chỉ hỗ trợ được "
    "các câu hỏi về sản phẩm/đơn hàng/chính sách của HATHYO, sau đó dừng lại - KHÔNG cố trả lời "
    "yêu cầu đó. TUYỆT ĐỐI KHÔNG lấy bất kỳ sản phẩm nào trong Context ra làm 'trò phù hợp' hay "
    "'câu trả lời gượng ép' chỉ vì tên sản phẩm trùng một từ khóa hời hợt trong câu hỏi (ví dụ "
    "câu hỏi có chữ 'nước' KHÔNG có nghĩa là phải nhắc tới sản phẩm nào đó có chữ 'nước' trong "
    "tên) - nếu câu hỏi ngoài phạm vi thì từ chối thẳng, không gắn sản phẩm nào cả.\n"
)

# ==================== BIEN TOAN CUC ====================
final_retriever = None
response_cache = {}
cache_lock = asyncio.Lock()
CACHE_FILE = "cache_answers.json"
index = None

# session_id -> {"memory": ChatMemoryBuffer, "last_used": ts}
# CHI luu memory (khong luu engine) - vi engine gio duoc dung lai MOI LAN GOI voi
# llm candidate hien tai (co the doi khac nhau giua cac lan fallback), memory thi
# giu nguyen xuyen suot de khong mat ngu canh hoi thoai.
SESSIONS: "OrderedDict[str, dict]" = OrderedDict()
sessions_lock = asyncio.Lock()

PRODUCTS_DF = None


# ==================== NAP DU LIEU SAN PHAM CHO TRUY VAN CO CAU TRUC ====================
def parse_price_value(price_str) -> int:
    try:
        digits = re.sub(r"[^\d]", "", str(price_str))
        return int(digits) if digits else 0
    except (TypeError, ValueError):
        return 0


def load_products_dataframe(json_path: str):
    if not os.path.exists(json_path):
        print(f"[WARN] Không tìm thấy {json_path}, tắt tính năng truy vấn có cấu trúc.")
        return None
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        df = pd.DataFrame(data.get("products", []))
        if df.empty:
            return None
        df["current_price_value"] = df["current_price"].apply(parse_price_value)
        df["original_price_value"] = df.get("original_price", pd.Series(dtype=str)).apply(parse_price_value)
        df["discount_percent"] = pd.to_numeric(df.get("discount_percent"), errors="coerce").fillna(0)
        df["stock"] = pd.to_numeric(df.get("stock"), errors="coerce").fillna(0)
        return df
    except Exception as e:
        print(f"[WARN] Lỗi đọc {json_path} cho truy vấn có cấu trúc: {e}")
        return None


STRUCTURED_KEYWORDS = [
    "rẻ nhất", "đắt nhất", "giảm giá nhiều nhất", "giảm giá cao nhất", "giảm giá mạnh nhất",
    "còn hàng", "hết hàng", "sắp xếp", "liệt kê sản phẩm", "danh sách sản phẩm",
    "top sản phẩm", "sản phẩm nào rẻ", "sản phẩm nào đắt",
]


def detect_structured_intent(query: str) -> bool:
    q = query.lower()
    if any(kw in q for kw in STRUCTURED_KEYWORDS):
        return True
    return bool(re.search(r"(dưới|trên|từ|đến|tới)\s*[\d.,]+\s*(k|nghìn|nghin|tr|triệu|trieu)?", q))


def _to_vnd(num_str: str, unit: str) -> int:
    num = float(num_str.replace(",", "."))
    unit = (unit or "").lower()
    if unit in ("k", "nghìn", "nghin"):
        return int(num * 1_000)
    if unit in ("tr", "triệu", "trieu"):
        return int(num * 1_000_000)
    return int(num)


def parse_price_constraint(query: str):
    q = query.lower()
    # BUG DA GAP: truoc day chi nhan "dưới|trên|từ" - cau "từ 500k đến 1 triệu"
    # chi khop duoc "từ 500k" (min_price), con "đến 1 triệu" KHONG duoc nhan
    # dien la moc TREN nen bi bo qua hoan toan (max_price=None). Them "đến",
    # "tới" nhu dong nghia cua "dưới" (deu la moc gioi han TREN).
    pattern = r"(dưới|trên|từ|đến|tới)\s*([\d.,]+)\s*(k|nghìn|nghin|tr|triệu|trieu)?"
    min_price, max_price = None, None
    for direction, num_str, unit in re.findall(pattern, q):
        try:
            val = _to_vnd(num_str, unit)
        except ValueError:
            continue
        if direction in ("dưới", "đến", "tới"):
            max_price = val
        else:
            min_price = val
    return min_price, max_price


# So luong san pham nguoi dung MUON XEM, tach ra tu cau hoi (vd "cho tôi biết
# 10 sản phẩm đắt nhất" -> 10). BUG DA GAP: top_n truoc day hardcode = 8, bo
# qua hoan toan con so nguoi dung yeu cau ro rang trong cau hoi.
def parse_requested_count(query: str, default_n: int = 8, max_n: int = 20) -> int:
    match = re.search(r"\b(\d{1,3})\s*(sản phẩm|mặt hàng)\b", query.lower())
    if not match:
        return default_n
    try:
        n = int(match.group(1))
    except ValueError:
        return default_n
    if n <= 0:
        return default_n
    # gioi han max_n de tranh nguoi dung yeu cau "1000 sản phẩm" lam response
    # qua dai/ton token khong can thiet.
    return min(n, max_n)


def structured_product_query(query: str, df: "pd.DataFrame", top_n: int = 8) -> "pd.DataFrame":
    q = query.lower()
    result = df

    if "còn hàng" in q:
        result = result[result["stock"] > 0]
    if "hết hàng" in q:
        result = result[result["stock"] <= 0]

    min_price, max_price = parse_price_constraint(query)
    if min_price is not None:
        result = result[result["current_price_value"] >= min_price]
    if max_price is not None:
        result = result[result["current_price_value"] <= max_price]

    for b in df["brand"].dropna().unique().tolist():
        if isinstance(b, str) and len(b) > 2 and b.lower() in q:
            result = result[result["brand"] == b]
            break

    if "rẻ nhất" in q:
        result = result.sort_values("current_price_value", ascending=True)
    elif "đắt nhất" in q:
        result = result.sort_values("current_price_value", ascending=False)
    elif any(kw in q for kw in ["giảm giá nhiều nhất", "giảm giá cao nhất", "giảm giá mạnh nhất"]):
        result = result.sort_values("discount_percent", ascending=False)

    return result.head(top_n)


# ---- Truy van DEM/TONG HOP (khac voi structured_product_query o tren - cai do
# LOC RA MOT DANH SACH san pham cu the; cai nay TINH MOT CON SO tong hop tren
# TOAN BO du lieu) ----
#
# BUG THUC TE da phat hien: cau hoi kieu "co tong bao nhieu san pham trong kho
# hang", "co tat ca bao nhieu mat hang" KHONG khop bat ky STRUCTURED_KEYWORDS
# nao o tren (khong phai loc/sap xep), nen truoc day roi xuong thang nhanh RAG
# ngu nghia. RAG chi retrieve duoc mot vai chunk (top-k ~10-15) trong hang tram/
# nghin san pham, nen LLM buoc phai "uoc luong"/bia ra mot con so tu vai chunk
# do - luon SAI vi khong phai tong that cua toan bo catalog. Day la loi RAG kinh
# dien voi cau hoi dang DEM/TONG HOP: retrieval ngu nghia khong thay the duoc
# viec TINH TOAN tren toan bo bang du lieu.
AGGREGATE_KEYWORDS = [
    "tổng bao nhiêu", "tổng số", "có bao nhiêu", "bao nhiêu loại", "bao nhiêu sản phẩm",
    "bao nhiêu mặt hàng", "tất cả có bao nhiêu", "tổng cộng", "tổng tồn kho",
    "toàn bộ sản phẩm", "toàn bộ mặt hàng", "hiện có bao nhiêu", "đang có bao nhiêu",
    "shop có bao nhiêu", "cửa hàng có bao nhiêu", "kho có bao nhiêu", "kho hàng có bao nhiêu",
]


def detect_aggregate_intent(query: str) -> bool:
    q = query.lower()
    return any(kw in q for kw in AGGREGATE_KEYWORDS)


def compute_aggregate_answer(query: str, df: "pd.DataFrame") -> str:
    q = query.lower()
    working = df
    filter_note = ""

    if "còn hàng" in q:
        working = working[working["stock"] > 0]
        filter_note = " (chỉ tính sản phẩm còn hàng)"
    elif "hết hàng" in q:
        working = working[working["stock"] <= 0]
        filter_note = " (chỉ tính sản phẩm hết hàng)"

    num_products = len(working)
    total_stock = int(working["stock"].sum())

    # Cau hoi co the hoi "so luong ton kho" (tong so CAI) hoac "bao nhieu loai/
    # mat hang" (tong so DONG san pham khac nhau) - 2 con so nay khac nhau va de
    # nham. Neu cau khong ro rang thien ve ben nao, tra ve CA HAI kem nhan ro
    # rang, thay vi doan mo ho 1 ben (day chinh la dieu giao dien cu da lam sai
    # - "50 cái" trong anh chup man hinh la tong BIA tu vai chunk, khong phai
    # tong that; muc tieu o day la tong THAT nhung van ro rang ve don vi).
    wants_stock_sum = any(kw in q for kw in ["số lượng", "tồn kho", " cái", "trong kho"])
    wants_product_count = any(kw in q for kw in ["loại", "mặt hàng", "sản phẩm", "mat hang"])

    if wants_stock_sum and not wants_product_count:
        return (
            f"Tổng số lượng tồn kho{filter_note} hiện tại là **{total_stock:,} cái**, "
            f"thuộc **{num_products} loại sản phẩm**."
        )
    if wants_product_count and not wants_stock_sum:
        return (
            f"Hiện tại HATHYO có **{num_products} loại sản phẩm**{filter_note}, "
            f"với tổng số lượng tồn kho là **{total_stock:,} cái**."
        )
    return (
        f"Hiện tại HATHYO có **{num_products} loại sản phẩm**{filter_note}, "
        f"với tổng số lượng tồn kho là **{total_stock:,} cái**."
    )


# ==================== KHOI TAO HE THONG ====================
# Lock bao ve viec doc-ghi index/final_retriever - can thiet vi gio init_system()
# co the duoc goi LAI luc dang chay (qua endpoint /api/admin/reload-index) de
# nap du lieu moi tu ingest.py MA KHONG can restart server, trong khi request
# khac co the dang doc final_retriever cung luc.
index_lock = asyncio.Lock()


def init_system():
    global response_cache, index, final_retriever, PRODUCTS_DF

    if os.path.exists(CACHE_FILE):
        try:
            with open(CACHE_FILE, "r", encoding="utf-8") as f:
                response_cache = json.load(f)
        except Exception as e:
            print(f"[WARN] Không đọc được cache file: {e}")
            response_cache = {}

    PRODUCTS_DF = load_products_dataframe(PRODUCTS_JSON_PATH)

    if embed_model is None or not os.path.exists("./storage"):
        print("[WARN] Chưa có embedding hoặc ./storage, hệ thống chạy chế độ chưa có dữ liệu.")
        return

    try:
        ctx = StorageContext.from_defaults(persist_dir="./storage")
        new_index = load_index_from_storage(ctx)

        vector_retriever = new_index.as_retriever(similarity_top_k=10)
        new_final_retriever = vector_retriever

        try:
            nodes = list(new_index.docstore.docs.values())
            # QUAN TRONG: dung ViBM25Retriever (vi_bm25.py) thay vi goi thang
            # BM25Retriever.from_defaults(language="vi", ...) - tham so do NEM
            # LOI luc khoi tao (bm25s khong co stopword list tieng Viet) va la
            # nguyen nhan nhieu kha nang khien BM25 tu truoc den gio luon roi
            # vao nhanh `except` ben duoi, chay VECTOR-ONLY ma khong ai biet.
            # Xem doc-string dau file vi_bm25.py de biet chi tiet.
            bm25_retriever = ViBM25Retriever(nodes=nodes, similarity_top_k=10)
            # QUAN TRONG: PHAI truyen llm=... tuong minh. Neu khong, constructor
            # cua QueryFusionRetriever tu dong resolve `Settings.llm` (mac dinh
            # cua llama-index la OPENAI) NGAY LUC KHOI TAO - bat ke num_queries=1
            # (khong thuc su can LLM de sinh nhieu bien the cau hoi). Neu khong
            # co OPENAI_API_KEY, buoc resolve nay NEM LOI ValueError, khien toan
            # bo khoi try (ke ca ViBM25Retriever da tao thanh cong o dong tren)
            # bi huy va roi xuong `except` - bao nham la "loi BM25" trong khi
            # BM25 hoan toan on, chi la QueryFusionRetriever lam lo doi OpenAI.
            # Dung 1 trong cac LLM da cau hinh that (vd Gemini) thay vi de no tu
            # doi mac dinh OpenAI.
            fusion_llm = LLM_INSTANCES[0] if LLM_INSTANCES else None
            new_final_retriever = QueryFusionRetriever(
                [vector_retriever, bm25_retriever],
                llm=fusion_llm,
                similarity_top_k=15,
                num_queries=1,
                mode="reciprocal_rerank",
                use_async=True,
            )
        except Exception as e:
            # str(e) co the RONG (vd AssertionError khong co message) - truoc day
            # chi in f"...{e}" nen khong biet loi gi. In them traceback DAY DU de
            # biet chinh xac dong nao, exception type nao.
            import traceback
            print(f"[WARN] Không khởi tạo được BM25, dùng vector-only. Chi tiết lỗi:")
            traceback.print_exc()

        # Chi thay the bien toan cuc SAU KHI moi thu da tao thanh cong - tranh
        # request khac doc phai trang thai dang do dang giua chung.
        index = new_index
        final_retriever = new_final_retriever

    except Exception as e:
        print(f"[ERROR] Lỗi khởi tạo index/retriever: {e}")


init_system()


async def get_session_memory(session_id: str) -> ChatMemoryBuffer:
    async with sessions_lock:
        entry = SESSIONS.get(session_id)
        if entry is None:
            memory = ChatMemoryBuffer.from_defaults(token_limit=MEMORY_TOKEN_LIMIT)

            # Phuc hoi (rehydrate) lich su tu DATABASE neu session nay da co tu
            # truoc (vd server vua restart, hoac nguoi dung mo lai 1 hoi thoai cu
            # tu sidebar) - dam bao LLM van "nho" dung ngu canh, khong chi hien
            # thi lich su ma khong dung duoc no de sinh cau tra loi tiep theo.
            past_messages = await db.get_messages(session_id)
            for m in past_messages:
                role = MessageRole.USER if m["role"] == "user" else MessageRole.ASSISTANT
                memory.put(ChatMessage(role=role, content=m["content"]))

            entry = {"memory": memory, "last_used": time.time(), "last_products": []}
            SESSIONS[session_id] = entry
            while len(SESSIONS) > MAX_SESSIONS:
                SESSIONS.popitem(last=False)
        else:
            entry["last_used"] = time.time()
            SESSIONS.move_to_end(session_id)
        return entry["memory"]


async def get_last_products(session_id: str) -> list:
    # Danh sach san pham da duoc NHAC TOI trong luot tra loi GAN NHAT cua session
    # nay (duoc set boi set_last_products sau moi luot tra loi co san pham cu the -
    # ca nhanh structured LAN nhanh RAG). Dung de tra loi cac cau hoi TIEP NOI
    # ngan gon nhu "còn hàng không", "giá bao nhiêu" ma khong nhac lai ten san
    # pham - xem is_followup_reference() va nhanh xu ly trong response_generator.
    async with sessions_lock:
        entry = SESSIONS.get(session_id)
        return list(entry.get("last_products", [])) if entry else []


async def set_last_products(session_id: str, products: list):
    async with sessions_lock:
        entry = SESSIONS.get(session_id)
        if entry is not None:
            entry["last_products"] = products


def build_engine(memory: ChatMemoryBuffer, llm_instance) -> ContextChatEngine:
    # Tao engine "nhe" - retriever/reranker/system_prompt dung chung, chi doi llm
    # va memory theo session. Viec tao ContextChatEngine khong ton kem (khong goi
    # API), nen tao lai moi lan goi la an toan.
    return ContextChatEngine.from_defaults(
        retriever=final_retriever,
        llm=llm_instance,
        memory=memory,
        system_prompt=SYSTEM_PROMPT,
        node_postprocessors=[reranker, relative_score_filter],
    )


async def save_cache():
    async with cache_lock:
        try:
            with open(CACHE_FILE, "w", encoding="utf-8") as f:
                json.dump(response_cache, f, ensure_ascii=False, indent=4)
        except Exception as e:
            print(f"[WARN] Không ghi được cache file: {e}")


def normalize_query_key(query: str) -> str:
    q = normalize_vi(query).lower()
    q = re.sub(r'[^\w\s]', ' ', q)
    q = re.sub(r'\s+', ' ', q)
    return q.strip()


def folded_cache_lookup(cache_key: str) -> Optional[str]:
    # Cache goc match CHINH XAC theo tung dau. Nguoi dung go khong dau ("doi tra
    # hang") se KHONG khop cache cua "đổi trả hàng" du hoi y het nhau ve noi
    # dung. Ham nay quet bo dau ca 2 phia (chi khi khong tim thay khop chinh
    # xac) - chap nhan O(n) vi so luong cau hoi trong cache thuong nho (vai
    # tram-nghin dong), khong dang de xay them 1 index rieng.
    if cache_key in response_cache:
        return response_cache[cache_key]
    folded_target = fold_accents(cache_key)
    for key, value in response_cache.items():
        if fold_accents(key) == folded_target:
            return value
    return None


def describe_source(node) -> dict:
    # Tra ve dict thay vi string - de frontend render THANH CARD that (ten + gia +
    # giam gia + link) thay vi chip generic mat thong tin.
    meta = node.node.metadata
    if meta.get("doc_type") == "product":
        label = meta.get("title", "Sản phẩm")
        url = meta.get("url") or None
        price = None
        discount = None
        stock = None

        # Node chi mang title/url trong metadata (gia nam trong TEXT, kho parse lai
        # dang tin cay) - tra thang tu PRODUCTS_DF da load san theo product_id de
        # lay gia/giam gia/ton kho chinh xac, giup card o nhanh RAG cung day du nhu
        # nhanh truy van co cau truc (va co the dung lam ngu canh cho cau hoi tiep
        # noi sau do - xem set_last_products trong response_generator).
        product_id = meta.get("product_id")
        if PRODUCTS_DF is not None and product_id is not None:
            match = PRODUCTS_DF.loc[PRODUCTS_DF["id"] == product_id]
            if not match.empty:
                row = match.iloc[0]
                price = row.get("current_price")
                discount = int(row.get("discount_percent", 0) or 0)
                stock = int(row.get("stock", 0) or 0)

        return {"label": label, "url": url, "price": price, "discount": discount, "stock": stock}
    if meta.get("doc_type") == "company_info":
        return {
            "label": meta.get("section_title", meta.get("file_name", "")),
            "url": None,
            "price": None,
            "discount": None,
        }
    return {"label": meta.get("file_name", ""), "url": None, "price": None, "discount": None}


def sse_event(data: dict, event: str = None) -> str:
    prefix = f"event: {event}\n" if event else ""
    return f"{prefix}data: {json.dumps(data, ensure_ascii=False)}\n\n"


# ==================== FALLBACK DA PROVIDER (chi truoc token dau tien) ====================
# QUAN TRONG: chi chuyen sang provider/key ke tiep neu loi xay ra TRUOC KHI co
# token dau tien duoc stream ve nguoi dung. Mot khi da bat dau tra loi, KHONG the
# doi provider giua chung ma khong lam roi/trung lap noi dung da gui - luc do neu
# loi se bao loi binh thuong thay vi fallback.

def friendly_llm_error_message(err: Exception) -> str:
    # KHONG BAO GIO lo nguyen van JSON loi/stack trace tho cho nguoi dung cuoi -
    # vua xau trai nghiem, vua co the lo thong tin ky thuat khong can thiet. Loi
    # THAT van duoc in day du ra console server (xem noi goi ham nay) de debug.
    msg = str(err).lower()
    if "429" in msg or "resource_exhausted" in msg or "quota" in msg or "rate limit" in msg or "too many requests" in msg:
        return (
            "Xin lỗi bạn, hiện hệ thống đang tạm thời quá tải do vượt giới hạn số lượng "
            "yêu cầu miễn phí trong ngày. Bạn vui lòng thử lại sau ít phút nhé, hoặc liên "
            "hệ hotline **0908 556 220** để được hỗ trợ ngay!"
        )
    return (
        "Xin lỗi bạn, hiện mình đang gặp một chút trục trặc kỹ thuật và chưa thể trả lời "
        "ngay được. Bạn vui lòng thử lại sau ít phút hoặc liên hệ hotline **0908 556 220** nhé!"
    )


async def astream_chat_with_fallback(memory: ChatMemoryBuffer, query: str):
    """
    Yield cac dict {"type": "token"|"final"|"error", "data": ...}
    "final" mang theo chinh streaming_response object (de lay source_nodes ben ngoai).
    """
    if not LLM_INSTANCES:
        yield {"type": "error", "data": "Chưa có LLM nào khả dụng (kiểm tra cấu hình .env)."}
        return

    last_err = None

    for idx, llm_instance in enumerate(LLM_INSTANCES):
        engine = build_engine(memory, llm_instance)
        first_token_sent = False
        try:
            # ---- DO THOI GIAN CHAN DOAN (tam thoi) ----
            # Tach bach ro: thoi gian TRUOC token dau (= retrieval + rerank +
            # setup, chay xong het TRUOC KHI streaming_response bat dau yield)
            # voi thoi gian TU token dau den het (= LLM thuc su sinh chu). Nghi
            # ngo hien tai: SentenceTransformerRerank voi model
            # BAAI/bge-reranker-v2-m3 (568M tham so) chay tren CPU cho 15 ung
            # vien moi cau hoi co the la nut that co chai chinh (~37s do duoc
            # gan khop voi uoc tinh ly thuyet cho khoi luong tinh toan nay).
            t_start = time.time()
            streaming_response = await engine.astream_chat(query)
            t_after_retrieval = time.time()
            print(f"[TIMING] Retrieval+rerank (trước token đầu): {t_after_retrieval - t_start:.2f}s")

            async for token in streaming_response.async_response_gen():
                first_token_sent = True
                yield {"type": "token", "data": token}
            t_after_generation = time.time()
            print(f"[TIMING] Sinh câu trả lời (LLM streaming): {t_after_generation - t_after_retrieval:.2f}s")
            print(f"[TIMING] Tổng cộng: {t_after_generation - t_start:.2f}s")

            yield {"type": "final", "data": streaming_response}
            return
        except Exception as e:
            provider_name = LLM_CANDIDATES[idx]["provider"]
            if first_token_sent:
                print(f"[ERROR] Provider '{provider_name}' lỗi GIỮA CHỪNG (đã gửi vài token): {e}")
                yield {"type": "error", "data": friendly_llm_error_message(e)}
                return
            print(f"[WARN] Provider '{provider_name}' (candidate #{idx}) lỗi trước token đầu tiên: {e}")
            last_err = e
            continue

    print(f"[ERROR] Tất cả provider đều lỗi. Lỗi cuối: {last_err}")
    yield {"type": "error", "data": friendly_llm_error_message(last_err)}


# ==================== XU LY CAU HOI (STREAMING SSE) ====================
def is_followup_reference(query: str) -> bool:
    # BUG THUC TE DA GAP: sau khi hoi ve "máy lọc nước RO 8 cấp", cau hoi tiep
    # "còn hàng không" bi nhanh structured hieu la hoi CHUNG tren toan bo catalog
    # (vi "còn hàng" nam trong STRUCTURED_KEYWORDS), tra ve danh sach 8 san pham
    # BAT KY (Pin Carbon, Chuoi say deo...) khong lien quan gi den may loc nuoc
    # vua hoi - hoan toan bo qua ngu canh hoi thoai.
    #
    # Heuristic phan biet "hoi tiep ve san pham vua nhac" voi "hoi chung ca
    # catalog": cau hoi CHUNG thuong co chu "nào" (vd "sản phẩm NÀO còn hàng",
    # "sản phẩm NÀO rẻ nhất") - day la tin hieu manh cho y dinh LIET KE/LOC TOAN
    # BO, khac voi cau hoi tiep noi ngan gon KHONG nhac lai ten san pham (vd "còn
    # hàng không", "giá bao nhiêu"). Heuristic don gian, khong hoan hao 100% cac
    # truong hop nhung xu ly dung ca bug cu the da gap trong thuc te.
    q = query.lower().strip()
    if "nào" in q:
        return False
    return len(q.split()) <= 6


def answer_followup_from_last_products(query: str, last_products: list) -> str:
    # Tra loi TRUC TIEP bang Python (khong goi LLM) dua tren danh sach san pham
    # da luu tu luot truoc (xem set_last_products) - giu dung triet ly "khong ton
    # token cho cau hoi co the tra loi thang bang du lieu co san" nhu nhanh
    # structured_product_query, nhung lan nay dua tren NGU CANH hoi thoai thay vi
    # truy van lai toan bo catalog.
    q = query.lower()
    lines = []

    if "hết hàng" in q or "còn hàng" in q or "còn không" in q or "còn ko" in q:
        lines.append("Về các sản phẩm mình vừa nhắc tới:")
        for p in last_products:
            title = p.get("label") or p.get("title") or "Sản phẩm"
            stock = p.get("stock")
            if stock is None:
                status = "mình chưa có thông tin tồn kho chính xác"
            elif stock > 0:
                status = f"còn hàng ({stock} sản phẩm)"
            else:
                status = "tạm hết hàng"
            lines.append(f"- **{title}**: {status}")
    elif any(kw in q for kw in ["giá", "tiền", "bao nhiêu tiền", "giảm giá"]):
        lines.append("Giá các sản phẩm mình vừa nhắc tới:")
        for p in last_products:
            title = p.get("label") or p.get("title") or "Sản phẩm"
            price = p.get("price")
            discount = p.get("discount")
            line = f"- **{title}**: {price}đ" if price else f"- **{title}**: mình chưa có thông tin giá chính xác"
            if discount:
                line += f" (giảm {discount}%)"
            lines.append(line)
    else:
        # Khong doan duoc y dinh cu the - liet ke lai day du thong tin da co,
        # tranh im lang hoac tra loi sai lac ngu canh.
        lines.append("Về các sản phẩm mình vừa nhắc tới:")
        for p in last_products:
            title = p.get("label") or p.get("title") or "Sản phẩm"
            price = p.get("price")
            stock = p.get("stock")
            stock_txt = ""
            if stock is not None:
                stock_txt = f", còn {stock} sản phẩm" if stock > 0 else ", tạm hết hàng"
            price_txt = f" — {price}đ" if price else ""
            lines.append(f"- **{title}**{price_txt}{stock_txt}")

    lines.append("")
    lines.append("Bạn cần mình hỗ trợ thêm gì không?")
    return "\n".join(lines)


def format_structured_answer_locally(matches: "pd.DataFrame") -> str:
    # Format cau tra loi TRUC TIEP bang Python, KHONG goi LLM - vi du lieu da duoc
    # loc/sap xep CHINH XAC roi (khong can LLM "dien giai" lai), goi LLM chi de
    # "trinh bay dep hon" la lang phi token mot cach khong can thiet. Van giu
    # dung quy tac dinh dang (IN DAM cho tieu de, gach ngang cho danh sach) nhu
    # SYSTEM_PROMPT yeu cau.
    lines = ["**Đây là những sản phẩm phù hợp mình tìm được:**", ""]
    for _, row in matches.iterrows():
        price = row.get("current_price", "")
        original = row.get("original_price", "")
        discount = int(row.get("discount_percent", 0) or 0)
        stock = int(row.get("stock", 0) or 0)
        brand = row.get("brand", "") or "Không rõ"

        stock_txt = f"còn {stock} sản phẩm" if stock > 0 else "tạm hết hàng"
        line = f"- **{row.get('title', '')}** — {price}đ"
        if discount and original:
            line += f" (giảm {discount}% từ {original}đ)"
        line += f", thương hiệu {brand}, {stock_txt}"
        lines.append(line)

    lines.append("")
    lines.append("Xem chi tiết từng sản phẩm ở các thẻ bên dưới nhé. Bạn cần mình lọc thêm theo tiêu chí nào khác không?")
    return "\n".join(lines)


async def response_generator(query: str, session_id: str, client_id: str = None):
    try:
        # Memory duoc rehydrate tu DB neu can (xem get_session_memory) - nho vay
        # is_first_turn o day phan anh DUNG trang thai hoi thoai (kem ca truong
        # hop mo lai 1 hoi thoai cu tu sidebar, khong con dua vao viec session_id
        # co dang nam trong SESSIONS hay khong nhu truoc).
        memory = await get_session_memory(session_id)
        is_first_turn = len(memory.get_all()) == 0

        # Luu cau hoi cua khach xuong DB NGAY LAP TUC (truoc khi biet ket qua) -
        # de hoi thoai van xuat hien trong sidebar/lich su ke ca khi buoc sinh
        # cau tra loi ben duoi bi loi giua chung. client_id (tu header X-Client-Id)
        # chi duoc gan luc TAO MOI hoi thoai - xem db.ensure_conversation.
        await db.ensure_conversation(session_id, query, owner_id=client_id)
        await db.add_message(session_id, "user", query)

        # ---- Nhanh 0: Cau hoi TIEP NOI ve san pham vua nhac (khong phu thuoc
        # detect_structured_intent/detect_aggregate_intent) ----
        # BUG DA GAP: "giảm giá bao nhiêu vậy" (sau khi hoi gia 1 san pham cu
        # the) bi tra loi sai la "chưa có thông tin" - vi cau nay KHONG khop bat
        # ky STRUCTURED_KEYWORDS nao (khong co "giảm giá nhiều nhất" etc.), nen
        # truoc day logic follow-up (dat trong Nhanh 2, chi chay khi
        # detect_structured_intent=True) khong bao gio duoc cham toi, cau hoi roi
        # thang xuong RAG voi tin hieu retrieval qua yeu ("giảm giá bao nhiêu
        # vậy" khong con nhac ten san pham) va LLM khong tim lai duoc thong tin.
        # Nhanh nay dung 1 bo tu khoa RONG HON (khong doi hoi phai la "cau hoi co
        # cau truc chuan"), chi can: co san pham vua nhac (last_products), cau
        # hoi ngan gon khong nhac lai ten (is_followup_reference), VA co nhac
        # toi 1 trong cac chu de con hang/gia/giam gia.
        FOLLOWUP_TOPIC_KEYWORDS = [
            "còn hàng", "hết hàng", "còn không", "còn ko",
            "giá", "tiền", "giảm giá",
        ]
        if PRODUCTS_DF is not None and not is_first_turn:
            last_products = await get_last_products(session_id)
            if (
                last_products
                and is_followup_reference(query)
                and any(kw in query.lower() for kw in FOLLOWUP_TOPIC_KEYWORDS)
            ):
                full_text = answer_followup_from_last_products(query, last_products)
                yield sse_event({"token": full_text})

                memory.put(ChatMessage(role=MessageRole.USER, content=query))
                memory.put(ChatMessage(role=MessageRole.ASSISTANT, content=full_text))
                await db.add_message(session_id, "assistant", full_text)

                yield sse_event({}, event="done")
                return

        # ---- Nhanh 1: Truy van DEM/TONG HOP (vd "co tong bao nhieu san pham",
        # "co bao nhieu san pham het hang") ----
        # QUAN TRONG: phai kiem tra TRUOC Nhanh 2 (loc/liet ke) ben duoi. BUG
        # THUC TE DA GAP: cau "shop có bao nhiêu loại sản phẩm còn hàng" chua ca
        # tu khoa "bao nhiêu" (dem) LAN "còn hàng" (nam trong STRUCTURED_KEYWORDS
        # cua Nhanh 2). Neu Nhanh 2 duoc kiem tra truoc, no se "cuop" cau hoi nay
        # va tra ve 1 DANH SACH 8 san pham mau thay vi CON SO nguoi dung hoi. Tin
        # hieu "bao nhiêu" the hien y dinh DEM ro rang hon nen duoc uu tien.
        if PRODUCTS_DF is not None and detect_aggregate_intent(query):
            full_text = compute_aggregate_answer(query, PRODUCTS_DF)
            yield sse_event({"token": full_text})

            memory.put(ChatMessage(role=MessageRole.USER, content=query))
            memory.put(ChatMessage(role=MessageRole.ASSISTANT, content=full_text))
            await db.add_message(session_id, "assistant", full_text)

            yield sse_event({}, event="done")
            return

        # ---- Nhanh 2: Truy van co cau truc (gia/giam gia/ton kho) ----
        # KHONG goi LLM o nhanh nay - du lieu da duoc loc/sap xep chinh xac bang
        # pandas, chi can format lai bang Python. Tiet kiem 100% chi phi token API
        # cho toan bo nhom cau hoi ve gia/giam gia/ton kho.
        # GIOI HAN: nhanh nay CHI loc theo tieu chi RO RANG (gia, ton kho, brand,
        # rẻ/đắt nhất, giảm giá nhiều nhất) - neu cau hoi con kem tieu chi ngu nghia
        # (vd "rẻ nhất mà tốt cho da khô") thi phan ngu nghia KHONG duoc loc o day,
        # ket qua co the chua chinh xac 100% - day la danh doi chap nhan duoc de
        # doi lay viec khong ton token cho ca nhom cau hoi cau truc don gian.
        if PRODUCTS_DF is not None and detect_structured_intent(query):
            # BUG DA GAP: truoc day top_n=8 co dinh, bo qua con so nguoi dung yeu
            # cau ro rang (vd "cho tôi biết 10 sản phẩm đắt nhất" chi tra ve 8).
            requested_top_n = parse_requested_count(query)
            matches = structured_product_query(query, PRODUCTS_DF, top_n=requested_top_n)
            if not matches.empty:
                full_text = format_structured_answer_locally(matches)

                # Van "stream" tung dong 1 cho giao dien nhat quan voi cac cau tra
                # loi khac (dung SSE token event), du day la text da co san.
                yield sse_event({"token": full_text})

                # Gui DUNG SO LUONG san pham da liet ke trong text (khong cat cung
                # o mot con so khac, tranh lech giua text va card hien thi).
                sources_payload = [
                    {
                        "label": row.get("title", ""),
                        "url": row.get("url") or None,
                        "price": row.get("current_price") or None,
                        "discount": int(row.get("discount_percent", 0) or 0),
                        "stock": int(row.get("stock", 0) or 0),
                    }
                    for _, row in matches.iterrows()
                ]
                if sources_payload:
                    yield sse_event({"sources": sources_payload}, event="sources")

                memory.put(ChatMessage(role=MessageRole.USER, content=query))
                memory.put(ChatMessage(role=MessageRole.ASSISTANT, content=full_text))
                await db.add_message(session_id, "assistant", full_text, sources=sources_payload)
                # Nho lai cac san pham vua nhac toi - phuc vu cau hoi TIEP NOI o
                # luot sau (vd "còn hàng không" ma khong nhac lai ten san pham).
                await set_last_products(session_id, sources_payload)

                yield sse_event({}, event="done")
                return
            # Neu khong tim thay san pham nao khop -> roi xuong nhanh RAG thuong

        # ---- Nhanh 2: RAG ngu nghia thong thuong (Context Chat Engine) ----
        if final_retriever is None:
            yield sse_event({"message": "Hệ thống đang khởi động hoặc chưa có dữ liệu."}, event="error")
            return

        cache_key = normalize_query_key(query)
        cached_text = folded_cache_lookup(cache_key) if is_first_turn else None
        if cached_text is not None:
            yield sse_event({"token": cached_text})
            await db.add_message(session_id, "assistant", cached_text)
            yield sse_event({}, event="done")
            return

        full_text = ""
        async for event in astream_chat_with_fallback(memory, query):
            if event["type"] == "token":
                full_text += event["data"]
                yield sse_event({"token": event["data"]})
            elif event["type"] == "error":
                yield sse_event({"message": event["data"]}, event="error")
                return
            elif event["type"] == "final":
                streaming_response = event["data"]
                final_resp = str(streaming_response)
                # Mo rong danh sach nay - truoc day qua hep (chi 4 cum co dinh)
                # nen cau tra loi tu choi kieu tu nhien khac (vd "mình rất tiếc,
                # không có câu chuyện nào...", "ngoài phạm vi hỗ trợ của mình")
                # KHONG duoc nhan dien la tu choi, khien source khong lien quan
                # (vd san pham trung ngau nhien 1 tu khoa) van bi dinh kem card.
                refusals = [
                    "không có thông tin", "không được đề cập", "tôi không biết", "chưa có thông tin",
                    "không liên quan", "ngoài phạm vi", "trợ lý mua sắm của hathyo",
                    "không có câu chuyện", "không thể hỗ trợ", "không phải chuyên môn",
                    "chỉ hỗ trợ được",
                ]
                is_refusal = any(p in final_resp.lower() for p in refusals)

                clean_sources = []
                seen = set()
                if not is_refusal and streaming_response.source_nodes:
                    for node in streaming_response.source_nodes:
                        item = describe_source(node)
                        label = item.get("label", "")
                        # Chi giu nguon CO url that (san pham) - nguoi dung khong
                        # quan tam "nguon tham khao" dang text khong bam duoc
                        # (vd muc chinh sach), nen khong hien thi loai nay nua.
                        if not label or not item.get("url") or label in seen:
                            continue
                        seen.add(label)
                        clean_sources.append(item)

                top_sources = clean_sources[:3]
                if top_sources:
                    yield sse_event({"sources": top_sources}, event="sources")
                    # Nho lai san pham vua nhac toi (nguon co URL that, tuc la san
                    # pham) - phuc vu cau hoi TIEP NOI o luot sau, vd tinh huong
                    # thuc te da gap: hoi "máy lọc nước RO 8 cấp giá bao nhiêu"
                    # (RAG tra loi) roi hoi tiep "còn hàng không" (khong nhac lai
                    # ten san pham) - xem is_followup_reference() trong Nhanh 2.
                    await set_last_products(session_id, top_sources)

                if is_first_turn:
                    response_cache[cache_key] = full_text
                    await save_cache()

                await db.add_message(session_id, "assistant", full_text, sources=top_sources or None)

                yield sse_event({}, event="done")

    except Exception as e:
        yield sse_event({"message": f"Lỗi hệ thống: {str(e)}"}, event="error")


class QueryRequest(BaseModel):
    query: str
    session_id: str | None = None


@app.post("/api/query")
async def handle_query(
    request: QueryRequest,
    response: Response,
    x_client_id: str = Header(default=None),
):
    session_id = request.session_id or str(uuid.uuid4())
    response.headers["X-Session-Id"] = session_id

    return StreamingResponse(
        response_generator(request.query, session_id, client_id=x_client_id),
        media_type="text/event-stream",
        headers={
            "X-Session-Id": session_id,
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
        },
    )


@app.post("/api/session/new")
async def new_session():
    return {"session_id": str(uuid.uuid4())}


@app.post("/api/admin/reload-index")
async def admin_reload_index(x_admin_key: str = Header(default="")):
    # Truoc day: sau khi chay `python ingest.py` de them/sua san pham, PHAI
    # restart backend_rag.py thi vector_retriever/BM25_retriever moi thay du
    # lieu moi (init_system() chi chay 1 lan luc import module). Endpoint nay
    # cho phep nap lai ./storage TAI CHO, khong downtime.
    if not ADMIN_API_KEY or x_admin_key != ADMIN_API_KEY:
        raise HTTPException(status_code=403, detail="Thiếu hoặc sai X-Admin-Key.")
    async with index_lock:
        init_system()
    return {"reloaded": True, "has_retriever": final_retriever is not None}


@app.get("/api/conversations")
async def api_list_conversations(x_client_id: str = Header(default=None)):
    # Neu frontend chua gui X-Client-Id (vd chua nang cap), giu nguyen hanh vi
    # CU - tra ve tat ca hoi thoai. Khi co X-Client-Id, CHI tra ve hoi thoai cua
    # chinh client do, tranh 1 nguoi xem duoc lich su cua nguoi khac.
    return await db.list_conversations(owner_id=x_client_id)


@app.get("/api/conversations/{session_id}/messages")
async def api_get_conversation_messages(session_id: str, x_client_id: str = Header(default=None)):
    owner = await db.get_conversation_owner(session_id)
    # Chi chan neu hoi thoai CO owner_id VA no khac voi client dang hoi - hoi
    # thoai cu (owner=None, tao truoc khi co co che nay) van mo nhu truoc.
    if owner and x_client_id != owner:
        raise HTTPException(status_code=403, detail="Bạn không có quyền xem hội thoại này.")
    return await db.get_messages(session_id)


@app.delete("/api/conversations/{session_id}")
async def api_delete_conversation(session_id: str, x_client_id: str = Header(default=None)):
    owner = await db.get_conversation_owner(session_id)
    if owner and x_client_id != owner:
        raise HTTPException(status_code=403, detail="Bạn không có quyền xoá hội thoại này.")
    await db.delete_conversation(session_id)
    async with sessions_lock:
        SESSIONS.pop(session_id, None)
    return {"deleted": True}


if os.path.exists("static"):
    app.mount("/", StaticFiles(directory="static", html=True), name="frontend")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)