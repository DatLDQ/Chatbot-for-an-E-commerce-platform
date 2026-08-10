import os
import time
import asyncio
from typing import List, Dict, Any, Optional, Tuple

from pydantic import PrivateAttr
from llama_index.core.base.embeddings.base import BaseEmbedding

# ============================================================================
# CAU HINH DA NHA CUNG CAP (Gemini / Groq / OpenAI) + DA API KEY MOI PROVIDER
#
# Bien moi truong:
#   LLM_PROVIDERS=gemini,groq,openai   -> THU TU UU TIEN fallback (mac dinh: "gemini")
#   GEMINI_API_KEYS=key1,key2,...      -> nhieu key, cach nhau boi dau phay
#                                         (hoac GEMINI_API_KEY don le, van tuong thich nguoc)
#   GEMINI_MODEL=gemini-2.5-flash
#   GEMINI_EMBED_MODEL=gemini-embedding-2
#   GROQ_API_KEYS=... / GROQ_API_KEY=...
#   GROQ_MODEL=llama-3.3-70b-versatile   (LUU Y: Groq hay doi/deprecate model, kiem tra lai tai
#                                          https://console.groq.com/docs/models truoc khi dung.
#                                          Groq KHONG co API embedding.)
#   OPENAI_API_KEYS=... / OPENAI_API_KEY=...
#   OPENAI_MODEL=gpt-4o-mini
#   OPENAI_EMBED_MODEL=text-embedding-3-small
#   (LUU Y: kiem tra model hien hanh tren OpenAI truoc khi dung, ten mac dinh o day
#    co the da loi thoi tai thoi diem ban doc.)
#
# THONG NHAT 1 PROVIDER CHO CA EMBEDDING LAN LLM:
#   Chi Gemini va OpenAI co ca 2 kha nang (embedding + sinh van ban). Groq CHI co
#   sinh van ban, khong co embedding. Neu ban chi khai 1 provider duy nhat trong
#   LLM_PROVIDERS va do la "gemini" hoac "openai", he thong se TU DONG dung DUNG
#   1 bo key do cho ca ingest.py (embedding) va backend_rag.py (sinh cau tra loi)
#   - khong can khai rieng bien EMBED_*.
#
# TOI UU CHI PHI TOKEN / QUOTA (quan trong voi free-tier yeu):
#   LLM_MAX_OUTPUT_TOKENS=1024   -> gioi han token dau ra moi lan goi LLM. Voi
#                                   Gemini, dat gia tri nay con giup BO QUA 1 API
#                                   call fetch model-metadata luc khoi tao.
#   EMBED_BATCH_SIZE=50           -> so text embed chung trong 1 API call (thay vi
#                                   1 call/doan van), giam so luong request luc ingest.
#   EMBED_RETRY_DELAYS=5,15,30,60 -> so lan va thoi gian cho (giay) khi gap loi
#                                   rate-limit (429) truoc khi thu lai CUNG 1 key.
# ============================================================================

DEFAULT_LLM_MODELS = {
    "gemini": "gemini-2.5-flash",
    "groq": "llama-3.3-70b-versatile",
    "openai": "gpt-4o-mini",
}

DEFAULT_EMBED_MODELS = {
    "gemini": "gemini-embedding-2",
    "openai": "text-embedding-3-small",
}

# Provider nao co API embedding (Groq khong co)
EMBEDDING_CAPABLE_PROVIDERS = {"gemini", "openai"}

# Gioi han so token dau ra moi lan goi LLM - vua giam chi phi token, VUA giup
# GoogleGenAI() BO QUA 1 API call fetch model-metadata luc khoi tao (llama-index
# chi goi API metadata neu max_tokens VA context_window deu None).
_MAX_OUTPUT_TOKENS_RAW = os.getenv("LLM_MAX_OUTPUT_TOKENS", "").strip()
DEFAULT_MAX_OUTPUT_TOKENS = int(_MAX_OUTPUT_TOKENS_RAW) if _MAX_OUTPUT_TOKENS_RAW else None

# So luong text embed trong 1 API call (thay vi 1 call/chunk) - giam SO LUONG
# request luc ingest, rat quan trong voi free-tier bi gioi han theo so request/phut.
EMBED_BATCH_SIZE = int(os.getenv("EMBED_BATCH_SIZE", "50"))

# Thoi gian cho (giay) truoc moi lan thu lai khi gap loi rate-limit/quota (429).
_RETRY_DELAYS_RAW = os.getenv("EMBED_RETRY_DELAYS", "5,15,30,60")
EMBED_RETRY_DELAYS = [float(x.strip()) for x in _RETRY_DELAYS_RAW.split(",") if x.strip()]


def _split_list(value: str) -> List[str]:
    return [v.strip() for v in value.split(",") if v.strip()]


def _get_keys_for(provider: str, prefix_suffix: str = "") -> List[str]:
    # doc {PROVIDER}{prefix_suffix}_API_KEYS truoc, khong co thi fallback ve
    # {PROVIDER}_API_KEYS, roi {PROVIDER}_API_KEY (don le, tuong thich nguoc)
    p_upper = provider.upper()
    if prefix_suffix:
        keys = _split_list(os.getenv(f"{p_upper}_{prefix_suffix}_API_KEYS", ""))
        if keys:
            return keys
    keys = _split_list(os.getenv(f"{p_upper}_API_KEYS", ""))
    if keys:
        return keys
    return _split_list(os.getenv(f"{p_upper}_API_KEY", ""))


def _is_rate_limit_error(e: Exception) -> bool:
    msg = str(e).lower()
    return (
        "429" in msg
        or "resource_exhausted" in msg
        or "rate limit" in msg
        or "rate_limit" in msg
        or "quota" in msg
    )


# ==================== LLM (SINH CAU TRA LOI) ====================

def get_llm_candidates() -> List[Dict[str, str]]:
    """
    Doc cau hinh tu bien moi truong, tra ve danh sach candidate (provider + key + model)
    theo dung thu tu se duoc thu khi fallback.
    """
    provider_order = _split_list(os.getenv("LLM_PROVIDERS", "gemini"))
    candidates = []

    for provider in provider_order:
        keys = _get_keys_for(provider)
        model = os.getenv(f"{provider.upper()}_MODEL", DEFAULT_LLM_MODELS.get(provider, ""))

        if not keys:
            print(f"[WARN] Không có API key nào cho provider '{provider}', bỏ qua provider này.")
            continue

        for key in keys:
            candidates.append({"provider": provider, "api_key": key, "model": model})

    return candidates


def build_llm_instance(candidate: Dict[str, str]):
    provider = candidate["provider"]
    api_key = candidate["api_key"]
    model = candidate["model"]
    max_tokens = DEFAULT_MAX_OUTPUT_TOKENS

    if provider == "gemini":
        from llama_index.llms.google_genai import GoogleGenAI
        # dat max_tokens giup BO QUA 1 API call fetch model-metadata luc khoi tao
        return GoogleGenAI(model=model, api_key=api_key, temperature=0.1, max_tokens=max_tokens)

    if provider == "groq":
        from llama_index.llms.groq import Groq
        return Groq(model=model, api_key=api_key, temperature=0.1, max_tokens=max_tokens)

    if provider == "openai":
        from llama_index.llms.openai import OpenAI
        return OpenAI(model=model, api_key=api_key, temperature=0.1, max_tokens=max_tokens)

    raise ValueError(f"Provider LLM không được hỗ trợ: {provider}")


def build_llm_pool() -> Tuple[List[Dict[str, str]], List[Any]]:
    """
    Tra ve (candidates, instances) - danh sach metadata va danh sach llm instance
    da khoi tao tuong ung, cung thu tu. Instance duoc tao 1 lan duy nhat luc khoi
    dong, tai su dung cho moi request (khong tao lai moi lan goi).
    """
    candidates = get_llm_candidates()
    instances = []
    kept_candidates = []
    for c in candidates:
        try:
            instances.append(build_llm_instance(c))
            kept_candidates.append(c)
        except Exception as e:
            print(f"[WARN] Không khởi tạo được LLM cho provider '{c['provider']}': {e}")
    return kept_candidates, instances


# ==================== EMBEDDING (TU DONG THONG NHAT VOI PROVIDER LLM) ====================

def resolve_embed_provider() -> Optional[str]:
    """
    Chon provider dung cho embedding, theo thu tu uu tien:
      1. Bien EMBED_PROVIDER neu duoc dat tuong minh.
      2. Provider dau tien trong LLM_PROVIDERS ma co ho tro embedding (gemini/openai).
    Tra ve None neu khong tim thay provider nao phu hop (vi du chi khai "groq").
    """
    explicit = os.getenv("EMBED_PROVIDER", "").strip().lower()
    if explicit:
        return explicit

    for provider in _split_list(os.getenv("LLM_PROVIDERS", "gemini")):
        if provider in EMBEDDING_CAPABLE_PROVIDERS:
            return provider

    return None


def get_embedding_keys(provider: str) -> List[str]:
    return _get_keys_for(provider, prefix_suffix="EMBED")


def build_embedding_pool(provider: str, api_keys: List[str], model_name: str) -> "RotatingEmbedding":
    if provider == "gemini":
        from llama_index.embeddings.google_genai import GoogleGenAIEmbedding
        underlying = [GoogleGenAIEmbedding(model_name=model_name, api_key=k) for k in api_keys]
    elif provider == "openai":
        from llama_index.embeddings.openai import OpenAIEmbedding
        underlying = [OpenAIEmbedding(model=model_name, api_key=k) for k in api_keys]
    else:
        raise ValueError(
            f"Provider '{provider}' không hỗ trợ embedding (chỉ 'gemini' hoặc 'openai' có embedding)."
        )
    return RotatingEmbedding(underlying, embed_batch_size=EMBED_BATCH_SIZE)


def build_default_embedding():
    """
    Tu dong chon provider + key cho embedding, THONG NHAT voi LLM_PROVIDERS neu co the
    (dung chung 1 bo key da khai, khong can khai them bien rieng cho embedding).

    Tra ve (embedding_instance, provider_name) neu thanh cong, hoac (None, thong_bao_loi)
    neu that bai - goi noi dung "thong_bao_loi" de in ra cho nguoi dung biet ly do.
    """
    provider = resolve_embed_provider()

    if provider is None:
        configured = _split_list(os.getenv("LLM_PROVIDERS", "gemini"))
        return None, (
            f"Các provider bạn khai trong LLM_PROVIDERS ({', '.join(configured) or '(rỗng)'}) "
            "không có provider nào hỗ trợ embedding. Groq KHÔNG có API embedding. "
            "Hãy thêm 'gemini' hoặc 'openai' vào LLM_PROVIDERS (kèm API key tương ứng), "
            "hoặc đặt EMBED_PROVIDER=gemini/openai riêng cho embedding."
        )

    keys = get_embedding_keys(provider)
    if not keys:
        return None, (
            f"Đã chọn provider '{provider}' cho embedding nhưng không tìm thấy API key "
            f"({provider.upper()}_API_KEY hoặc {provider.upper()}_API_KEYS) trong .env."
        )

    model = os.getenv(f"{provider.upper()}_EMBED_MODEL", DEFAULT_EMBED_MODELS.get(provider, ""))
    try:
        embedding = build_embedding_pool(provider, keys, model)
        return embedding, provider
    except Exception as e:
        return None, f"Lỗi khởi tạo embedding cho provider '{provider}': {e}"


class RotatingEmbedding(BaseEmbedding):
    """
    Wrapper xoay vong (round-robin) nhieu client embedding CUNG MOT provider.

    Xu ly loi theo 2 tang:
      1. Neu gap loi rate-limit/quota (429) - CHO (backoff) roi thu lai CUNG 1 key
         vai lan (EMBED_RETRY_DELAYS), vi voi 1 key duy nhat thi doi key khong giup
         gi ca.
      2. Neu van loi sau khi het luot cho, hoac loi khac (khong phai rate-limit) -
         chuyen sang key ke tiep trong pool (neu co nhieu key).

    Cung ghi de _get_text_embeddings/_aget_text_embeddings (dang BATCH) de chuyen
    thang ca lo (list) sang API cua provider trong 1 request, thay vi goi tung
    dong 1 - day la diem quan trong nhat de giam SO LUONG request luc ingest.
    """

    _pool: List[Any] = PrivateAttr()
    _cursor: int = PrivateAttr(default=0)

    def __init__(self, underlying_list: List[Any], **kwargs):
        super().__init__(**kwargs)
        if not underlying_list:
            raise ValueError("Cần ít nhất 1 embedding client trong pool.")
        self._pool = underlying_list
        self._cursor = 0

    def _pick_and_advance(self):
        emb = self._pool[self._cursor % len(self._pool)]
        self._cursor += 1
        return emb

    def _run_with_retry(self, fn, *args):
        # Thu CUNG 1 key nhieu lan (co cho) neu loi la rate-limit, truoc khi
        # chuyen sang key khac trong pool.
        last_err = None
        for _ in range(len(self._pool)):
            emb = self._pick_and_advance()
            method = getattr(emb, fn)
            for attempt, delay in enumerate([0] + EMBED_RETRY_DELAYS):
                if delay:
                    print(f"[WARN] Rate-limit embedding, chờ {delay}s rồi thử lại (lần {attempt})...")
                    time.sleep(delay)
                try:
                    return method(*args)
                except Exception as e:
                    last_err = e
                    if not _is_rate_limit_error(e):
                        break  # loi khac rate-limit -> chuyen key ngay, khong cho
                    continue  # rate-limit -> cho roi thu lai cung key
            print(f"[WARN] Key embedding hiện tại vẫn lỗi sau khi thử lại, chuyển key kế tiếp: {last_err}")
        raise last_err

    async def _arun_with_retry(self, fn, *args):
        last_err = None
        for _ in range(len(self._pool)):
            emb = self._pick_and_advance()
            method = getattr(emb, fn)
            for attempt, delay in enumerate([0] + EMBED_RETRY_DELAYS):
                if delay:
                    print(f"[WARN] Rate-limit embedding, chờ {delay}s rồi thử lại (lần {attempt})...")
                    await asyncio.sleep(delay)
                try:
                    return await method(*args)
                except Exception as e:
                    last_err = e
                    if not _is_rate_limit_error(e):
                        break
                    continue
            print(f"[WARN] Key embedding hiện tại vẫn lỗi sau khi thử lại, chuyển key kế tiếp: {last_err}")
        raise last_err

    # ---- Cac ham don le (1 doan van ban) ----
    def _get_query_embedding(self, query: str) -> List[float]:
        return self._run_with_retry("_get_query_embedding", query)

    def _get_text_embedding(self, text: str) -> List[float]:
        return self._run_with_retry("_get_text_embedding", text)

    async def _aget_query_embedding(self, query: str) -> List[float]:
        return await self._arun_with_retry("_aget_query_embedding", query)

    async def _aget_text_embedding(self, text: str) -> List[float]:
        return await self._arun_with_retry("_aget_text_embedding", text)

    # ---- Cac ham BATCH (nhieu doan van ban trong 1 API call) - QUAN TRONG cho
    # viec giam so luong request luc ingest. Neu khong ghi de 2 ham nay, lop cha
    # (BaseEmbedding) se tu dong roi ve goi tung dong 1 qua ham don le o tren. ----
    def _get_text_embeddings(self, texts: List[str]) -> List[List[float]]:
        return self._run_with_retry("_get_text_embeddings", texts)

    async def _aget_text_embeddings(self, texts: List[str]) -> List[List[float]]:
        return await self._arun_with_retry("_aget_text_embeddings", texts)

    @classmethod
    def class_name(cls) -> str:
        return "RotatingEmbedding"