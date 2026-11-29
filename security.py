"""
Bao mat cho ban SaaS:
  - Token dinh danh khach AN DANH, ky HMAC phia server (thay cho X-Client-Id do
    trinh duyet tu dat - truoc day ai cung gia mao duoc de doc hoi thoai nguoi khac).
  - Rate limit trong bo nho (sliding window) theo token / IP.
  - Phat hien thong tin ca nhan (so dien thoai, email) de KHONG dua vao cache.
"""

import base64
import hashlib
import hmac
import os
import re
import secrets
import time
from collections import defaultdict, deque
from typing import Optional

# SECRET_KEY bat buoc o production. Neu thieu, sinh ngau nhien moi lan khoi
# dong (token cu se mat hieu luc sau restart - chap nhan duoc cho dev).
SECRET_KEY = os.getenv("SECRET_KEY") or secrets.token_hex(32)
if not os.getenv("SECRET_KEY"):
    print("[WARN] SECRET_KEY chưa đặt - đang dùng khoá ngẫu nhiên, token khách sẽ mất hiệu lực khi restart.")


def _sign(payload: str) -> str:
    mac = hmac.new(SECRET_KEY.encode(), payload.encode(), hashlib.sha256).digest()
    return base64.urlsafe_b64encode(mac[:18]).decode().rstrip("=")


def issue_client_token(tenant_id: str) -> str:
    """Token dang: <tenant>.<client_id>.<chu ky>. Gan voi tenant de token cua
    shop A khong dung duoc o shop B."""
    client_id = secrets.token_urlsafe(16)
    payload = f"{tenant_id}.{client_id}"
    return f"{payload}.{_sign(payload)}"


def verify_client_token(token: Optional[str], tenant_id: str) -> Optional[str]:
    """Tra ve client_id neu token hop le VA thuoc dung tenant, nguoc lai None."""
    if not token or token.count(".") != 2:
        return None
    t_id, client_id, sig = token.split(".")
    if t_id != tenant_id:
        return None
    if not hmac.compare_digest(sig, _sign(f"{t_id}.{client_id}")):
        return None
    return client_id


def hash_api_key(key: str) -> str:
    # Khoa API la chuoi ngau nhien 32 byte nen SHA-256 thuan la du (khong phu
    # thuoc SECRET_KEY, de doi SECRET_KEY khong lam mat khoa admin cua shop).
    return hashlib.sha256(key.encode()).hexdigest()


def new_api_key(prefix: str) -> str:
    return f"{prefix}_{secrets.token_urlsafe(24)}"


# ==================== RATE LIMIT ====================
class RateLimiter:
    """Sliding window don gian trong RAM. Du cho 1 tien trinh; khi chay nhieu
    worker/may chu thi chuyen sang Redis."""

    def __init__(self):
        self._hits = defaultdict(deque)

    def allow(self, key: str, limit: int, window_seconds: int) -> bool:
        now = time.time()
        q = self._hits[key]
        while q and now - q[0] > window_seconds:
            q.popleft()
        if len(q) >= limit:
            return False
        q.append(now)
        if len(self._hits) > 50_000:  # chong phinh bo nho
            for k in list(self._hits)[:10_000]:
                if not self._hits[k] or now - self._hits[k][-1] > 3600:
                    self._hits.pop(k, None)
        return True


rate_limiter = RateLimiter()

# ==================== PII ====================
_PHONE_RE = re.compile(r"(?:\+?84|0)(?:[\s.\-]?\d){8,10}\b")
_EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
_ORDER_RE = re.compile(r"\b(mã đơn|ma don|đơn hàng số|order)\s*[#:]?\s*\w*\d{4,}", re.IGNORECASE)


def contains_pii(text: str) -> bool:
    return bool(_PHONE_RE.search(text) or _EMAIL_RE.search(text) or _ORDER_RE.search(text))


def client_ip(request) -> str:
    # Sau reverse proxy (nginx/Cloudflare) dung X-Forwarded-For; chi tin header
    # nay khi TRUST_PROXY=1 de tranh gia mao IP khi chay truc tiep.
    if os.getenv("TRUST_PROXY") == "1":
        fwd = request.headers.get("x-forwarded-for")
        if fwd:
            return fwd.split(",")[0].strip()
    return request.client.host if request.client else "unknown"
