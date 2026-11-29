"""
Goi cuoc + thanh toan qua payOS (VietQR, tien ve thang tai khoan ngan hang cua
ban, khong can phap nhan nuoc ngoai nhu Stripe).

Bien moi truong:
  PAYOS_CLIENT_ID, PAYOS_API_KEY, PAYOS_CHECKSUM_KEY  - lay tai my.payos.vn
  PUBLIC_BASE_URL  - vd https://chat.tenmien.vn (dung lam returnUrl/cancelUrl)

Webhook: dang ky URL  {PUBLIC_BASE_URL}/api/billing/payos-webhook  trong kenh
thanh toan payOS (hoac goi POST /api/super/payos/confirm-webhook).
"""

import os
import random
import time
from typing import Optional

PLANS = {
    # price: VND / thang; messages: so cau tra loi / thang
    "trial": {"label": "Dùng thử 14 ngày", "price": 0, "messages": 300, "days": 14},
    "basic": {"label": "Cơ bản", "price": int(os.getenv("PLAN_BASIC_PRICE", "299000")),
              "messages": int(os.getenv("PLAN_BASIC_MESSAGES", "2000")), "days": 30},
    "pro": {"label": "Chuyên nghiệp", "price": int(os.getenv("PLAN_PRO_PRICE", "799000")),
            "messages": int(os.getenv("PLAN_PRO_MESSAGES", "8000")), "days": 30},
}
PAID_PLANS = ("basic", "pro")


def plan_status(tenant: dict) -> dict:
    plan = tenant.get("plan") or "trial"
    info = PLANS.get(plan, PLANS["trial"])
    expires = tenant.get("plan_expires_at")
    active = expires is None or expires > time.time()
    return {
        "plan": plan,
        "label": info["label"],
        "limit": info["messages"] if active else 0,
        "active": active,
        "expires_at": expires,
    }


def new_expiry(tenant: dict, plan: str, months: int) -> float:
    """Gia han cung goi -> cong don tu ngay het han cu; doi goi/het han -> tinh tu hom nay."""
    now = time.time()
    current_exp = tenant.get("plan_expires_at") or 0
    start = current_exp if (tenant.get("plan") == plan and current_exp > now) else now
    return start + PLANS[plan]["days"] * 86400 * months


def _client():
    cid, key, checksum = (os.getenv(k, "").strip() for k in ("PAYOS_CLIENT_ID", "PAYOS_API_KEY", "PAYOS_CHECKSUM_KEY"))
    if not (cid and key and checksum):
        return None
    from payos import PayOS

    return PayOS(client_id=cid, api_key=key, checksum_key=checksum)


def payos_configured() -> bool:
    return _client() is not None


def new_order_code() -> int:
    # payOS yeu cau orderCode la so nguyen duy nhat (<= 9007199254740991)
    return int(time.time() * 1000) * 10 + random.randint(0, 9)


def create_payment_link(order_code: int, plan: str, months: int, return_url: str, cancel_url: str) -> dict:
    client = _client()
    if client is None:
        raise RuntimeError("Chưa cấu hình PAYOS_CLIENT_ID / PAYOS_API_KEY / PAYOS_CHECKSUM_KEY.")
    from payos.types import CreatePaymentLinkRequest

    amount = PLANS[plan]["price"] * months
    # description: payOS gioi han do dai (9 ky tu voi tai khoan chua lien ket
    # ngan hang qua payOS) - giu ngan, khong dau.
    desc = f"{plan.upper()[:5]}{months}T"
    resp = client.payment_requests.create(
        payment_data=CreatePaymentLinkRequest(
            order_code=order_code,
            amount=amount,
            description=desc,
            return_url=return_url,
            cancel_url=cancel_url,
            expired_at=int(time.time()) + 30 * 60,
        )
    )
    return {"checkout_url": resp.checkout_url, "amount": amount, "qr_code": getattr(resp, "qr_code", None)}


def verify_webhook(body: dict) -> Optional[dict]:
    """Tra ve {"order_code", "amount", "code"} neu chu ky hop le, nguoc lai None."""
    client = _client()
    if client is None:
        return None
    try:
        data = client.webhooks.verify(body)
    except Exception as e:
        print(f"[WARN] Webhook payOS sai chữ ký hoặc sai định dạng: {e}")
        return None
    return {"order_code": int(data.order_code), "amount": int(data.amount), "code": data.code}


def confirm_webhook(url: str):
    client = _client()
    if client is None:
        raise RuntimeError("Chưa cấu hình payOS.")
    return client.webhooks.confirm(url)
