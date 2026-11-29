"""
Xu ly cac cau hoi CO CAU TRUC (gia, ton kho, dem, sap xep) bang pandas thay vi
LLM - chinh xac 100% va khong ton token. Tach rieng tu backend_rag.py de test
doc lap va dung chung cho moi tenant (shop).
"""

import json
import os
import re
from typing import Optional, Tuple

import pandas as pd


# ==================== NAP DU LIEU ====================
def parse_price_value(price_str) -> int:
    try:
        digits = re.sub(r"[^\d]", "", str(price_str))
        return int(digits) if digits else 0
    except (TypeError, ValueError):
        return 0


def load_products_dataframe(json_path: str) -> Optional[pd.DataFrame]:
    if not os.path.exists(json_path):
        return None
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        df = pd.DataFrame(data.get("products", []))
        if df.empty:
            return None
        for col in ("brand", "url", "original_price"):
            if col not in df.columns:
                df[col] = None
        for col in ("discount_percent", "stock"):
            if col not in df.columns:
                df[col] = 0
        df["current_price_value"] = df["current_price"].apply(parse_price_value)
        df["original_price_value"] = df["original_price"].apply(parse_price_value)
        df["discount_percent"] = pd.to_numeric(df["discount_percent"], errors="coerce").fillna(0)
        df["stock"] = pd.to_numeric(df["stock"], errors="coerce").fillna(0)
        return df
    except Exception as e:
        print(f"[WARN] Lỗi đọc {json_path} cho truy vấn có cấu trúc: {e}")
        return None


# ==================== PHAN TICH GIA ====================
STRUCTURED_KEYWORDS = [
    "rẻ nhất", "đắt nhất", "giảm giá nhiều nhất", "giảm giá cao nhất", "giảm giá mạnh nhất",
    "còn hàng", "hết hàng", "sắp xếp", "liệt kê sản phẩm", "danh sách sản phẩm",
    "top sản phẩm", "sản phẩm nào rẻ", "sản phẩm nào đắt",
]

_UNIT = r"(triệu|trieu|tr|nghìn|nghin|ngàn|ngan|k|củ|cu)?"
# So co dau phan cach hang nghin ("1.500.000", "1,500,000") HOAC so thap phan
# ("1.5", "1,5") HOAC so nguyen thuong.
_NUM = r"(\d{1,3}(?:[.,]\d{3})+|\d+(?:[.,]\d+)?)"
# "1tr5", "1 triệu 2", "2tr500" -> phan le sau don vi trieu
_TAIL = r"(?:\s*(\d{1,3})(?!\s*(?:k|nghìn|nghin|ngàn|ngan|sản|mặt|cái)))?"
PRICE_PATTERN = re.compile(
    r"(dưới|trên|từ|đến|tới|hơn|không quá|tối đa|tối thiểu|ít nhất)\s*" + _NUM + r"\s*" + _UNIT + _TAIL
)


def _to_vnd(num_str: str, unit: str, tail: str = None) -> int:
    unit = (unit or "").lower()
    # Dau phan cach HANG NGHIN: nhom 3 chu so lap lai -> bo het dau
    if re.fullmatch(r"\d{1,3}(?:[.,]\d{3})+", num_str):
        num = float(re.sub(r"[.,]", "", num_str))
    else:
        num = float(num_str.replace(",", "."))

    if unit in ("k", "nghìn", "nghin", "ngàn", "ngan"):
        return int(num * 1_000)
    if unit in ("tr", "triệu", "trieu", "củ", "cu"):
        val = num * 1_000_000
        if tail:
            # "1tr5" = 1.5tr, "1tr50" = 1.05tr? Nguoi Viet doc "1 trieu 5" = 1.500.000,
            # "1 trieu 50" = 1.050.000, "1 trieu 500" = 1.500.000 (500 nghin).
            t = int(tail)
            if len(tail) == 1:
                val += t * 100_000
            elif len(tail) == 2:
                val += t * 10_000
            else:
                val += t * 1_000
        return int(val)
    # Khong co don vi: "dưới 500" gan nhu chac chan la 500 nghin dong.
    if num < 10_000:
        return int(num * 1_000)
    return int(num)


def parse_price_constraint(query: str) -> Tuple[Optional[int], Optional[int]]:
    q = query.lower()
    min_price, max_price = None, None
    for direction, num_str, unit, tail in PRICE_PATTERN.findall(q):
        try:
            val = _to_vnd(num_str, unit, tail)
        except ValueError:
            continue
        if direction in ("dưới", "đến", "tới", "không quá", "tối đa"):
            max_price = val
        else:
            min_price = val
    return min_price, max_price


def detect_structured_intent(query: str) -> bool:
    q = query.lower()
    if any(kw in q for kw in STRUCTURED_KEYWORDS):
        return True
    return any(parse_price_constraint(q))


def parse_requested_count(query: str, default_n: int = 8, max_n: int = 20) -> int:
    match = re.search(r"\b(\d{1,4})\s*(sản phẩm|mặt hàng|món)\b", query.lower())
    if not match:
        return default_n
    n = int(match.group(1))
    if n <= 0:
        return default_n
    return min(n, max_n)


def structured_product_query(query: str, df: pd.DataFrame, top_n: int = 8) -> Tuple[pd.DataFrame, int]:
    """Tra ve (top_n dong dau, TONG so dong khop) - de bao "con N san pham nua"."""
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

    if "rẻ nhất" in q or "sản phẩm nào rẻ" in q:
        result = result.sort_values("current_price_value", ascending=True)
    elif "đắt nhất" in q or "sản phẩm nào đắt" in q:
        result = result.sort_values("current_price_value", ascending=False)
    elif any(kw in q for kw in ["giảm giá nhiều nhất", "giảm giá cao nhất", "giảm giá mạnh nhất"]):
        result = result.sort_values("discount_percent", ascending=False)
    elif min_price is not None or max_price is not None:
        # Loc theo khoang gia ma khong noi sap xep -> uu tien hang ban chay
        if "sold_count" in result.columns:
            result = result.assign(_sold=pd.to_numeric(result["sold_count"], errors="coerce").fillna(0))
            result = result.sort_values("_sold", ascending=False).drop(columns="_sold")

    return result.head(top_n), len(result)


def format_structured_answer(matches: pd.DataFrame, total: int) -> str:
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
    remaining = total - len(matches)
    if remaining > 0:
        lines.append(
            f"Còn **{remaining} sản phẩm khác** cũng phù hợp. Bạn có thể hỏi lại và thêm "
            f"\"{min(total, 20)} sản phẩm\" vào cuối câu để xem nhiều hơn, hoặc thu hẹp thêm (thương hiệu, khoảng giá) nhé."
        )
    else:
        lines.append("Xem chi tiết từng sản phẩm ở các thẻ bên dưới nhé. Bạn cần mình lọc thêm theo tiêu chí nào khác không?")
    return "\n".join(lines)


def products_to_sources(matches: pd.DataFrame) -> list:
    return [
        {
            "label": row.get("title", ""),
            "url": row.get("url") or None,
            "price": row.get("current_price") or None,
            "discount": int(row.get("discount_percent", 0) or 0),
            "stock": int(row.get("stock", 0) or 0),
        }
        for _, row in matches.iterrows()
    ]


# ==================== DEM / TONG HOP ====================
AGGREGATE_KEYWORDS = [
    "tổng bao nhiêu", "tổng số", "có bao nhiêu", "bao nhiêu loại", "bao nhiêu sản phẩm",
    "bao nhiêu mặt hàng", "tất cả có bao nhiêu", "tổng cộng", "tổng tồn kho",
    "toàn bộ sản phẩm", "toàn bộ mặt hàng", "hiện có bao nhiêu", "đang có bao nhiêu",
    "shop có bao nhiêu", "cửa hàng có bao nhiêu", "kho có bao nhiêu", "kho hàng có bao nhiêu",
]


def detect_aggregate_intent(query: str) -> bool:
    q = query.lower()
    return any(kw in q for kw in AGGREGATE_KEYWORDS)


def compute_aggregate_answer(query: str, df: pd.DataFrame, shop_name: str) -> str:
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
    total_stock = f"{int(working['stock'].sum()):,}".replace(",", ".")
    wants_stock_sum = any(kw in q for kw in ["số lượng", "tồn kho", " cái", "trong kho"])
    wants_product_count = any(kw in q for kw in ["loại", "mặt hàng", "sản phẩm"])

    if wants_stock_sum and not wants_product_count:
        return (
            f"Tổng số lượng tồn kho{filter_note} hiện tại là **{total_stock} cái**, "
            f"thuộc **{num_products} loại sản phẩm**."
        )
    return (
        f"Hiện tại {shop_name} có **{num_products} loại sản phẩm**{filter_note}, "
        f"với tổng số lượng tồn kho là **{total_stock} cái**."
    )


# ==================== CAU HOI TIEP NOI ====================
FOLLOWUP_TOPIC_KEYWORDS = ["còn hàng", "hết hàng", "còn không", "còn ko", "giá", "tiền", "giảm giá"]


def is_followup_reference(query: str) -> bool:
    q = query.lower().strip()
    if "nào" in q:
        return False
    return len(q.split()) <= 6


def answer_followup_from_last_products(query: str, last_products: list) -> str:
    q = query.lower()
    lines = []
    if "hết hàng" in q or "còn hàng" in q or "còn không" in q or "còn ko" in q:
        lines.append("Về các sản phẩm mình vừa nhắc tới:")
        for p in last_products:
            title = p.get("label") or "Sản phẩm"
            stock = p.get("stock")
            if stock is None:
                status = "mình chưa có thông tin tồn kho chính xác"
            elif stock > 0:
                status = f"còn hàng ({stock} sản phẩm)"
            else:
                status = "tạm hết hàng"
            lines.append(f"- **{title}**: {status}")
    elif any(kw in q for kw in ["giá", "tiền", "giảm giá"]):
        lines.append("Giá các sản phẩm mình vừa nhắc tới:")
        for p in last_products:
            title = p.get("label") or "Sản phẩm"
            price = p.get("price")
            discount = p.get("discount")
            line = f"- **{title}**: {price}đ" if price else f"- **{title}**: mình chưa có thông tin giá chính xác"
            if discount:
                line += f" (giảm {discount}%)"
            lines.append(line)
    else:
        lines.append("Về các sản phẩm mình vừa nhắc tới:")
        for p in last_products:
            title = p.get("label") or "Sản phẩm"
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
