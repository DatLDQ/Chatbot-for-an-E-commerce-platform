# Chatbot tư vấn bán hàng cho shop online (RAG, nhiều shop)

Chatbot trả lời khách về sản phẩm, giá, tồn kho và chính sách của shop. Mỗi shop dán một dòng mã là có chatbot trên website của mình. Shop tự tải danh sách sản phẩm lên trang quản trị và trả phí theo tháng qua VietQR (payOS).

![Kiến trúc](assets/architecture.png)

## Tính năng

**Cho khách của shop**
- Trả lời tiếng Việt, gõ không dấu vẫn hiểu.
- Câu hỏi giá, tồn kho, đếm, "rẻ nhất", "từ 500k đến 1tr5" được tính bằng pandas nên chính xác và không tốn token. Các câu khác đi qua RAG: hybrid vector + BM25 tiếng Việt, rồi rerank.
- Nhớ ngữ cảnh hội thoại ("còn hàng không?" sau khi vừa hỏi một sản phẩm).

**Cho chủ shop** (`/admin.html`)
- Tải sản phẩm từ CSV (xuất từ Haravan, Sapo, Shopee...) hoặc JSON, và file chính sách .md.
- Bấm "Cập nhật dữ liệu" để chatbot học lại. Chỉ phần thay đổi mới được embed lại.
- Đặt tên shop, hotline, lời chào, slogan và domain được phép nhúng.
- Xem thống kê 30 ngày (số hội thoại, tỉ lệ trả lời được, câu hỏi nhiều nhất), mã nhúng widget, mua gói qua VietQR.

**Cho nhà cung cấp** (header `X-Super-Key`)
- Tạo shop, xem toàn bộ shop và lượng dùng, kích hoạt gói thủ công khi khách chuyển khoản.

**Bảo mật**
- Token khách ký HMAC: không xem hay chen được vào hội thoại của người khác, kể cả khác shop.
- Rate limit theo khách, IP và shop. Giới hạn độ dài câu hỏi.
- Cache không lưu câu có số điện thoại, email hoặc mã đơn, và tự xoá khi dữ liệu shop thay đổi.
- Widget chỉ nhúng được trên domain shop đã khai báo (CSP `frame-ancestors`).
- Lỗi nội bộ không hiện ra phía khách.

## Chạy thử

```bash
pip install -r requirements.txt
cp .env.example .env      # điền GEMINI_API_KEYS, SECRET_KEY, ADMIN_API_KEY
python ingest.py --tenant hathyo
uvicorn backend_rag:app --port 8000
```

- Chat: http://localhost:8000/chat?shop=hathyo
- Quản trị: http://localhost:8000/admin.html. Khoá admin của shop demo được in ra log ở lần chạy đầu tiên.

Có thể chạy bằng Docker: `docker compose up -d --build`. Dữ liệu nằm trong volume `chatdata`.

## Thêm một shop mới

```bash
curl -X POST $BASE/api/super/tenants -H "X-Super-Key: $ADMIN_API_KEY" -H "Content-Type: application/json" \
  -d '{"id":"shop-abc","name":"Shop ABC","hotline":"0901 234 567"}'
# -> trả về admin_key (chỉ hiện 1 lần) + embed_code
```

Gửi `admin_key` cho chủ shop. Họ tự vào `/admin.html`, tải dữ liệu lên, bấm cập nhật rồi dán mã nhúng vào website:

```html
<script src="https://chat.tenmien.vn/widget.js" data-shop="shop-abc" async></script>
```

## Thanh toán (payOS)

1. Tạo kênh thanh toán tại my.payos.vn, rồi điền `PAYOS_CLIENT_ID`, `PAYOS_API_KEY`, `PAYOS_CHECKSUM_KEY` và `PUBLIC_BASE_URL`.
2. Đăng ký webhook: `POST /api/super/payos/confirm-webhook` (header `X-Super-Key`).
3. Shop bấm "Thanh toán qua VietQR". Khi tiền về, webhook (đã kiểm tra chữ ký và số tiền) tự gia hạn gói.

Gói mặc định: dùng thử 14 ngày / 300 câu, Cơ bản 299.000đ / 2.000 câu, Chuyên nghiệp 799.000đ / 8.000 câu. Đổi qua biến `PLAN_*`.

## Tốc độ

`RERANKER_BACKEND=jina` (cần `JINA_API_KEY`) cho kết quả rerank tốt, mất khoảng 1 giây. `local` dùng bge-reranker-v2-m3 và chỉ nên bật khi có GPU. `none` là nhanh nhất.

## Test

```bash
cp -r . /tmp/copy && python -I tests/test_saas.py /tmp/copy   # 54 kiểm thử, dùng LLM giả nên không tốn API
```

## Cấu trúc

| File | Vai trò |
|---|---|
| `backend_rag.py` | FastAPI: API khách, admin shop, billing, super admin |
| `tenants.py` | Runtime từng shop: index, retriever, cache, persona |
| `structured.py` | Truy vấn giá, tồn kho, đếm bằng pandas |
| `security.py` | Token HMAC, rate limit, phát hiện PII |
| `billing.py` | Gói cước, payOS |
| `rerank.py` | Jina / local / none |
| `ingest.py` | Xây index theo shop, đọc CSV |
| `vi_bm25.py`, `text_utils.py` | BM25 tiếng Việt (có dấu và không dấu) |
| `static/` | Giao diện chat, `admin.html`, `widget.js` |
| `tenants/hathyo/` | Dữ liệu shop demo |

Lưu ý khi mở rộng: rate limit và trạng thái rebuild đang nằm trong RAM, nên hiện chỉ chạy một worker. Khi cần nhiều worker, chuyển sang Redis và Postgres.

Tác giả: DatLDQ
