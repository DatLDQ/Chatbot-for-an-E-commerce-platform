# Kiểm tra sau khi lên VPS (khoá thật)

1. `https://DOMAIN/chat` → hỏi: "shop có bao nhiêu sản phẩm", "sản phẩm dưới 500k", "chính sách đổi trả", "may loc nuoc" (không dấu). Câu RAG phải có chữ trong ~1–3 giây.
2. `docker compose logs chatbot | grep TIMING` → retrieval+rerank < 2s.
3. `/admin.html` → đăng nhập khoá shop demo → bấm "Cập nhật dữ liệu" → trạng thái "Xong".
4. Đăng ký webhook payOS:
   `curl -X POST https://DOMAIN/api/super/payos/confirm-webhook -H "X-Super-Key: $ADMIN_API_KEY"`
5. Mua gói Cơ bản 1 tháng bằng chính tài khoản của bạn → sau khi quét QR, trang admin hiện "Cơ bản" + hạn mới. (Có thể tạm đặt `PLAN_BASIC_PRICE=2000` để thử rồi đổi lại.)
6. Dán mã nhúng vào một trang HTML thử trên domain đã khai báo → nút "Tư vấn" hiện và chat được; trên domain khác thì iframe bị chặn.
