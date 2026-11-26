"""E2E test ban SaaS voi mock LLM/embedding. Chay: python -I test_saas.py <thu_muc_ban_sao>"""
import os, sys, json, asyncio, time, random, uuid  # LUU Y: chay tren BAN SAO thu muc repo (test tao test.db, tenants/shop-b)
os.chdir(sys.argv[1]); sys.path.insert(0, sys.argv[1])
os.environ.update(ADMIN_API_KEY="super-secret", SECRET_KEY="s3cr3t", RERANKER_BACKEND="none",
                  PAYOS_CLIENT_ID="cid", PAYOS_API_KEY="key", PAYOS_CHECKSUM_KEY="checksum123",
                  PUBLIC_BASE_URL="https://chat.example.vn", DB_PATH="test.db")
for f in ("test.db",):
    if os.path.exists(f): os.remove(f)
from llama_index.core.llms import MockLLM
from llama_index.core.embeddings import MockEmbedding
import llm_providers
emb = MockEmbedding(embed_dim=16)
llm_providers.build_llm_pool = lambda: ([{"provider": "mock"}], [MockLLM(max_tokens=20)])
llm_providers.build_default_embedding = lambda: (emb, "mock")
import ingest
ingest.create_knowledge_base("hathyo", emb, log=lambda *_: None)

import backend_rag as B, db, security, billing
from fastapi.testclient import TestClient
c = TestClient(B.app); c.__enter__()
R = []
def check(name, ok, info=""):
    R.append(bool(ok)); print(("PASS " if ok else "FAIL ") + name + (f"  [{info}]" if info else ""))
run = lambda coro: asyncio.get_event_loop().run_until_complete(coro) if False else asyncio.run(coro)

def token(shop=None):
    return c.post("/api/client/token", json={"shop": shop}).json()["token"]
def ask(q, tok, sid=None, shop=None):
    h = {"X-Client-Token": tok}
    if shop: h["X-Shop"] = shop
    r = c.post("/api/query", json={"query": q, "session_id": sid}, headers=h)
    txt = "".join(json.loads(l[6:]).get("token", "") for l in r.text.splitlines() if l.startswith("data: ") and '"token"' in l)
    return r, txt

# ---------- Buoc 2: bao mat ----------
alice, bob = token(), token()
r, t = ask("shop có bao nhiêu sản phẩm", alice)
sid_a = r.headers.get("x-session-id")
df = B.registry._runtimes["hathyo"].products_df
check("Đếm tổng đúng", "301 loại sản phẩm" in t and "17.169" in t, t[:90])
check("Không token -> 401", c.post("/api/query", json={"query": "hi"}).status_code == 401)
forged = alice.rsplit(".", 1)[0] + ".AAAAAAAAAAAAAAAAAAAAAAAA"
check("Token giả -> 401", ask("hi", forged)[0].status_code == 401)
check("Danh sách không token -> 401", c.get("/api/conversations").status_code == 401)
check("Bob không thấy hội thoại Alice", c.get("/api/conversations", headers={"X-Client-Token": bob}).json() == [])
check("Bob đọc hội thoại Alice -> 403", c.get(f"/api/conversations/{sid_a}/messages", headers={"X-Client-Token": bob}).status_code == 403)
check("Bob xoá hội thoại Alice -> 403", c.delete(f"/api/conversations/{sid_a}", headers={"X-Client-Token": bob}).status_code == 403)
check("Bob chen vào session Alice -> 403", ask("giá bao nhiêu", bob, sid=sid_a)[0].status_code == 403)
check("Alice đọc được của mình", c.get(f"/api/conversations/{sid_a}/messages", headers={"X-Client-Token": alice}).status_code == 200)
check("Câu 200k ký tự -> 413", ask("a" * 200000, alice)[0].status_code == 413)
check("session_id rác -> 400", ask("hi", alice, sid="../../x")[0].status_code == 400)
spam = token(); codes = [ask(f"sản phẩm rẻ nhất {i}", spam)[0].status_code for i in range(14)]
check("Rate limit 12/phút -> 429", codes[:12] == [200] * 12 and 429 in codes[12:], str(codes[-3:]))
check("Admin reload cũ đã bỏ", c.post("/api/admin/reload-index").status_code in (404, 405))
check("Admin sai key -> 403", c.get("/api/admin/me", headers={"X-Admin-Key": "sk_shop_x"}).status_code == 403)
check("Super sai key -> 403", c.get("/api/super/tenants", headers={"X-Super-Key": "no"}).status_code == 403)

# ---------- Buoc 4: parser gia ----------
r, t = ask("sản phẩm từ 500k đến 1 triệu", token())
n_true = int(((df.current_price_value >= 500000) & (df.current_price_value <= 1000000)).sum())
check("Khoảng giá báo còn N sản phẩm", f"Còn **{n_true - 8} sản phẩm khác**" in t, f"truth={n_true}")
r, t = ask("sản phẩm dưới 1.500.000", token())
prices = [int(x.replace(".", "")) for x in __import__("re").findall(r"— ([\d.]+)đ", t)]
check("Hiểu '1.500.000'", prices and max(prices) <= 1500000, str(prices[:3]))
r, t = ask("sản phẩm dưới 1tr5", token())
check("Hiểu '1tr5'", "phù hợp" in t)

# ---------- Buoc 3: cache ----------
rt = B.registry._runtimes["hathyo"]
ask("tôi tên Lan sđt 0909123456 tư vấn giúp", token())
check("Câu có SĐT không vào cache", not any("0909" in k for k in rt.cache), str(list(rt.cache)[:2]))
ask("chính sách đổi trả thế nào", token())
check("Câu RAG thường được cache", any("doi tra" in k for k in rt.cache))
check("Cache không còn lộ lỗi hệ thống", all("Lỗi hệ thống" not in v["text"] for v in rt.cache.values()))

# ---------- Buoc 6: multi-tenant ----------
SUP = {"X-Super-Key": "super-secret"}
r = c.post("/api/super/tenants", headers=SUP, json={"id": "shop-b", "name": "Shop B", "hotline": "0901 000 000"})
check("Super tạo shop mới", r.status_code == 200, r.text[:80])
kb = r.json()["admin_key"]; AB = {"X-Admin-Key": kb}
csv_data = "Tên sản phẩm,Giá bán,Tồn kho,Link\nÁo thun trắng,150.000,10,https://b.vn/a\nQuần jean,450.000,0,https://b.vn/q\nMũ lưỡi trai,90.000,5,https://b.vn/m\n"
r = c.post("/api/admin/products", headers=AB, files={"file": ("sp.csv", csv_data.encode(), "text/csv")})
check("Upload CSV", r.status_code == 200 and r.json()["products"] == 3, r.text[:100])
c.post("/api/admin/info", headers=AB, files={"file": ("info.md", "## Đổi trả\nĐổi trong 7 ngày.\n".encode(), "text/markdown")})
r = c.post("/api/admin/products", headers=AB, files={"file": ("x.csv", b"foo,bar\n1,2\n", "text/csv")})
check("CSV sai cột -> 400 rõ ràng", r.status_code == 400, r.json().get("detail", "")[:60])
c.post("/api/admin/rebuild", headers=AB)
for _ in range(50):
    st = c.get("/api/admin/rebuild-status", headers=AB).json()
    if st["state"] != "running": break
    time.sleep(0.2)
check("Rebuild xong", st["state"] == "done", st.get("message"))
tb = token("shop-b")
r, t = ask("shop có bao nhiêu sản phẩm", tb, shop="shop-b")
check("Shop B đếm đúng dữ liệu riêng", "Shop B có **3 loại sản phẩm**" in t, t[:80])
r, t = ask("sản phẩm rẻ nhất", tb, shop="shop-b")
check("Shop B rẻ nhất = Mũ", t.split("\n")[2].startswith("- **Mũ"), t.split("\n")[2][:40])
check("Token shop A dùng ở shop B -> 401", ask("hi", alice, shop="shop-b")[0].status_code == 401)
check("Khách shop B đọc hội thoại shop A -> 403/401",
      c.get(f"/api/conversations/{sid_a}/messages", headers={"X-Client-Token": tb, "X-Shop": "shop-b"}).status_code in (401, 403))
check("Shop HATHYO không bị ảnh hưởng", "301 loại" in ask("shop có bao nhiêu sản phẩm", token())[1])
check("Prompt shop B không chứa HATHYO", "HATHYO" not in B.registry._runtimes["shop-b"].system_prompt and "0901 000 000" in B.registry._runtimes["shop-b"].system_prompt)
cfg = c.get("/api/shop/config?shop=shop-b").json()
check("Config công khai không lộ khoá", "admin_key_hash" not in cfg and cfg["name"] == "Shop B")
check("Shop không tồn tại -> 404", c.get("/api/shop/config?shop=khongco").status_code == 404)
# rebuild xoa cache
rtb = B.registry._runtimes["shop-b"]; rtb.cache_put("abc", "cũ")
c.post("/api/admin/rebuild", headers=AB); time.sleep(1.5)
check("Rebuild xoá cache cũ", "abc" not in B.registry._runtimes["shop-b"].cache)

# ---------- Buoc 7: widget / domain ----------
r = c.patch("/api/admin/settings", headers=AB, json={"allowed_origins": "https://b.vn, https://www.b.vn/"})
csp = c.get("/chat?shop=shop-b").headers.get("content-security-policy", "")
check("frame-ancestors theo domain shop", "https://b.vn" in csp and "https://www.b.vn" in csp and "evil" not in csp, csp)
check("Domain sai định dạng -> 400", c.patch("/api/admin/settings", headers=AB, json={"allowed_origins": "javascript:alert(1)"}).status_code == 400)
check("widget.js được phục vụ", c.get("/widget.js").status_code == 200)
check("Trang admin không cho nhúng", "frame-ancestors 'none'" in c.get("/admin.html").headers.get("content-security-policy", ""))
me = c.get("/api/admin/me", headers=AB).json()
check("Mã nhúng đúng", 'data-shop="shop-b"' in me["embed_code"] and "https://chat.example.vn/widget.js" in me["embed_code"])

# ---------- Buoc 8: goi cuoc + payOS ----------
async def set_usage(tid, n):
    import aiosqlite
    conn = await aiosqlite.connect("test.db")
    await conn.execute("INSERT OR REPLACE INTO usage (tenant_id, month, messages) VALUES (?, ?, ?)", (tid, db.current_month(), n))
    await conn.commit(); await conn.close()
asyncio.run(set_usage("shop-b", 300))
r, t = ask("sản phẩm rẻ nhất", token("shop-b"), shop="shop-b")
check("Hết quota -> báo liên hệ shop", "tạm nghỉ" in t and "0901 000 000" in t, t[:80])
captured = {}
def fake_link(order_code, plan, months, ru, cu):
    captured.update(order_code=order_code, ru=ru)
    return {"checkout_url": f"https://pay.payos.vn/web/{order_code}", "amount": billing.PLANS[plan]["price"] * months, "qr_code": None}
billing.create_payment_link = fake_link
r = c.post("/api/billing/checkout", headers=AB, json={"plan": "basic", "months": 3})
check("Tạo link thanh toán", r.status_code == 200 and r.json()["amount"] == 897000, r.text[:100])
oc = r.json()["order_code"]
check("Gói sai -> 400", c.post("/api/billing/checkout", headers=AB, json={"plan": "vip", "months": 1}).status_code == 400)
from payos import PayOS
crypto = PayOS(client_id="cid", api_key="key", checksum_key="checksum123").crypto
def hook(order_code, amount, key="checksum123", code="00"):
    data = {"orderCode": order_code, "amount": amount, "description": "BASIC3T", "accountNumber": "123",
            "reference": "FT1", "transactionDateTime": "2026-11-26 10:00:00", "currency": "VND",
            "paymentLinkId": "abc", "code": code, "desc": "success", "counterAccountBankId": "",
            "counterAccountBankName": "", "counterAccountName": "", "counterAccountNumber": "",
            "virtualAccountName": "", "virtualAccountNumber": ""}
    sig = PayOS(client_id="cid", api_key="key", checksum_key=key).crypto.create_signature_from_object(data, key)
    return {"code": "00", "desc": "success", "success": True, "data": data, "signature": sig}
check("Webhook chữ ký giả -> 400", c.post("/api/billing/payos-webhook", json=hook(oc, 897000, key="wrong")).status_code == 400)
check("Webhook sai số tiền -> không kích hoạt",
      c.post("/api/billing/payos-webhook", json=hook(oc, 1000)).status_code == 200 and asyncio.run(db.get_payment(oc))["status"] == "pending")
r = c.post("/api/billing/payos-webhook", json=hook(oc, 897000))
t1 = asyncio.run(db.get_tenant("shop-b"))
check("Webhook hợp lệ -> kích hoạt gói basic", r.status_code == 200 and t1["plan"] == "basic", t1["plan"])
days = (t1["plan_expires_at"] - time.time()) / 86400
check("Hạn dùng ~90 ngày", 89 < days < 91, f"{days:.1f}")
c.post("/api/billing/payos-webhook", json=hook(oc, 897000))
check("Webhook gửi lại không cộng hạn 2 lần", asyncio.run(db.get_tenant("shop-b"))["plan_expires_at"] == t1["plan_expires_at"])
check("Webhook test của payOS (order lạ) -> 200", c.post("/api/billing/payos-webhook", json=hook(123, 1000)).status_code == 200)
r, t = ask("sản phẩm rẻ nhất", token("shop-b"), shop="shop-b")
check("Sau khi trả tiền chatbot chạy lại", "Mũ" in t, t[:60])
r = c.post("/api/super/tenants/shop-b/activate", headers=SUP, json={"plan": "pro", "months": 1})
check("Super kích hoạt tay (chuyển khoản)", r.json()["tenant"]["plan"] == "pro")
asyncio.run(db.update_tenant("shop-b", plan_expires_at=time.time() - 10))
check("Gói hết hạn -> chatbot tạm nghỉ", "tạm nghỉ" in ask("sản phẩm rẻ nhất", token("shop-b"), shop="shop-b")[1])

# ---------- Buoc 5: BM25 khong dau ----------
from vi_bm25 import ViBM25Retriever
from text_utils import fold_accents
from llama_index.core import StorageContext, load_index_from_storage
idx = load_index_from_storage(StorageContext.from_defaults(persist_dir="tenants/hathyo/storage"), embed_model=emb)
bm = ViBM25Retriever(nodes=list(idx.docstore.docs.values()), similarity_top_k=5)
P = json.load(open("tenants/hathyo/products.json"))["products"]; random.seed(0); Smp = random.sample(P, 40)
hit = lambda q, pid: any(n.node.metadata.get("product_id") == pid for n in bm.retrieve(q)[:3])
h1 = sum(hit(" ".join(p["title"].split()[:4]), p["id"]) for p in Smp)
h2 = sum(hit(fold_accents(" ".join(p["title"].split()[:4])), p["id"]) for p in Smp)
check("BM25 có dấu không tụt (>=34/40)", h1 >= 34, f"{h1}/40")
check("BM25 không dấu cải thiện (>=30/40)", h2 >= 30, f"{h2}/40 (trước: 15/40)")

stats = c.get("/api/admin/me", headers=AB).json()["stats_30d"]
check("Thống kê cho admin shop", stats["conversations"] >= 3 and stats["top_questions"], str(stats)[:90])
print(f"\n{sum(R)}/{len(R)} PASS")
