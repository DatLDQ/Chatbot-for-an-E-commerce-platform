import os
import re
import json
import hashlib
from dotenv import load_dotenv

from llama_index.core import VectorStoreIndex, Document, Settings, StorageContext, load_index_from_storage
from llama_index.core.node_parser import SentenceSplitter

from llm_providers import build_default_embedding
from text_utils import normalize_vi

load_dotenv()

PRODUCTS_JSON_PATH = os.getenv("PRODUCTS_JSON_PATH", "hathyo_products.json")
COMPANY_INFO_MD_PATH = os.getenv("COMPANY_INFO_MD_PATH", "ThongTinHathyo.md")
# So luong DOCUMENT (khong phai node) xu ly moi checkpoint - sau moi checkpoint se
# luu tien do xuong dia, neu gap loi (vd het quota) o giua chung thi lan chay sau
# se KHONG embed lai nhung gi da xong.
CHECKPOINT_BATCH_SIZE = int(os.getenv("INGEST_CHECKPOINT_BATCH_SIZE", "40"))

# Tu dong chon provider embedding, THONG NHAT voi LLM_PROVIDERS neu co the (dung
# chung 1 bo key da khai cho ca ingest lan sinh cau tra loi). Xem chi tiet quy tac
# chon provider trong llm_providers.py.
embed_model, embed_info = build_default_embedding()
if embed_model is None:
    raise SystemExit(f"[ERROR] {embed_info}")
print(f"[*] Dùng provider '{embed_info}' cho embedding.")

Settings.embed_model = embed_model
Settings.text_splitter = SentenceSplitter(chunk_size=1024, chunk_overlap=200)


def load_product_documents(json_path: str) -> list:
    if not os.path.exists(json_path):
        print(f"[WARN] Không tìm thấy {json_path}, bỏ qua danh mục sản phẩm.")
        return []

    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    documents = []
    for p in data.get("products", []):
        title = (p.get("title") or "").strip()
        if not title:
            continue

        lines = [
            f"Sản phẩm: {title}",
            f"Giá hiện tại: {p.get('current_price', 'Không rõ')}đ",
        ]
        if p.get("original_price"):
            lines.append(f"Giá gốc: {p.get('original_price')}đ")
        if p.get("discount_percent") is not None:
            lines.append(f"Giảm giá: {p.get('discount_percent')}%")
        if p.get("brand"):
            lines.append(f"Thương hiệu: {p.get('brand')}")
        if p.get("origin"):
            lines.append(f"Xuất xứ: {p.get('origin')}")
        if p.get("unit"):
            lines.append(f"Đơn vị: {p.get('unit')}")
        lines.append(f"Tồn kho: {p.get('stock', 0)}")
        if p.get("sold_count") is not None:
            lines.append(f"Đã bán: {p.get('sold_count')}")
        if p.get("url"):
            lines.append(f"Link sản phẩm: {p.get('url')}")

        description = p.get("full_description") or p.get("short_description") or ""
        if description:
            lines.append("")
            lines.append(description.strip())

        # Chuan hoa NFC - PHAI dong bo voi normalize_vi() ap dung o phia tokenizer
        # BM25 (backend_rag.py/text_utils.py), neu khong 2 ben co the "nhin"
        # cung 1 tu tieng Viet o 2 dang Unicode khac nhau va khong match duoc.
        text = normalize_vi("\n".join(lines))

        metadata = {
            "file_name": f"product_{p.get('id')}",
            "doc_type": "product",
            "product_id": p.get("id"),
            "title": title,
            "url": p.get("url", ""),
            "brand": p.get("brand", ""),
            "content_hash": hashlib.md5(text.encode("utf-8")).hexdigest(),
        }
        # doc_id ON DINH (khong phai UUID ngau nhien) - bat buoc de ingest co the
        # RESUME dung: lan chay sau se nhan ra id nay da co trong index roi, bo qua.
        documents.append(Document(text=text, metadata=metadata, doc_id=metadata["file_name"]))

    print(f"[*] Đã nạp {len(documents)} sản phẩm từ {json_path}")
    return documents


def split_by_roman_list(content: str, max_len: int = 8000) -> list:
    if len(content) <= max_len:
        return [content]

    pattern = re.compile(r"^[IVXLCDM]{1,6}\.\s+\S.*$", re.MULTILINE)
    matches = list(pattern.finditer(content))
    if len(matches) < 2:
        return [content]

    parts = []
    for i, m in enumerate(matches):
        start = m.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(content)
        parts.append(content[start:end].strip())
    return parts


def split_markdown_sections(md_text: str, source_name: str) -> list:
    pattern = re.compile(r"^#{2,3}\s+.+$", re.MULTILINE)
    matches = list(pattern.finditer(md_text))

    raw_sections = []
    if not matches:
        raw_sections = [{"title": source_name, "content": md_text.strip()}]
    else:
        if matches[0].start() > 0:
            intro = md_text[: matches[0].start()].strip()
            if len(intro) > 50:
                raw_sections.append({"title": f"{source_name} - Giới thiệu", "content": intro})

        for i, m in enumerate(matches):
            start = m.start()
            end = matches[i + 1].start() if i + 1 < len(matches) else len(md_text)
            chunk = md_text[start:end].strip()
            title_line = m.group().lstrip("#").strip()
            if len(chunk) > 20:
                raw_sections.append({"title": title_line, "content": chunk})

    sections = []
    for sec in raw_sections:
        sub_parts = split_by_roman_list(sec["content"])
        if len(sub_parts) == 1:
            sections.append(sec)
        else:
            for part in sub_parts:
                first_line = part.strip().splitlines()[0][:80] if part.strip() else sec["title"]
                sections.append({"title": f"{sec['title']} - {first_line}", "content": part})

    return sections


def load_company_info_documents(md_path: str) -> list:
    if not os.path.exists(md_path):
        print(f"[WARN] Không tìm thấy {md_path}, bỏ qua thông tin công ty.")
        return []

    with open(md_path, "r", encoding="utf-8") as f:
        md_text = normalize_vi(f.read())

    source_name = os.path.splitext(os.path.basename(md_path))[0]
    sections = split_markdown_sections(md_text, source_name)

    documents = []
    for idx, sec in enumerate(sections):
        metadata = {
            "file_name": f"{source_name}_{idx:02d}",
            "doc_type": "company_info",
            "section_title": sec["title"],
            "content_hash": hashlib.md5(sec["content"].encode("utf-8")).hexdigest(),
        }
        documents.append(Document(text=sec["content"], metadata=metadata, doc_id=metadata["file_name"]))

    print(f"[*] Đã tách {len(documents)} section từ {md_path}")
    return documents


def create_knowledge_base():
    documents = []
    documents.extend(load_product_documents(PRODUCTS_JSON_PATH))
    documents.extend(load_company_info_documents(COMPANY_INFO_MD_PATH))

    if not documents:
        print("[WARN] Không có tài liệu nào để ingest, dừng lại.")
        return

    # ---- Resume tu index cu neu co, thay vi xoa lam lai tu dau ----
    # Quan trong voi free-tier yeu: neu lan chay truoc bi 429 giua chung, lan
    # chay nay se BO QUA nhung tai lieu da embed xong VA CHUA DOI NOI DUNG (nhan
    # dien qua doc_id on dinh + content_hash), chi embed phan con thieu hoac da
    # thay doi (vd gia san pham vua duoc cap nhat) - khong lang phi quota da dung.
    index = None
    existing_ref_info = {}
    if os.path.exists("./storage"):
        try:
            ctx = StorageContext.from_defaults(persist_dir="./storage")
            index = load_index_from_storage(ctx)
            existing_ref_info = dict(index.ref_doc_info)
            print(f"[*] Tìm thấy index cũ với {len(existing_ref_info)} tài liệu.")
        except Exception as e:
            print(f"[WARN] Không load được index cũ ({e}), sẽ tạo mới từ đầu.")

    pending = []
    changed_doc_ids = []
    for d in documents:
        old_info = existing_ref_info.get(d.doc_id)
        if old_info is None:
            pending.append(d)  # tai lieu hoan toan moi
        elif old_info.metadata.get("content_hash") != d.metadata.get("content_hash"):
            pending.append(d)  # tai lieu da ton tai NHUNG noi dung da doi -> can embed lai
            changed_doc_ids.append(d.doc_id)
        # con lai: da co va noi dung khong doi -> bo qua, khong embed lai

    if not pending:
        print("[*] Không có tài liệu mới hoặc thay đổi nào - index đã đầy đủ và cập nhật.")
        return

    skipped = len(documents) - len(pending)
    print(
        f"[*] Cần embed {len(pending)}/{len(documents)} tài liệu "
        f"({len(changed_doc_ids)} tài liệu đã đổi nội dung, còn lại là tài liệu mới). "
        f"Bỏ qua {skipped} tài liệu không đổi."
    )

    if index is None:
        index = VectorStoreIndex.from_documents([])

    # Xoa node cu cua nhung tai lieu DA DOI NOI DUNG truoc khi embed lai (tranh
    # trung lap 2 phien ban cu/moi cua cung 1 san pham trong index)
    for doc_id in changed_doc_ids:
        try:
            index.delete_ref_doc(doc_id, delete_from_docstore=True)
        except Exception as e:
            print(f"[WARN] Không xóa được node cũ của '{doc_id}': {e}")

    total_batches = (len(pending) + CHECKPOINT_BATCH_SIZE - 1) // CHECKPOINT_BATCH_SIZE
    for i in range(0, len(pending), CHECKPOINT_BATCH_SIZE):
        batch_docs = pending[i: i + CHECKPOINT_BATCH_SIZE]
        batch_no = i // CHECKPOINT_BATCH_SIZE + 1
        print(f"[*] Đang embed batch {batch_no}/{total_batches} ({len(batch_docs)} tài liệu)...")

        try:
            # Tach node truoc roi insert CA LO 1 LUOT (khong phai tung doc mot)
            # de RotatingEmbedding gop chung thanh 1-vai API call thay vi 1 call/doc.
            nodes = Settings.text_splitter.get_nodes_from_documents(batch_docs)
            index.insert_nodes(nodes)
        except Exception as e:
            print(f"[ERROR] Lỗi ở batch {batch_no}/{total_batches}: {e}")
            print("[*] Lưu lại tiến độ đã hoàn thành (các batch trước) trước khi dừng...")
            index.storage_context.persist(persist_dir="./storage")
            print(
                "[*] Đã lưu. Chờ hết rate-limit/quota rồi chạy lại `python ingest.py` để "
                "TIẾP TỤC - các tài liệu đã embed xong sẽ KHÔNG bị embed lại."
            )
            return

        # Checkpoint: luu ngay sau MOI batch thanh cong, khong doi den cuoi cung -
        # neu batch ke tiep loi, nhung gi da lam xong van duoc giu lai.
        index.storage_context.persist(persist_dir="./storage")

    print(f"[*] Hoàn tất! Tổng cộng {len(documents)} tài liệu trong knowledge base tại ./storage")


if __name__ == "__main__":
    create_knowledge_base()