"""
Tien ich xu ly van ban tieng Viet dung chung cho ingest.py, backend_rag.py va
vi_bm25.py.

Gom 3 ham:
  - normalize_vi()       : chuan hoa Unicode NFC (tranh loi khop token do du
                            lieu lan giua 2 dang Unicode NFC/NFD nhin giong
                            het nhau nhung khac byte).
  - fold_accents()        : bo dau tieng Viet - CHI dung cho cache lookup khoan
                            dung (xem folded_cache_lookup trong backend_rag.py),
                            khong dung cho tokenize/index chinh.
  - vi_pretokenize_text() : tach tu ghep tieng Viet (qua underthesea neu co,
                            fallback tach theo khoang trang neu chua cai) roi
                            noi lai bang "_" thanh 1 chuoi - dung TRUOC KHI dua
                            vao bm25s.tokenize() trong vi_bm25.ViBM25Retriever.
                            Xem docstring dau file vi_bm25.py de biet ly do can
                            buoc tien xu ly nay thay vi dung thang tham so
                            tokenizer/language cua BM25Retriever goc (thu vien
                            khong ho tro tieng Viet).
"""

import unicodedata

try:
    # underthesea.word_tokenize noi cac am tiet cung 1 tu ghep bang dau "_",
    # vi du "chinh sach doi tra" -> ["chinh_sach", "doi_tra"]
    from underthesea import word_tokenize as _vi_word_tokenize
    _HAS_UNDERTHESEA = True
except ImportError:
    _HAS_UNDERTHESEA = False

# Danh sach stopword tieng Viet rut gon - chi loai cac tu chuc nang qua pho bien,
# KHONG loai tu co the mang nghia trong domain (vd "hang", "gia" van giu lai).
VI_STOPWORDS = {
    "là", "và", "của", "có", "được", "cho", "này", "đó", "các", "một", "những",
    "để", "khi", "trong", "với", "hay", "thì", "rất", "cũng", "sẽ", "đã", "đang",
    "nên", "vì", "nếu", "mà", "nhưng", "hoặc", "như", "vào", "ra", "lên", "xuống",
    "tôi", "bạn", "mình", "ạ", "nhé", "ơi", "à", "ừ", "the", "a", "an", "is", "of",
}


def normalize_vi(text: str) -> str:
    # chuan hoa NFC + don gian hoa khoang trang/ky tu vo hinh thuong gap khi
    # copy tu Word/PDF (giong ham normalize_text trong extract_text.py, gom o
    # day de dung chung cho ca ingest.py lan backend_rag.py)
    if not text:
        return ""
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\u00a0", " ").replace("\u200b", "")
    return text.strip()


def fold_accents(text: str) -> str:
    # bo dau tieng Viet - dung cho cache lookup "khoan dung" (vd nguoi dung go
    # khong dau "doi tra hang" van tim duoc cache cua "đổi trả hàng"), KHONG
    # dung cho index/BM25 chinh (bo dau lam mat thong tin ngu nghia, se tang
    # false-positive cho tim kiem chinh).
    text = unicodedata.normalize("NFD", text)
    text = "".join(c for c in text if unicodedata.category(c) != "Mn")
    text = unicodedata.normalize("NFC", text)
    return text.replace("đ", "d").replace("Đ", "D")


def vi_pretokenize_text(text: str) -> str:
    """
    Tra ve lai MOT CHUOI (khong phai list) da noi cac am tiet cung 1 tu ghep
    bang dau "_" - vi du "chính sách đổi trả" -> "chính_sách đổi trả" (neu
    underthesea nhan "đổi trả" la 2 tu rieng thi giu nguyen khoang trang giua
    2 tu do).

    LY DO can ham rieng nay thay vi chi dung vi_bm25_tokenizer(): BM25Retriever
    cua llama-index (ban dang dung) đã DEPRECATE va BO QUA HOAN TOAN tham so
    `tokenizer` truyen vao from_defaults() - no van tu tokenize lai bang
    bm25s.tokenize() voi regex noi bo. Cach duy nhat de "cay" ket qua tach tu
    tieng Viet vao la TIEN XU LY VAN BAN THANH CHUOI co dau "_" noi tu ghep
    TRUOC KHI dua cho bm25s.tokenize() - vi "_" nam trong \\w nen regex mac
    dinh (?u)\\b\\w\\w+\\b se giu nguyen "chính_sách" nhu 1 token, khong tach
    rieng "chính" va "sách" nua. Xem ViBM25Retriever trong backend_rag.py.
    """
    text = normalize_vi(text).lower()
    if not text:
        return ""

    if _HAS_UNDERTHESEA:
        try:
            tokens = _vi_word_tokenize(text)
        except Exception:
            tokens = text.split()
    else:
        tokens = text.split()

    tokens = [t for t in tokens if t and t not in VI_STOPWORDS]
    return " ".join(t.replace(" ", "_") for t in tokens)