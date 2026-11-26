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


# Stopword ban khong dau (vd "co", "cua", "la") - loc trong phan am tiet bo dau,
# vi cau hoi khong dau se khong bi VI_STOPWORDS (co dau) loc.
_FOLDED_STOPWORDS = {fold_accents(w) for w in VI_STOPWORDS} | {"ko", "khong", "k", "nao", "gi", "vay", "shop"}


def vi_pretokenize_text(text: str, with_folded: bool = True) -> str:
    """
    Tra ve MOT CHUOI da noi cac am tiet cung 1 tu ghep bang "_" (vd "chính sách
    đổi trả" -> "chính_sách đổi_trả"), dung TRUOC KHI dua vao bm25s.tokenize().
    Ly do: BM25Retriever cua llama-index bo qua tham so tokenizer, nen phai cay
    ket qua tach tu vao chinh van ban (xem vi_bm25.py).

    with_folded=True: noi them cac AM TIET DA BO DAU (vd "doi", "tra"). Khach
    hang hay go khong dau ("may loc nuoc"); underthesea khong tach tu ghep duoc
    tren van ban khong dau, nen phan khong dau so khop theo tung am tiet. Ap
    dung CA cho tai lieu lan cau hoi, nen cau co dau van khop nhu cu (them 1
    lop diem dong deu), cau khong dau thi khop qua lop am tiet bo dau.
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
    out = [t.replace(" ", "_") for t in tokens]
    if with_folded:
        folded = []
        for t in tokens:
            for syl in t.split():
                f = fold_accents(syl)
                if f in _FOLDED_STOPWORDS:
                    continue
                folded.append("f_" + f)
        out.extend(folded)
    return " ".join(out)
