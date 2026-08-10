import os
import fitz
from pptx import Presentation
from docx import Document as DocxDocument
import pandas as pd
from dotenv import load_dotenv

# ---- Cau hinh de bat/tat OCR anh bang Gemini Vision ----
# OCR anh ton API call, cho phep tat qua bien moi truong neu can extract nhanh
load_dotenv()
# Mac dinh TAT - OCR anh qua Gemini Vision ton token generation dang ke cho MOI
# anh (anh duoc tinh nhu mot luong token dau vao lon). Voi free-tier yeu, nen chi
# bat (ENABLE_IMAGE_OCR=true) khi thuc su co anh can trich xuat va da can nhac chi phi.
ENABLE_IMAGE_OCR = os.getenv("ENABLE_IMAGE_OCR", "false").lower() == "true"
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

_genai_client = None
def get_genai_client():
    # khoi tao client 1 lan duy nhat (lazy init), tranh loi khi khong co API key
    global _genai_client
    if _genai_client is None and GEMINI_API_KEY:
        from google import genai
        _genai_client = genai.Client(api_key=GEMINI_API_KEY)
    return _genai_client

# cau hinh thu muc va file dau ra
RAW_FOLDER = "raw_files"
BACKUP_FILE = "Backup/KTCT.txt"

# cache ket qua OCR anh de khong phai goi lai API moi lan re-ingest
IMAGE_OCR_CACHE_DIR = "Backup/image_ocr_cache"


def get_all_files(source_input):
    # lay danh sach tat ca cac file trong thu muc
    file_list = []
    if isinstance(source_input, list):
        for item in source_input:
            file_list.extend(get_all_files(item))
    elif os.path.isdir(source_input):
        for root, _, files in os.walk(source_input):
            for file in files:
                if not file.startswith("~$"):
                    file_list.append(os.path.join(root, file))
    elif os.path.isfile(source_input):
        file_list.append(source_input)
    return file_list


def process_pdf_content(file_path):
    # xu ly noi dung file pdf
    try:
        doc = fitz.open(file_path)
        text_out = ""
        for page in doc:
            blocks = page.get_text("blocks")
            for b in blocks:
                block_text = b[4].strip()
                if block_text.isdigit() and len(block_text) < 4:
                    continue
                text_out += block_text + "\n"
        return text_out
    except Exception as e:
        print(f"[WARN] Loi doc PDF {file_path}: {e}")
        return ""


def process_pptx_content(file_path):
    # xu ly noi dung file pptx
    try:
        prs = Presentation(file_path)
        text_out = []
        for slide in prs.slides:
            slide_text = []
            for shape in slide.shapes:
                if hasattr(shape, "text_frame"):
                    for paragraph in shape.text_frame.paragraphs:
                        p_text = ''.join(run.text for run in paragraph.runs)
                        if p_text.strip():
                            slide_text.append(p_text.strip())
                if shape.has_table:
                    for row in shape.table.rows:
                        row_text = [cell.text_frame.text.strip() for cell in row.cells if cell.text_frame.text.strip()]
                        if row_text:
                            slide_text.append(" | ".join(row_text))

            if slide_text:
                text_out.append("\n".join(slide_text))
        return "\n\n".join(text_out)
    except Exception as e:
        print(f"[WARN] Loi doc PPTX {file_path}: {e}")
        return ""


def process_docx_content(file_path):
    # xu ly noi dung file docx: paragraph + bang bieu, giu thu tu xuat hien
    try:
        doc = DocxDocument(file_path)
        parts = []

        # Duyet theo thu tu body de khong lam xao tron vi tri bang/doan van
        body = doc.element.body
        for child in body.iterchildren():
            tag = child.tag.split('}')[-1]
            if tag == 'p':
                for para in doc.paragraphs:
                    if para._p is child and para.text.strip():
                        parts.append(para.text.strip())
                        break
            elif tag == 'tbl':
                for table in doc.tables:
                    if table._tbl is child:
                        for row in table.rows:
                            cells = [c.text.strip() for c in row.cells if c.text.strip()]
                            if cells:
                                parts.append(" | ".join(cells))
                        break

        return "\n".join(parts)
    except Exception as e:
        print(f"[WARN] Loi doc DOCX {file_path}: {e}")
        return ""


def process_csv_content(file_path):
    # xu ly file csv -> chuyen thanh bang markdown de LLM/embedding de doc hon raw csv
    try:
        # thu doan nhieu encoding pho bien voi file tieng Viet
        for enc in ("utf-8", "utf-8-sig", "cp1258", "latin1"):
            try:
                df = pd.read_csv(file_path, encoding=enc)
                break
            except (UnicodeDecodeError, UnicodeError):
                continue
        else:
            return ""

        if df.empty:
            return ""

        # neu file qua lon, canh bao trong log nhung van xu ly (LLM se tu chunk sau)
        try:
            return df.to_markdown(index=False)
        except ImportError:
            # fallback neu chua cai 'tabulate' cho to_markdown
            return df.to_csv(index=False, sep="|")
    except Exception as e:
        print(f"[WARN] Loi doc CSV {file_path}: {e}")
        return ""


def process_image_content(file_path):
    # xu ly anh (so do, chup bang, chup slide...) bang Gemini Vision
    # -> mo ta noi dung + OCR chu trong anh, uu tien hon Tesseract OCR thuan
    # vi Gemini hieu duoc ca ngu nghia/cau truc (bang, bieu do...)
    if not ENABLE_IMAGE_OCR:
        return ""

    client = get_genai_client()
    if client is None:
        print(f"[WARN] Bo qua OCR anh {file_path}: chua co GEMINI_API_KEY")
        return ""

    # kiem tra cache truoc, tranh goi lai API cho anh da xu ly
    os.makedirs(IMAGE_OCR_CACHE_DIR, exist_ok=True)
    cache_path = os.path.join(
        IMAGE_OCR_CACHE_DIR, os.path.basename(file_path) + ".txt"
    )
    if os.path.exists(cache_path):
        with open(cache_path, "r", encoding="utf-8") as f:
            return f.read()

    try:
        from google.genai import types

        with open(file_path, "rb") as f:
            image_bytes = f.read()

        ext = os.path.splitext(file_path)[1].lower().replace(".", "")
        mime = f"image/{'jpeg' if ext in ('jpg', 'jpeg') else ext}"

        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=[
                types.Part.from_bytes(data=image_bytes, mime_type=mime),
                (
                    "Mô tả ngắn gọn nội dung hình ảnh này (sơ đồ, biểu đồ, ảnh chụp "
                    "slide/bảng...) và trích xuất TOÀN BỘ văn bản/số liệu xuất hiện "
                    "trong hình, giữ nguyên cấu trúc bảng nếu là bảng biểu. "
                    "Nếu ảnh không chứa nội dung học thuật liên quan (logo, ảnh trang trí), "
                    "trả lời rỗng."
                ),
            ],
        )
        text = (response.text or "").strip()

        with open(cache_path, "w", encoding="utf-8") as f:
            f.write(text)

        return text
    except Exception as e:
        print(f"[WARN] Loi OCR anh {file_path}: {e}")
        return ""


def smart_extract(raw_source, backup_file):
    # tao thu muc neu chua co
    os.makedirs(os.path.dirname(backup_file), exist_ok=True)
    all_files = get_all_files(raw_source)

    # mo file ghi du lieu
    with open(backup_file, "w", encoding="utf-8") as f:
        for file_path in all_files:
            content = ""
            ext = os.path.splitext(file_path)[1].lower()

            # phan loai file de xu ly
            if ext == ".pdf":
                content = process_pdf_content(file_path)
            elif ext in [".pptx", ".ppt"]:
                content = process_pptx_content(file_path)
            elif ext == ".docx":
                content = process_docx_content(file_path)
            elif ext == ".csv":
                content = process_csv_content(file_path)
            elif ext in [".png", ".jpg", ".jpeg"]:
                content = process_image_content(file_path)

            # ghi noi dung vao file tong
            if content:
                f.write(f"\n{'='*20}\nSOURCE_START: {os.path.basename(file_path)}\n{'='*20}\n")
                f.write(content)
                f.write(f"\nSOURCE_END: {os.path.basename(file_path)}\n")

    # thong bao hoan tat
    print(f"[*] da xu ly xong extract text: {backup_file}")


if __name__ == "__main__":
    if os.path.exists(RAW_FOLDER):
        smart_extract(RAW_FOLDER, BACKUP_FILE)