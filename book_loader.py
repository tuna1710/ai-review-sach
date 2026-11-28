import hashlib
import json
import os
import re
from typing import Any, Dict, List, Optional, Tuple

import fitz  # pymupdf
import numpy as np
from bs4 import BeautifulSoup
from ebooklib import ITEM_DOCUMENT, epub

from llm_client import get_embedding


def get_data_dir() -> str:
    return os.getenv("BOOK_DATA_DIR", "./data")


def ensure_data_dirs() -> Dict[str, str]:
    base = get_data_dir()
    subdirs = {
        "base": base,
        "books": os.path.join(base, "books"),
        "books_index": os.path.join(base, "books_index"),
        "style_samples": os.path.join(base, "style_samples"),
        "datasets": os.path.join(base, "datasets"),
        "models_gguf": os.path.join(base, "models_gguf"),
        "outputs": os.path.join(base, "outputs"),
    }
    for path in subdirs.values():
        os.makedirs(path, exist_ok=True)
    return subdirs


ensure_data_dirs()


def _clean_extracted_text(raw_text: str) -> str:
    """Xóa khoảng trắng thừa nhưng giữ nguyên cấu trúc đoạn văn."""
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    cleaned_lines: List[str] = []
    empty_count = 0
    for line in lines:
        if not line:
            empty_count += 1
            if empty_count <= 1 and cleaned_lines:
                cleaned_lines.append("")
        else:
            empty_count = 0
            cleaned_lines.append(line)
    return "\n".join(cleaned_lines).strip()


def extract_text_from_file(filepath: str) -> str:
    """Trích xuất văn bản sạch từ .pdf, .epub, .txt, .md."""
    if not filepath or not os.path.isfile(filepath):
        raise FileNotFoundError(f"Không tìm thấy file sách: {filepath}")

    ext = os.path.splitext(filepath)[1].lower()
    if ext in (".txt", ".md"):
        with open(filepath, "r", encoding="utf-8", errors="replace") as f:
            return _clean_extracted_text(f.read())

    if ext == ".pdf":
        parts: List[str] = []
        with pymupdf.open(filepath) as doc:
            for page in doc:
                page_text = page.get_text("text")
                if page_text and page_text.strip():
                    parts.append(page_text)
        return _clean_extracted_text("\n\n".join(parts))

    if ext == ".epub":
        book = epub.read_epub(filepath)
        parts = []
        for item in book.get_items_of_type(ITEM_DOCUMENT):
            soup = BeautifulSoup(item.get_content(), "html.parser")
            for tag in soup(["script", "style", "nav"]):
                tag.decompose()
            text = soup.get_text(separator="\n")
            if text and text.strip():
                parts.append(text)
        return _clean_extracted_text("\n\n".join(parts))

    raise ValueError(
        f"Định dạng file không được hỗ trợ: {ext}. Hỗ trợ: .pdf, .epub, .txt, .md"
    )


def chunk_text(
    text: str,
    chunk_size: int = 4500,
    overlap: int = 300,
) -> List[str]:
    """Chia nội dung sách thành các đoạn ~chunk_size ký tự có overlap."""
    cleaned = _clean_extracted_text(text)
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: List[str] = []
    start = 0
    text_len = len(cleaned)
    step_overlap = min(overlap, max(0, chunk_size // 4))

    while start < text_len:
        end = min(start + chunk_size, text_len)
        if end < text_len:
            # Ưu tiên ngắt ở ranh giới đoạn văn hoặc câu
            split_pos = cleaned.rfind("\n\n", start + chunk_size // 2, end)
            if split_pos == -1:
                split_pos = cleaned.rfind("\n", start + chunk_size // 2, end)
            if split_pos == -1:
                split_pos = cleaned.rfind(". ", start + chunk_size // 2, end)
            if split_pos != -1 and split_pos > start:
                end = split_pos + 1

        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= text_len:
            break
        start = max(start + 1, end - step_overlap)

    return chunks


def compute_book_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()[:16]


def get_book_cache_dir(book_hash: str) -> str:
    dirs = ensure_data_dirs()
    cache_dir = os.path.join(dirs["books_index"], book_hash)
    os.makedirs(cache_dir, exist_ok=True)
    return cache_dir


def load_cached_dossier(book_hash: str) -> Optional[Dict[str, Any]]:
    cache_dir = get_book_cache_dir(book_hash)
    dossier_path = os.path.join(cache_dir, "dossier.json")
    if not os.path.isfile(dossier_path):
        return None
    try:
        with open(dossier_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def save_cached_dossier(book_hash: str, data: Dict[str, Any]) -> str:
    cache_dir = get_book_cache_dir(book_hash)
    dossier_path = os.path.join(cache_dir, "dossier.json")
    with open(dossier_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    return dossier_path


def index_book_chunks(
    book_hash: str,
    text: str,
    small_chunk_size: int = 700,
    overlap: int = 100,
    force: bool = False,
) -> Tuple[List[str], Optional[np.ndarray]]:
    """Lập chỉ mục chunk nhỏ (~700 ký tự) vào ./data/books_index/<hash_sach>/."""
    cache_dir = get_book_cache_dir(book_hash)
    chunks_path = os.path.join(cache_dir, "chunks.json")
    vec_path = os.path.join(cache_dir, "index.npz")

    if not force and os.path.isfile(chunks_path):
        try:
            with open(chunks_path, "r", encoding="utf-8") as f:
                cached_chunks = json.load(f)
            if os.path.isfile(vec_path):
                npz = np.load(vec_path)
                return cached_chunks, npz["embeddings"]
            return cached_chunks, None
        except Exception:
            pass

    small_chunks = chunk_text(text, chunk_size=small_chunk_size, overlap=overlap)
    with open(chunks_path, "w", encoding="utf-8") as f:
        json.dump(small_chunks, f, ensure_ascii=False, indent=2)

    vectors: List[List[float]] = []
    embed_ok = True
    for ch in small_chunks:
        vec = get_embedding(ch)
        if vec is None:
            embed_ok = False
            break
        vectors.append(vec)

    if embed_ok and vectors:
        arr = np.asarray(vectors, dtype=np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        arr = arr / norms
        np.savez_compressed(vec_path, embeddings=arr)
        return small_chunks, arr

    return small_chunks, None


def _keyword_fallback_search(chunks: List[str], query: str, top_k: int = 3) -> List[str]:
    tokens = [t for t in re.findall(r"\w+", query.lower()) if len(t) > 1]
    if not tokens:
        return chunks[:top_k]

    scored: List[Tuple[int, int, str]] = []
    for idx, ch in enumerate(chunks):
        low = ch.lower()
        score = sum(low.count(tok) for tok in tokens)
        if score > 0:
            scored.append((score, -idx, ch))

    scored.sort(reverse=True)
    if not scored:
        return chunks[:top_k]
    return [item[2] for item in scored[:top_k]]


def retrieve_book_evidence(
    book_hash: str,
    query: str,
    text: Optional[str] = None,
    top_k: int = 3,
) -> str:
    """Truy xuất các đoạn nguyên văn trong sách liên quan tới luận điểm."""
    cache_dir = get_book_cache_dir(book_hash)
    chunks_path = os.path.join(cache_dir, "chunks.json")
    vec_path = os.path.join(cache_dir, "index.npz")

    chunks: List[str] = []
    embeddings: Optional[np.ndarray] = None

    if os.path.isfile(chunks_path):
        try:
            with open(chunks_path, "r", encoding="utf-8") as f:
                chunks = json.load(f)
            if os.path.isfile(vec_path):
                embeddings = np.load(vec_path)["embeddings"]
        except Exception:
            chunks = []
            embeddings = None

    if not chunks and text:
        chunks, embeddings = index_book_chunks(book_hash, text)

    if not chunks:
        return ""

    if embeddings is not None and len(embeddings) == len(chunks):
        q_vec = get_embedding(query)
        if q_vec is not None:
            q_arr = np.asarray(q_vec, dtype=np.float32)
            q_norm = np.linalg.norm(q_arr)
            if q_norm > 0:
                q_arr = q_arr / q_norm
                sims = embeddings @ q_arr
                top_indices = np.argsort(sims)[::-1][:top_k]
                selected = [chunks[int(i)] for i in top_indices]
                return "\n\n---\n\n".join(selected)

    selected = _keyword_fallback_search(chunks, query, top_k=top_k)
    return "\n\n---\n\n".join(selected)


def list_style_sample_files() -> List[str]:
    dirs = ensure_data_dirs()
    sdir = dirs["style_samples"]
    return sorted(
        f for f in os.listdir(sdir)
        if not f.startswith(".") and f.lower().endswith((".txt", ".md"))
        and os.path.isfile(os.path.join(sdir, f))
    )


def load_style_samples(max_chars: int = 2500) -> str:
    """Đọc các bài review mẫu trong ./data/style_samples/."""
    dirs = ensure_data_dirs()
    sdir = dirs["style_samples"]
    samples: List[str] = []
    total_len = 0

    for fname in list_style_sample_files():
        fpath = os.path.join(sdir, fname)
        try:
            with open(fpath, "r", encoding="utf-8") as f:
                content = f.read().strip()
            if not content:
                continue
            remaining = max_chars - total_len
            if remaining <= 0:
                break
            snippet = content[:remaining]
            samples.append(f"--- Văn phong mẫu: {fname} ---\n{snippet}")
            total_len += len(snippet)
        except OSError:
            continue

    if not samples:
        return (
            "Chưa có bài review mẫu riêng. Hãy viết bằng văn phong tiếng Việt tự nhiên, "
            "sắc sảo, có dẫn chứng cụ thể, tránh sáo rỗng."
        )
    return "\n\n".join(samples)


def save_style_sample_file(filename: str, content: str) -> str:
    dirs = ensure_data_dirs()
    clean_name = os.path.basename(filename.strip())
    if not clean_name.lower().endswith((".txt", ".md")):
        clean_name += ".txt"
    fpath = os.path.join(dirs["style_samples"], clean_name)
    with open(fpath, "w", encoding="utf-8") as f:
        f.write(content.strip() + "\n")
    return fpath
