# 📚 AI Chuyên Review Sách (`ai-review-sach`)

[![Open In Colab - Chạy App Review Sách](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tuna1710/ai-review-sach/blob/main/colab_runner.ipynb)
[![Open In Colab - Train Văn Phong Review (Unsloth)](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tuna1710/ai-review-sach/blob/main/train_style.ipynb)

Hệ thống AI đọc sách đa định dạng (`.pdf`, `.epub`, `.txt`, `.md`) và viết bài **Review Sách** tiếng Việt sắc sảo, trung thực tuyệt đối với nội dung gốc, chạy qua **Ollama** + **Gradio** theo kiến trúc **Portable** (chạy mượt trên **Google Colab T4 GPU + Google Drive** hoặc **Offline 100%** trên máy cá nhân).

---

## Tính năng nổi bật
1. **Đọc sách đa định dạng & Cache thông minh:** Trích xuất văn bản sạch từ `.pdf` (`pymupdf`), `.epub` (`ebooklib` + `BeautifulSoup`), `.txt`, `.md`; hỗ trợ 2 chế độ **Đọc thông minh** (lấy mẫu đều tối đa 10 phần đại diện cho sách dài) và **Đọc toàn bộ sách**.
2. **RAG Kiểm chứng Bằng chứng (`bge-m3` + `numpy`):** Lập chỉ mục các đoạn nguyên văn (~700 ký tự) theo mã hash cuốn sách trong `./data/books_index/`, có fallback tìm kiếm từ khóa nếu chưa cài `bge-m3`.
3. **Fact-Check Critic Loop (Chống bịa đặt & Chống lộ Spoiler):** Tự động đối chiếu bài review với **Hồ sơ Phân tích Sách** để bắt lỗi bịa tên nhân vật/trích dẫn hoặc làm lộ cái kết khi đang bật chế độ **Tuyệt đối KHÔNG Spoiler**, đồng thời tự chỉnh sửa trước khi xuất bản.
4. **Linh hoạt đầu vào & Văn phong riêng:** Hỗ trợ upload file sách **và/hoặc** dán ghi chú đọc sách cá nhân; học nhịp điệu từ bài review mẫu trong `./data/style_samples/`.
5. **Gói chia sẻ Mạng xã hội & Xuất bản:** Tự động tạo Caption Facebook/Threads + 3 câu trích dẫn đắt giá nhất, xuất ra **`.md`** và **`.docx`** (kèm auto-save `_autosave_last_review.md`).

---

## 1. Cấu trúc thư mục dữ liệu (`./data`)

```text
AI_ReviewSach/ (trên Google Drive, hoặc ./data/ khi chạy Offline)
├── books/          # File sách (.pdf, .epub, .txt, .md)
├── books_index/    # Cache Hồ sơ Phân tích & vector embeddings (bge-m3) theo hash sách
├── style_samples/  # 2-5 bài review mẫu mang giọng văn riêng (.txt, .md)
├── datasets/       # File review_style.jsonl để fine-tune giọng văn riêng
├── models_gguf/    # Model .gguf & Modelfile sau khi train bằng Unsloth
└── outputs/        # Bài review xuất ra (.md, .docx) + _autosave_last_review.md
```

---

## 2. Chạy trên Google Colab (T4 GPU miễn phí)

1. Bấm nút **Open In Colab** ở đầu trang để mở [`colab_runner.ipynb`](https://colab.research.google.com/github/tuna1710/ai-review-sach/blob/main/colab_runner.ipynb).
2. Vào **Runtime → Change runtime type → T4 GPU → Save**.
3. Chạy lần lượt **3 Cell**:
   - **Cell 1:** Mount Google Drive (`MyDrive/AI_ReviewSach`), clone repo và symlink `./data`.
   - **Cell 2:** Cài đặt `zstd`, `pciutils`, Ollama (`OLLAMA_MAX_LOADED_MODELS=1`), kéo `qwen3:14b` và `bge-m3` (tự nạp `my-book-reviewer` nếu có `Modelfile` trong `models_gguf/`).
   - **Cell 3:** Cài thư viện và chạy `python app.py` để lấy link `https://xxxx.gradio.live`.

---

## 3. Chạy Offline 100% trên máy tính cá nhân

1. Cài đặt **Ollama** tại [ollama.com](https://ollama.com).
2. Kéo model cần thiết:
   ```bash
   ollama pull qwen3:14b
   ollama pull bge-m3
   ```
3. Clone repo, cài thư viện và chạy:
   ```bash
   git clone https://github.com/tuna1710/ai-review-sach.git
   cd ai-review-sach
   pip install -r requirements.txt
   python app.py
   ```
4. Biến môi trường tùy chọn: `BOOK_DATA_DIR`, `OLLAMA_URL`, `MODEL_NAME`, `GRADIO_AUTH` (dạng `user:pass`).
