import os
import shutil
from typing import List

import gradio as gr

from book_loader import (
    ensure_data_dirs,
    list_style_sample_files,
    save_style_sample_file,
)
from prompts import VIDEO_SCRIPT_TONE
from review_engine import DEFAULT_MODEL, generate_book_review

GENRES = [
    "Văn học / Tiểu thuyết",
    "Kinh tế / Kinh doanh",
    "Tâm lý / Phát triển bản thân",
    "Khoa học / Lịch sử / Xã hội",
    "Trinh thám / Kinh dị",
]

REVIEW_TONES = [
    "Sắc sảo, phân tích chiều sâu",
    "Gần gũi, tâm sự chân thành",
    "Thực dụng, chắt lọc bài học hành động",
    "Phản biện khắt khe, thẳng thắn",
    VIDEO_SCRIPT_TONE,
]

SPOILER_POLICIES = [
    "Tuyệt đối KHÔNG Spoiler (Cho người chưa đọc)",
    "Phân tích sâu (Cho phép Spoiler)",
]

READ_MODES = [
    "Đọc thông minh (Nhanh - tối đa 10 phần đại diện)",
    "Đọc toàn bộ sách (Kỹ nhất)",
]

MODEL_CHOICES = [
    "qwen3:14b",
    "gemma4:12b",
    "qwen3.5:9b",
    "qwen3:8b",
]


def seed_examples_if_empty() -> None:
    """Tự động copy dữ liệu mẫu từ ./examples/ sang ./data/ nếu thư mục đích đang trống."""
    examples_root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "examples")
    if not os.path.isdir(examples_root):
        return

    dirs = ensure_data_dirs()
    for sub in ("style_samples", "books"):
        src_dir = os.path.join(examples_root, sub)
        dst_dir = dirs.get(sub)
        if not dst_dir or not os.path.isdir(src_dir):
            continue
        existing = [
            f
            for f in os.listdir(dst_dir)
            if not f.startswith(".") and os.path.isfile(os.path.join(dst_dir, f))
        ]
        if not existing:
            for fname in os.listdir(src_dir):
                src_file = os.path.join(src_dir, fname)
                if os.path.isfile(src_file):
                    shutil.copy2(src_file, os.path.join(dst_dir, fname))


def _get_style_summary() -> str:
    files = list_style_sample_files()
    if not files:
        return "*(Chưa có bài review mẫu nào trong `./data/style_samples/`.)*"
    return "\n".join(f"- `{f}`" for f in files)


def _get_example_books_summary() -> str:
    dirs = ensure_data_dirs()
    bdir = dirs["books"]
    files = sorted(
        f
        for f in os.listdir(bdir)
        if not f.startswith(".") and os.path.isfile(os.path.join(bdir, f))
    )
    if not files:
        return "*(Chưa có file sách/ghi chú mẫu nào trong `./data/books/`.)*"
    return "\n".join(f"- `./data/books/{f}`" for f in files)


def handle_upload_style(files):
    if not files:
        return "⚠️ Vui lòng chọn ít nhất 1 file .txt hoặc .md.", _get_style_summary()
    dirs = ensure_data_dirs()
    count = 0
    for file_obj in files:
        src_path = file_obj.name if hasattr(file_obj, "name") else str(file_obj)
        fname = os.path.basename(src_path)
        if fname.lower().endswith((".txt", ".md")):
            shutil.copy2(src_path, os.path.join(dirs["style_samples"], fname))
            count += 1
    return f"✅ Đã lưu {count} bài văn phong mẫu.", _get_style_summary()


def handle_save_style_text(filename, content):
    if not filename or not content or not content.strip():
        return "⚠️ Vui lòng nhập cả tên file và nội dung bài review mẫu.", _get_style_summary()
    fpath = save_style_sample_file(filename, content)
    return f"✅ Đã lưu văn phong mẫu tại `{fpath}`.", _get_style_summary()


def load_sample_chi_pheo():
    dirs = ensure_data_dirs()
    sample_path = os.path.join(dirs["books"], "sample_book_notes_chi_pheo.txt")
    if os.path.isfile(sample_path):
        with open(sample_path, "r", encoding="utf-8") as f:
            content = f.read()
        return "Chí Phèo", "Nam Cao", content, "✅ Đã nạp ghi chú mẫu tác phẩm *Chí Phèo*!"
    return "", "", "", "⚠️ Không tìm thấy file mẫu trong `./data/books/`."


def build_ui() -> gr.Blocks:
    seed_examples_if_empty()

    model_options = list(MODEL_CHOICES)
    if DEFAULT_MODEL not in model_options:
        model_options.insert(0, DEFAULT_MODEL)

    with gr.Blocks(title="AI Chuyên Review Sách (ai-review-sach)") as demo:
        gr.Markdown(
            "# 📚 AI Chuyên Review Sách (`ai-review-sach`)\n"
            "Đọc sách `.pdf/.epub/.txt/.md` theo quy trình **Map-Reduce** + **RAG kiểm chứng (`bge-m3`)** + "
            "**Fact-Check Critic (Chống bịa đặt & Chống lộ Spoiler)** + **Xuất `.md/.docx`**."
        )

        with gr.Tabs():
            # ==========================================
            # TAB 1: TẠO BÀI REVIEW SÁCH
            # ==========================================
            with gr.Tab("📚 Tạo Bài Review Sách"):
                with gr.Row():
                    with gr.Column(scale=1):
                        with gr.Row():
                            book_title_tb = gr.Textbox(
                                label="Tên sách",
                                placeholder="Ví dụ: Chí Phèo, Nhà Giả Kim, Tư Duy Nhanh Và Chậm...",
                            )
                            author_tb = gr.Textbox(
                                label="Tác giả",
                                placeholder="Ví dụ: Nam Cao, Paulo Coelho...",
                            )

                        load_sample_btn = gr.Button("✨ Nạp nhanh dữ liệu mẫu (Chí Phèo)", size="sm")

                        book_file_input = gr.File(
                            label="Tải lên file sách (.pdf, .epub, .txt, .md) — không bắt buộc nếu đã dán ghi chú",
                            file_count="single",
                            file_types=[".pdf", ".epub", ".txt", ".md"],
                        )
                        user_notes_tb = gr.Textbox(
                            label="Ghi chú / Cảm nhận thô của bạn (dùng kèm file hoặc dùng độc lập)",
                            placeholder="Dán tóm tắt, các ý tâm đắc, hoặc cảm nhận cá nhân của bạn về cuốn sách...",
                            lines=5,
                        )

                        genre_dd = gr.Dropdown(
                            label="Thể loại sách",
                            choices=GENRES,
                            value=GENRES[0],
                        )
                        tone_dd = gr.Dropdown(
                            label="Giọng văn review",
                            choices=REVIEW_TONES,
                            value=REVIEW_TONES[0],
                        )
                        spoiler_radio = gr.Radio(
                            label="Chế độ Spoiler",
                            choices=SPOILER_POLICIES,
                            value=SPOILER_POLICIES[0],
                        )
                        read_mode_radio = gr.Radio(
                            label="Tốc độ đọc file dài (> 12 đoạn)",
                            choices=READ_MODES,
                            value=READ_MODES[0],
                        )
                        model_dd = gr.Dropdown(
                            label="Model Ollama (hỗ trợ model tự train)",
                            choices=model_options,
                            value=DEFAULT_MODEL,
                            allow_custom_value=True,
                        )
                        temp_slider = gr.Slider(
                            label="Temperature (độ sáng tạo)",
                            minimum=0.2,
                            maximum=0.8,
                            step=0.05,
                            value=0.45,
                        )
                        critic_cb = gr.Checkbox(
                            label="Bật kiểm duyệt chống bịa & chống Spoiler (Fact-Check Critic)",
                            value=True,
                        )

                        run_btn = gr.Button("✍️ Bắt đầu viết Review", variant="primary")
                        status_box = gr.Textbox(label="Trạng thái xử lý", interactive=False)

                    with gr.Column(scale=2):
                        with gr.Tabs():
                            with gr.Tab("📝 Bài Review & Caption MXH"):
                                review_output = gr.Markdown(
                                    label="Bài Review hoàn chỉnh",
                                    value="*Bài review sẽ hiển thị tại đây...*",
                                )
                                export_files = gr.Files(
                                    label="Tải xuống (.md / .docx)",
                                    interactive=False,
                                )
                            with gr.Tab("🔍 Hồ sơ Sách & Báo cáo Kiểm duyệt (Fact-Check)"):
                                dossier_output = gr.Markdown(
                                    value="*Hồ sơ phân tích sách thật và kết quả kiểm duyệt Critic sẽ hiển thị tại đây để bạn đối chiếu.*"
                                )

                load_sample_btn.click(
                    fn=load_sample_chi_pheo,
                    inputs=[],
                    outputs=[book_title_tb, author_tb, user_notes_tb, status_box],
                )

                run_btn.click(
                    fn=generate_book_review,
                    inputs=[
                        book_title_tb,
                        author_tb,
                        book_file_input,
                        user_notes_tb,
                        genre_dd,
                        tone_dd,
                        spoiler_radio,
                        read_mode_radio,
                        model_dd,
                        temp_slider,
                        critic_cb,
                    ],
                    outputs=[status_box, review_output, dossier_output, export_files],
                )

            # ==========================================
            # TAB 2: QUẢN LÝ VĂN PHONG MẪU
            # ==========================================
            with gr.Tab("✍️ Quản lý Văn phong mẫu"):
                gr.Markdown(
                    "Lưu 2–5 bài review mẫu mang giọng văn riêng của bạn vào `./data/style_samples/`. "
                    "Hệ thống sẽ học nhịp điệu và cách hành văn từ các file này."
                )
                with gr.Row():
                    with gr.Column():
                        style_list_md = gr.Markdown(value=_get_style_summary())
                        style_upload = gr.File(
                            label="Tải lên bài review mẫu (.txt, .md)",
                            file_count="multiple",
                            file_types=[".txt", ".md"],
                        )
                        upload_style_btn = gr.Button("📤 Lưu file tải lên")
                    with gr.Column():
                        style_name_tb = gr.Textbox(
                            label="Hoặc dán bài mẫu mới (tên file, ví dụ: my_review_style.txt)"
                        )
                        style_content_tb = gr.Textbox(
                            label="Nội dung bài review mẫu",
                            lines=8,
                        )
                        save_style_btn = gr.Button("💾 Lưu bài mẫu", variant="primary")
                        style_status_md = gr.Markdown("")

                upload_style_btn.click(
                    fn=handle_upload_style,
                    inputs=[style_upload],
                    outputs=[style_status_md, style_list_md],
                )
                save_style_btn.click(
                    fn=handle_save_style_text,
                    inputs=[style_name_tb, style_content_tb],
                    outputs=[style_status_md, style_list_md],
                )

            # ==========================================
            # TAB 3: GHI CHÚ SỬ DỤNG & DỮ LIỆU MẪU
            # ==========================================
            with gr.Tab("⚙️ Ghi chú Sử dụng & Dữ liệu mẫu"):
                gr.Markdown(
                    "### Hướng dẫn nhanh\n"
                    "1. Bạn có thể **tải lên file sách** (`.pdf`, `.epub`, `.txt`, `.md`) **hoặc chỉ dán ghi chú đọc sách** ở Tab 1.\n"
                    "2. Với sách dài (> 12 đoạn), nên chọn **Đọc thông minh** khi chạy trên Colab T4 để tối ưu thời gian.\n"
                    "3. Luôn kiểm tra tab **Hồ sơ Sách & Báo cáo Kiểm duyệt** để đối chiếu độ trung thực của trích dẫn.\n"
                    "4. Bản nháp được tự động lưu tạm tại `./data/outputs/_autosave_last_review.md`; bản hoàn chỉnh xuất ra `.md` và `.docx`.\n\n"
                    "### Dữ liệu mẫu hiện có trong `./data/books/`"
                )
                gr.Markdown(value=_get_example_books_summary())

    return demo


if __name__ == "__main__":
    app = build_ui()
    raw_auth = os.getenv("GRADIO_AUTH", "").strip()
    auth_arg = None
    if ":" in raw_auth:
        user, password = raw_auth.split(":", 1)
        if user and password:
            auth_arg = (user, password)
    share_flag = os.getenv("GRADIO_SHARE", "true").strip().lower() not in ("0", "false", "no")
    dirs = ensure_data_dirs()
    allowed_paths = sorted(
        {
            os.path.abspath(dirs["outputs"]),
            os.path.realpath(dirs["outputs"]),
            os.path.dirname(os.path.abspath(dirs["outputs"])),
            os.path.dirname(os.path.realpath(dirs["outputs"])),
        }
    )
    app.launch(share=share_flag, debug=True, auth=auth_arg, allowed_paths=allowed_paths)
