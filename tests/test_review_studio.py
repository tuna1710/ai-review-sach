import os
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from ebooklib import epub


class TestBookReviewStudio(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        os.environ["BOOK_DATA_DIR"] = self.tmp_dir.name

    def tearDown(self):
        self.tmp_dir.cleanup()

    def test_book_loader_txt_and_epub_and_rag_fallback(self):
        import book_loader as bl

        bl.ensure_data_dirs()

        # 1. Test .txt extraction & chunking
        txt_path = os.path.join(self.tmp_dir.name, "sample.txt")
        sample_text = (
            "Chương 1: Buổi sáng ở làng Vũ Đại.\n\n"
            + ("Chí Phèo tỉnh dậy nghe tiếng chim hót ngoài vườn chuối và mùi cháo hành. " * 80)
        )
        with open(txt_path, "w", encoding="utf-8") as f:
            f.write(sample_text)

        extracted_txt = bl.extract_text_from_file(txt_path)
        self.assertIn("làng Vũ Đại", extracted_txt)

        chunks = bl.chunk_text(extracted_txt, chunk_size=1000, overlap=100)
        self.assertGreater(len(chunks), 1)

        book_hash = bl.compute_book_hash(extracted_txt)
        with patch("book_loader.get_embedding", return_value=None):
            small_chunks, vecs = bl.index_book_chunks(book_hash, extracted_txt, force=True)
            self.assertGreater(len(small_chunks), 1)
            self.assertIsNone(vecs)
            evidence = bl.retrieve_book_evidence(book_hash, "cháo hành chim hót", text=extracted_txt, top_k=2)
            self.assertIn("cháo hành", evidence)

        # 2. Test .epub extraction
        epub_path = os.path.join(self.tmp_dir.name, "sample.epub")
        book = epub.EpubBook()
        book.set_identifier("test-book-01")
        book.set_title("Cuốn Sách Thử Nghiệm")
        book.set_language("vi")
        chap = epub.EpubHtml(title="Chương 1", file_name="chap_01.xhtml", lang="vi")
        chap.content = "<html><body><h1>Chương 1</h1><p>Đây là nội dung sách EPUB tiếng Việt.</p></body></html>"
        book.add_item(chap)
        book.add_item(epub.EpubNcx())
        book.add_item(epub.EpubNav())
        book.spine = ["nav", chap]
        epub.write_epub(epub_path, book, {})

        extracted_epub = bl.extract_text_from_file(epub_path)
        self.assertIn("nội dung sách EPUB tiếng Việt", extracted_epub)

    def test_exporter_md_docx_and_autosave(self):
        import exporter

        autosave_path = exporter.save_autosave_review("# Bản nháp\n\nNội dung đang viết dở.")
        self.assertTrue(os.path.exists(autosave_path))
        self.assertTrue(autosave_path.endswith("_autosave_last_review.md"))

        review_md = (
            "# Đọc lại Chí Phèo\n\n"
            "## Mở bài\n"
            "Một tác phẩm xuất sắc của **Nam Cao**.\n\n"
            "---\n\n"
            "## Kết luận\n"
            "Chấm điểm: 9.5/10."
        )
        paths = exporter.export_review(review_md, book_title="Chí Phèo")
        self.assertEqual(len(paths), 2)
        self.assertTrue(paths[0].endswith(".md"))
        self.assertTrue(paths[1].endswith(".docx"))
        for p in paths:
            self.assertTrue(os.path.exists(p))
            self.assertGreater(os.path.getsize(p), 0)

    def test_llm_client_options_and_keep_alive(self):
        import llm_client

        mock_resp = MagicMock()
        mock_resp.json.return_value = {"message": {"content": "<think>abc</think>Kết quả"}, "embeddings": [[0.5, 0.5]]}
        mock_resp.raise_for_status.return_value = None

        with patch("llm_client.requests.post", return_value=mock_resp) as mock_post:
            out = llm_client.chat_completion("test", "qwen3:14b")
            self.assertEqual(out, "Kết quả")
            chat_payload = mock_post.call_args.kwargs["json"]
            self.assertEqual(chat_payload["options"]["repeat_penalty"], 1.15)
            self.assertEqual(chat_payload["options"]["top_k"], 40)

            emb = llm_client.get_embedding("đoạn văn", "bge-m3")
            self.assertEqual(emb, [0.5, 0.5])
            embed_payload = mock_post.call_args.kwargs["json"]
            self.assertEqual(embed_payload["keep_alive"], 0)

    def test_seed_examples_if_empty(self):
        if "gradio" not in sys.modules:
            sys.modules["gradio"] = MagicMock()
        import app
        import book_loader as bl

        bl.ensure_data_dirs()
        app.seed_examples_if_empty()
        self.assertGreaterEqual(len(bl.list_style_sample_files()), 1)
        books_dir = bl.ensure_data_dirs()["books"]
        self.assertTrue(os.path.exists(os.path.join(books_dir, "sample_book_notes_chi_pheo.txt")))


if __name__ == "__main__":
    unittest.main()
