import json
import os
import re
from typing import Any, Dict, Generator, List, Optional, Tuple

from book_loader import (
    chunk_text,
    compute_book_hash,
    extract_text_from_file,
    index_book_chunks,
    load_cached_dossier,
    load_style_samples,
    retrieve_book_evidence,
    save_cached_dossier,
)
from exporter import export_review, save_autosave_review
from llm_client import chat_completion
from prompts import (
    PROMPT_FACT_CRITIC,
    PROMPT_MAP_CHUNK,
    PROMPT_REFINE_AND_SOCIAL,
    PROMPT_REFINE_AND_SOCIAL_VIDEO,
    PROMPT_SYNTHESIZE_DOSSIER,
    PROMPT_WRITE_REVIEW,
    PROMPT_WRITE_VIDEO_SCRIPT,
    SYSTEM_REVIEWER,
    VIDEO_SCRIPT_TONE,
)

DEFAULT_MODEL = os.getenv("MODEL_NAME", "qwen3:14b")


def _extract_json_block(text: str) -> Optional[Dict[str, Any]]:
    if not text:
        return None
    try:
        return json.loads(text.strip())
    except Exception:
        pass
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except Exception:
            return None
    return None


def _sample_representative_chunks(chunks: List[str], max_chunks: int = 10) -> List[str]:
    """Lấy mẫu đều từ đầu, giữa, cuối sách khi ở chế độ đọc thông minh."""
    if len(chunks) <= max_chunks:
        return chunks
    indices = [
        round(i * (len(chunks) - 1) / (max_chunks - 1))
        for i in range(max_chunks)
    ]
    # Đảm bảo không trùng chỉ số
    seen = set()
    unique_indices = []
    for idx in indices:
        if idx not in seen:
            seen.add(idx)
            unique_indices.append(idx)
    return [chunks[i] for i in unique_indices]


def generate_book_review(
    book_title: str,
    author: str,
    book_file: Any,
    user_notes: str,
    genre: str,
    review_tone: str,
    spoiler_policy: str,
    read_mode: str,
    model_name: str,
    temperature: float,
    enable_fact_critic: bool,
) -> Generator[Tuple[str, str, str, Optional[List[str]]], None, None]:
    """Quy trình đọc sách & viết review kiểm chứng sự thật cho Gradio."""
    clean_title = (book_title or "").strip() or "Chưa đặt tên sách"
    clean_author = (author or "").strip() or "Chưa rõ tác giả"
    clean_notes = (user_notes or "").strip()
    chosen_model = (model_name or DEFAULT_MODEL).strip()

    file_path = None
    if book_file is not None:
        file_path = book_file.name if hasattr(book_file, "name") else str(book_file)

    if not file_path and not clean_notes:
        yield (
            "⚠️ Vui lòng tải lên file sách (.pdf, .epub, .txt, .md) hoặc nhập ghi chú đọc sách của bạn.",
            "",
            "",
            None,
        )
        return

    try:
        style_sample = load_style_samples()
        dossier_text = ""
        rag_evidence = "(Không có file sách; phân tích dựa trên ghi chú người đọc.)"
        book_hash = ""
        raw_text = ""

        # Bước 1: Đọc file sách (nếu có) & Map-Reduce
        if file_path:
            yield (
                "⏳ Bước 1/5: Đang trích xuất văn bản từ file sách...",
                "",
                "",
                None,
            )
            raw_text = extract_text_from_file(file_path)
            if not raw_text:
                raise ValueError("File sách không chứa văn bản đọc được (có thể là PDF dạng ảnh scan).")

            book_hash = compute_book_hash(raw_text)
            cached = load_cached_dossier(book_hash)

            if cached and cached.get("dossier"):
                dossier_text = cached["dossier"]
                yield (
                    "⚡ Đã tìm thấy Hồ sơ Phân tích Sách trong cache! Bỏ qua bước đọc lại từ đầu.",
                    "",
                    f"## Hồ sơ Phân tích Sách (Từ cache)\n\n{dossier_text}",
                    None,
                )
            else:
                all_chunks = chunk_text(raw_text, chunk_size=4500, overlap=300)
                total_all = len(all_chunks)
                is_smart_mode = read_mode.startswith("Đọc thông minh")

                if total_all > 12 and is_smart_mode:
                    selected_chunks = _sample_representative_chunks(all_chunks, max_chunks=10)
                    yield (
                        f"📚 Sách dài {total_all} đoạn (~{len(raw_text):,} ký tự). Đang dùng chế độ Đọc thông minh ({len(selected_chunks)} phần đại diện)...",
                        "",
                        "",
                        None,
                    )
                else:
                    selected_chunks = all_chunks
                    yield (
                        f"📚 Sách gồm {total_all} đoạn (~{len(raw_text):,} ký tự). Bắt đầu đọc và rút trích từng phần...",
                        "",
                        "",
                        None,
                    )

                mapped_parts: List[str] = []
                total_sel = len(selected_chunks)
                for idx, ch in enumerate(selected_chunks, 1):
                    yield (
                        f"⏳ Bước 1/5: Đang đọc & rút trích phần {idx}/{total_sel}...",
                        "",
                        "\n\n".join(mapped_parts[-2:]),
                        None,
                    )
                    map_prompt = PROMPT_MAP_CHUNK.format(
                        book_title=clean_title,
                        author=clean_author,
                        chunk_idx=idx,
                        total_chunks=total_sel,
                        chunk_text=ch,
                    )
                    summary = chat_completion(
                        map_prompt, chosen_model, 0.3, SYSTEM_REVIEWER
                    )
                    mapped_parts.append(f"### Phần {idx}/{total_sel}\n{summary}")

                yield (
                    "⏳ Bước 2/5: Đang tổng hợp Hồ sơ Phân tích Sách & lập chỉ mục bằng chứng (bge-m3)...",
                    "",
                    "",
                    None,
                )
                synth_prompt = PROMPT_SYNTHESIZE_DOSSIER.format(
                    book_title=clean_title,
                    author=clean_author,
                    genre=genre,
                    mapped_notes="\n\n".join(mapped_parts),
                    user_notes=clean_notes or "(Không có)",
                )
                dossier_text = chat_completion(
                    synth_prompt, chosen_model, 0.35, SYSTEM_REVIEWER
                )
                save_cached_dossier(
                    book_hash,
                    {
                        "book_title": clean_title,
                        "author": clean_author,
                        "dossier": dossier_text,
                    },
                )
                # Lập chỉ mục RAG cho các chunk nhỏ (~700 ký tự)
                index_book_chunks(book_hash, raw_text)

            rag_query = f"{clean_title} {genre} {clean_notes[:300]}"
            retrieved = retrieve_book_evidence(
                book_hash, rag_query, text=raw_text, top_k=4
            )
            if retrieved:
                rag_evidence = retrieved
        else:
            # Không có file sách -> tổng hợp trực tiếp từ ghi chú của người đọc
            yield (
                "⏳ Bước 1-2/5: Đang tổng hợp Hồ sơ từ ghi chú đọc sách của bạn...",
                "",
                "",
                None,
            )
            synth_prompt = PROMPT_SYNTHESIZE_DOSSIER.format(
                book_title=clean_title,
                author=clean_author,
                genre=genre,
                mapped_notes="(Người dùng không tải file sách, chỉ cung cấp ghi chú cá nhân.)",
                user_notes=clean_notes,
            )
            dossier_text = chat_completion(
                synth_prompt, chosen_model, 0.35, SYSTEM_REVIEWER
            )

        dossier_report = f"## 🔍 Hồ sơ Phân tích Sách\n\n{dossier_text}"

        # Bước 3: Viết bản nháp Review / Kịch bản Video
        is_video_script = (review_tone or "").strip() == VIDEO_SCRIPT_TONE or "Kịch bản Video" in (review_tone or "")
        yield (
            "⏳ Bước 3/5: Đang viết Kịch bản Video kể chuyện..." if is_video_script else "⏳ Bước 3/5: Đang viết bài Review theo giọng văn & văn mẫu đã chọn...",
            "",
            dossier_report,
            None,
        )
        if is_video_script:
            write_prompt = PROMPT_WRITE_VIDEO_SCRIPT.format(
                book_title=clean_title,
                author=clean_author,
                genre=genre,
                spoiler_policy=spoiler_policy,
                style_sample=style_sample,
                dossier=dossier_text,
                rag_evidence=rag_evidence,
                user_notes=clean_notes or "(Không có)",
            )
        else:
            write_prompt = PROMPT_WRITE_REVIEW.format(
                book_title=clean_title,
                author=clean_author,
                genre=genre,
                review_tone=review_tone,
                spoiler_policy=spoiler_policy,
                style_sample=style_sample,
                dossier=dossier_text,
                rag_evidence=rag_evidence,
                user_notes=clean_notes or "(Không có)",
            )
        review_draft = chat_completion(
            write_prompt, chosen_model, float(temperature), SYSTEM_REVIEWER
        )
        save_autosave_review(review_draft)

        # Bước 4: Fact-Check Critic Loop
        needs_fix = "Không"
        fix_instruction = "Không có lỗi lớn."
        if enable_fact_critic:
            yield (
                "⏳ Bước 4/5: Kiểm duyệt viên (Fact-Checker) đang soi lỗi bịa đặt & lộ Spoiler...",
                review_draft,
                dossier_report,
                None,
            )
            critic_prompt = PROMPT_FACT_CRITIC.format(
                spoiler_policy=spoiler_policy,
                dossier=dossier_text,
                rag_evidence=rag_evidence,
                review_draft=review_draft,
            )
            critic_raw = chat_completion(
                critic_prompt, chosen_model, 0.2, SYSTEM_REVIEWER
            )
            critic_json = _extract_json_block(critic_raw)

            if critic_json:
                score = critic_json.get("score", 8)
                hallucination = bool(critic_json.get("hallucination_risk", False))
                spoiler_leak = bool(critic_json.get("spoiler_leak", False))
                issues = critic_json.get("issues", [])
                fix_instruction = critic_json.get("fix_instruction", "") or "Cải thiện độ sắc sảo và dẫn chứng."

                issues_md = "\n".join(f"- {it}" for it in issues) if issues else "- Không phát hiện lỗi nghiêm trọng."
                critic_report = (
                    f"## 🛡️ Báo cáo Kiểm duyệt (Fact-Check Critic)\n\n"
                    f"- **Điểm chất lượng:** {score}/10\n"
                    f"- **Rủi ro bịa đặt (Hallucination):** {'⚠️ Có' if hallucination else '✅ Không'}\n"
                    f"- **Lộ Spoiler:** {'⚠️ Có' if spoiler_leak else '✅ Không'}\n"
                    f"- **Chi tiết kiểm tra:**\n{issues_md}\n"
                    f"- **Đề xuất chỉnh sửa:** {fix_instruction}"
                )
                dossier_report = f"{dossier_report}\n\n---\n\n{critic_report}"

                if hallucination or spoiler_leak or (isinstance(score, (int, float)) and score < 7):
                    needs_fix = "Có"
            else:
                dossier_report = f"{dossier_report}\n\n---\n\n## 🛡️ Báo cáo Kiểm duyệt\n\n{critic_raw}"

        # Bước 5: Tinh chỉnh (nếu Critic báo lỗi) & Tạo gói Caption MXH
        yield (
            "⏳ Bước 5/5: Đang hoàn thiện bài Review & tạo gói Caption Mạng xã hội...",
            review_draft,
            dossier_report,
            None,
        )
        refine_template = PROMPT_REFINE_AND_SOCIAL_VIDEO if is_video_script else PROMPT_REFINE_AND_SOCIAL
        refine_prompt = refine_template.format(
            needs_fix=needs_fix,
            fix_instruction=fix_instruction,
            spoiler_policy=spoiler_policy,
            dossier=dossier_text,
            review_draft=review_draft,
        )
        final_review = chat_completion(
            refine_prompt, chosen_model, max(0.3, float(temperature) - 0.1), SYSTEM_REVIEWER
        )
        save_autosave_review(final_review)

        # Xuất .md và .docx
        yield (
            "⏳ Đang xuất bài Review ra .md và .docx...",
            final_review,
            dossier_report,
            None,
        )
        exported_files = export_review(final_review, book_title=clean_title)
        yield (
            "🎉 Hoàn tất! Bài review đã được kiểm duyệt và xuất ra .md & .docx trong ./data/outputs/.",
            final_review,
            dossier_report,
            exported_files,
        )
    except Exception as exc:
        yield f"❌ Lỗi: {exc}", "", "", None
