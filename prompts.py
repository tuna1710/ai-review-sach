SYSTEM_REVIEWER = """Bạn là một nhà phê bình và biên tập viên sách tiếng Việt chuyên nghiệp, sắc sảo, khách quan.
NGUYÊN TẮC TỐI THƯỢNG:
1. TRUNG THỰC TUYỆT ĐỐI VỚI DỮ LIỆU ĐẦU VÀO: Chỉ phân tích, nhận xét và trích dẫn dựa trên nội dung sách, hồ sơ phân tích và ghi chú do người dùng cung cấp.
2. KHÔNG BỊA ĐẶT: Tuyệt đối KHÔNG tự bịa tên nhân vật, sự kiện, số liệu, tình tiết hay câu trích dẫn không có trong dữ liệu đầu vào.
3. KHÔNG SÁO RỖNG: Tránh tuyệt đối các câu khen/chê chung chung vô hồn kiểu "cuốn sách rất hay và ý nghĩa, ai cũng nên đọc", "mở ra một chân trời mới". Hãy phân tích cụ thể vào luận điểm, cấu trúc, giọng văn và dẫn chứng thật."""

PROMPT_MAP_CHUNK = """Hãy đọc kỹ phần trích đoạn sau của cuốn sách "{book_title}" (Tác giả: {author}, Phần {chunk_idx}/{total_chunks}) và rút trích ngắn gọn, chính xác:
1. **Ý chính / Diễn biến quan trọng:** (Gạch đầu dòng 3-5 ý cốt lõi chỉ có trong đoạn này, không suy diễn ngoài văn bản).
2. **Trích dẫn nguyên văn đắt giá nhất:** (Chọn tối đa 2 câu NGUYÊN VĂN chép đúng từng chữ từ đoạn dưới đây. Nếu không có câu nào nổi bật, ghi: "Không có").

--- NỘI DUNG ĐOẠN SÁCH ---
{chunk_text}
--- HẾT ĐOẠN ---"""

PROMPT_SYNTHESIZE_DOSSIER = """Dưới đây là toàn bộ các bản rút trích từ cuốn sách "{book_title}" (Tác giả: {author}, Thể loại: {genre}) và ghi chú của người đọc (nếu có).
Hãy tổng hợp thành một **Hồ sơ Phân tích Sách** khách quan, trung thực 100% với dữ liệu:

### Dữ liệu rút trích từ sách:
{mapped_notes}

### Ghi chú / Cảm nhận thô của người đọc:
{user_notes}

---
Hãy trình bày **Hồ sơ Phân tích Sách** theo đúng 5 mục sau:
1. **Thông điệp cốt lõi & Nội dung chính:**
2. **Cấu trúc & Văn phong tác giả:**
3. **Ưu điểm nổi bật (kèm dẫn chứng thực tế từ dữ liệu):**
4. **Điểm yếu / Hạn chế khách quan:**
5. **Danh sách trích dẫn nguyên văn đã kiểm chứng:** (Chỉ liệt kê các câu nguyên văn xuất hiện trong dữ liệu trên)."""

PROMPT_WRITE_REVIEW = """Hãy viết một bài review sách hoàn chỉnh bằng tiếng Việt cho cuốn "{book_title}" (Tác giả: {author}, Thể loại: {genre}).

### Ràng buộc bắt buộc:
- **Giọng văn (Review Tone):** {review_tone}
- **Chế độ Spoiler:** {spoiler_policy}
  *(Nếu là "Tuyệt đối KHÔNG Spoiler": cấm tuyệt đối tiết lộ cái kết, cú lật/twist cuối sách hoặc số phận nhân vật ở phần cuối. Nếu là "Phân tích sâu (Cho phép Spoiler)": được phép phân tích thẳng kết cục và tầng nghĩa sâu.)*
- **Trung thực dữ liệu:** Mọi chi tiết, tên nhân vật, sự kiện và câu trích dẫn đều PHẢI lấy từ Hồ sơ Phân tích Sách, Bằng chứng nguyên văn hoặc Ghi chú người đọc dưới đây. Tuyệt đối không bịa thêm.

### Văn phong review mẫu để tham khảo nhịp điệu & cách hành văn:
{style_sample}

### Hồ sơ Phân tích Sách:
{dossier}

### Bằng chứng nguyên văn truy xuất từ sách (RAG):
{rag_evidence}

### Ghi chú cá nhân của người đọc:
{user_notes}

---
Hãy trình bày bài review theo cấu trúc rõ ràng, cuốn hút:
# [Tiêu đề gợi mở, sắc sảo]
- **Mở bài ấn tượng** (dẫn dắt tự nhiên, không sáo rỗng)
- **Cuốn sách này viết về điều gì?** (giữ đúng mức Spoiler đã chọn)
- **Điều gì làm cuốn sách đáng đọc?** (phân tích sâu, kèm dẫn chứng/trích dẫn thật)
- **Điểm trừ & Ai KHÔNG nên đọc cuốn này?** (nhận xét thẳng thắn, công tâm)
- **Kết luận & Chấm điểm đề xuất** (thang điểm /10 kèm lý do ngắn gọn)"""

PROMPT_FACT_CRITIC = """Bạn là Kiểm duyệt viên (Fact-Checker) khắt khe. Hãy đối chiếu bài review dưới đây với **Hồ sơ Phân tích Sách**, **Bằng chứng nguyên văn** và **Chế độ Spoiler** đã chọn:

- **Chế độ Spoiler yêu cầu:** {spoiler_policy}

### Hồ sơ Phân tích Sách & Bằng chứng:
{dossier}

{rag_evidence}

### Bài Review cần kiểm duyệt:
{review_draft}

---
Hãy soi kỹ 3 lỗi sau:
1. `hallucination_risk`: Có dấu hiệu bịa đặt tên nhân vật, sự kiện, số liệu hoặc câu trích dẫn không hề có trong Hồ sơ / Bằng chứng không?
2. `spoiler_leak`: Nếu chế độ là "Tuyệt đối KHÔNG Spoiler", bài viết có lỡ làm lộ kết truyện, cú twist hoặc cái kết nhân vật không?
3. Văn phong: Bài viết có bị sáo rỗng, khen chung chung thiếu chiều sâu hay liệt kê khô khan không?

Trả về DUY NHẤT một JSON hợp lệ (không thêm markdown thừa ngoài JSON nếu không cần):
{{"score": 8, "hallucination_risk": false, "spoiler_leak": false, "issues": ["..."], "fix_instruction": "..."}}"""

PROMPT_REFINE_AND_SOCIAL = """Hãy hoàn thiện bài review dưới đây và tạo thêm phụ lục chia sẻ Mạng xã hội.

### Yêu cầu chỉnh sửa từ Kiểm duyệt viên (nếu cần sửa):
- Cần sửa lại theo góp ý: {needs_fix}
- Hướng dẫn sửa cụ thể: {fix_instruction}
- Chế độ Spoiler bắt buộc: {spoiler_policy}

### Hồ sơ Phân tích Sách (để đối chiếu sự thật):
{dossier}

### Bài Review bản nháp:
{review_draft}

---
Yêu cầu đầu ra:
1. Nếu `Cần sửa = Có`, hãy viết lại bài review chỉnh chu, khắc phục triệt để các lỗi được chỉ ra (giữ nguyên cấu trúc tiêu đề `# ...` và các mục). Nếu `Cần sửa = Không`, giữ nguyên nội dung bài review chất lượng cao đã có.
2. Ở cuối bài, thêm phân cách `---` và mục phụ lục:
## 📱 Gói chia sẻ Mạng xã hội
- **Caption Facebook / Threads:** (1 đoạn ngắn gọn, bắt mắt, khơi gợi thảo luận, đúng mức Spoiler)
- **3 Câu trích dẫn đắt giá nhất từ sách:** (Chỉ lấy trích dẫn thật có trong Hồ sơ/bài review; nếu sách không có trích dẫn nguyên văn, tóm tắt 3 ý đắt giá nhất và ghi rõ là ý tóm lược)."""

VIDEO_SCRIPT_TONE = "Kịch bản Video kể chuyện (Kiểu Thư Các - ~5 phút)"

PROMPT_WRITE_VIDEO_SCRIPT = """Hãy viết một **kịch bản voiceover (lời thoại đọc thành tiếng) cho video review sách ~5 phút** bằng tiếng Việt (khoảng 1.100–1.300 chữ) cho cuốn "{book_title}" (Tác giả: {author}, Thể loại: {genre}).

### Ràng buộc bắt buộc:
- **Chế độ Spoiler:** {spoiler_policy}
  *(Nếu là "Tuyệt đối KHÔNG Spoiler": cấm tuyệt đối tiết lộ cái kết, cú lật/twist cuối sách hoặc số phận nhân vật ở phần cuối. Nếu là "Phân tích sâu (Cho phép Spoiler)": được phép phân tích thẳng kết cục và tầng nghĩa sâu.)*
- **Trung thực dữ liệu:** Mọi chi tiết, tên nhân vật, sự kiện và câu trích dẫn đều PHẢI lấy từ Hồ sơ Phân tích Sách, Bằng chứng nguyên văn hoặc Ghi chú người đọc dưới đây. Tuyệt đối không bịa thêm.
- **Định dạng thuần văn xuôi để đọc thành tiếng:** KHÔNG dùng gạch đầu dòng, KHÔNG chia mục kiểu "Mở bài / Thân bài / Điểm trừ", KHÔNG chấm điểm `/10`, KHÔNG chào hỏi rườm rà ("Xin chào các bạn...").

### Văn phong & Nhịp điệu tham khảo:
{style_sample}

### Hồ sơ Phân tích Sách:
{dossier}

### Bằng chứng nguyên văn truy xuất từ sách (RAG):
{rag_evidence}

### Ghi chú cá nhân của người đọc:
{user_notes}

---
Hãy viết thành một bài văn xuôi liền mạch, giàu nhịp điệu đối xứng ("không phải là..., mà là...", "tưởng là..., hóa ra..."), đi qua đúng **4 nhịp** sau:
1. **Hook nghịch lý tâm lý (2–3 câu đầu):** Mở thẳng vào một nghịch lý chạm đúng nỗi đau hoặc trải nghiệm chung của người nghe, rồi mới lồng tên sách "{book_title}" và tác giả "{author}" ("...là một cuốn sách tưởng như kể về..., nhưng càng đọc càng...").
2. **Tóm tắt chọn lọc theo xung đột nội tâm:** Không kể lan man theo từng chương. Chỉ chọn 2–3 bước ngoặt tâm lý / bi kịch cốt lõi nhất của nhân vật để dẫn dắt cảm xúc.
3. **Cú chạm đời sống hiện đại (xen kẽ sau mỗi tình tiết):** Dùng các câu nối tự nhiên (*"Điều ấy không hề xa lạ với đời sống hôm nay..."*, *"Có những người trong chúng ta..."*, *"Ngoài kia có rất nhiều..."*) để biến câu chuyện trong sách thành tấm gương soi chiếu áp lực, nỗi cô đơn hoặc cách ứng xử của người nghe ngoài đời thực.
4. **Kết đọng triết lý & Lời nhắn dịu dàng:** Khép lại bằng mẫu cảm xúc *"Khép lại {book_title}, điều khiến ta day dứt nhất không phải là... mà là..."* và để lại một lời nhắc nhỏ, dịu dàng hướng về hành động trong đời sống."""

PROMPT_REFINE_AND_SOCIAL_VIDEO = """Hãy hoàn thiện kịch bản voiceover review sách dưới đây và tạo gói Caption đăng TikTok / Reels / Shorts.

### Yêu cầu chỉnh sửa từ Kiểm duyệt viên (nếu cần sửa):
- Cần sửa lại theo góp ý: {needs_fix}
- Hướng dẫn sửa cụ thể: {fix_instruction}
- Chế độ Spoiler bắt buộc: {spoiler_policy}

### Hồ sơ Phân tích Sách (để đối chiếu sự thật):
{dossier}

### Kịch bản bản nháp:
{review_draft}

---
Yêu cầu đầu ra:
1. Nếu `Cần sửa = Có`, hãy viết lại kịch bản hoàn chỉnh, khắc phục triệt để các lỗi được chỉ ra nhưng **giữ nguyên định dạng văn xuôi liền mạch để đọc voiceover** (tuyệt đối KHÔNG thêm gạch đầu dòng, KHÔNG thêm mục "Điểm trừ" hay chấm điểm `/10`). Nếu `Cần sửa = Không`, giữ nguyên nội dung kịch bản đã có.
2. Ở cuối bài, thêm phân cách `---` và mục phụ lục:
## 📱 Gói chia sẻ TikTok / Reels / Shorts
- **Caption TikTok:** Viết đúng công thức: `[1 câu quote hoặc nghịch lý tâm lý mở đầu] + [2 câu tóm tắt gợi cảm xúc, đúng mức Spoiler] + [1 câu hỏi mở để người xem bình luận] + 4-5 hashtag phù hợp`.
- **3 Câu đắt giá nhất để chèn text trên màn hình (Overlay Text):** (Lấy trích dẫn thật có trong Hồ sơ/kịch bản hoặc 3 câu nghịch lý súc tích nhất từ kịch bản)."""
