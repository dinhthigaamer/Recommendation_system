# Tác tử LLM và agentic RAG trong hệ gợi ý sách: thiết kế, truy vết và đánh giá

Ghi chú đọc: đường dẫn code tính từ `repo/backend/bookrec/`, file kết quả nằm ở `repo/backend/eval_out/`. K3 là tên kiến trúc của hệ, mô tả ở Mục 4. "Thiết kế K3" là tài liệu `docs/superpowers/plans/2026-11-14-book-multiagent-arch-v2.md`.

## 1. Tóm tắt

Ứng dụng demo gợi ý sách có ba luồng (stream) trên trang chủ và một tab tìm kiếm. Ba phần gọi mô hình ngôn ngữ lớn (Large Language Model, LLM). Luồng còn lại chỉ dùng học máy cổ điển (classic machine learning), từ đây gọi là ML cổ điển, và là mốc so sánh nhìn thấy được (`repo/backend/README.md:5-14`).

Một tác tử (agent) là một hàm gọi LLM có kiểu vào và kiểu ra cố định. Ba tác tử gọi LLM một lần, riêng `WebScout` gọi hai lần. Code điều khiển mọi bước, còn LLM chỉ điền đầu ra có cấu trúc (structured output) trong tập đóng, ví dụ chỉ trả mã sách `book_id` mà code đưa vào (thiết kế K3 dòng 104-105, `llm.py:62-64`).

Số đo hiện chỉ có ở trang chủ. Một lần gọi LLM xếp lại tập ứng viên (candidate pool) làm NDCG@10 thấp hơn thứ tự cổ điển: hiệu -0.0625, khoảng tin cậy 95% (95% confidence interval) [-0.1051, -0.0151], n = 44, trong một lần chạy test dở dang (`eval_out/test-arms.json`, tính lại). Tăng trọng số `alpha` của tác tử `Verifier` cũng làm điểm giảm (Mục 10.2).

Vì vậy trang chủ xếp theo thứ tự gộp cổ điển, còn LLM chỉ dựng hồ sơ độc giả (reader profile) và viết lý do cho từng cuốn (`config.py:8`). RAG có tác tử (agentic RAG), tức sinh có tăng cường truy xuất (Retrieval-Augmented Generation, RAG) có thêm bước quyết định, được kỳ vọng giúp ở tab tìm kiếm, nơi duy nhất có câu yêu cầu (request). Phép so sánh ở đó chưa chạy, nên báo cáo không kết luận hướng nào tốt hơn.

## 2. Bài toán và phạm vi

Bài toán là gợi ý 10 cuốn sách cho một độc giả từ lịch sử chấm điểm, và ở tab tìm kiếm, từ thêm một câu yêu cầu tiếng Việt. Dữ liệu là bộ Goodbooks với 10,000 cuốn sách, 53,424 độc giả và 5,976,479 lượt chấm, đếm trên `bookrec.db`. Lượt chấm không có dấu thời gian (`docs/chancery/2026-12-03-agentic-rag/spec.md:51`). Bảng 2.1 liệt kê bốn phần của ứng dụng.

*Bảng 2.1. Bốn phần của ứng dụng. Nguồn: `repo/backend/README.md:7-12`, `flow.py:452`.*

| phần | tên trong code | LLM làm gì | code làm gì |
|---|---|---|---|
| Luồng 1, theo sở thích | `s1` | `Profiler` dựng hồ sơ. `Verifier` cho phán quyết (verdict) và lý do từng cuốn | Lấy tập ứng viên, chấm điểm, kiểm tra cuối |
| Luồng 2, sách mới trên web | `s2` | `WebScout` tìm sách trên web. `Verifier` chấm thẻ sách web | Kiểm từng cuốn với nguồn tìm kiếm, xếp, hiện kết quả |
| Luồng 3, ML cổ điển | `s3` | Không gọi LLM | Chạy năm công cụ cổ điển, gộp, giải thích bằng TF-IDF |
| Tab tìm kiếm | `search` | `Planner` lập kế hoạch truy xuất (retrieval plan). `Verifier` chấm theo ý định | Chạy kế hoạch, gộp, chấm điểm, bỏ sách vi phạm `avoid` |

Luồng 3 dùng đúng tập ứng viên của luồng 1 (`flow.py:90-125`). Mô hình của nhóm bạn trong `ml_module/` là mốc so sánh thứ hai, thử như nguồn thứ sáu bên cạnh danh sách gộp (`evalml.py:88-129`). LLM là OpenAI `gpt-5.4-mini` qua Responses API (`llm.py:11`). Đây là demo môn học, nên báo cáo giải thích cơ chế, không bàn về quy mô sản phẩm.

## 3. Cơ sở lý thuyết và nghiên cứu liên quan

### 3.1 Định nghĩa

RAG truy xuất tài liệu rồi đưa cho LLM sinh câu trả lời trong một lượt. RAG có tác tử thêm ba loại bước quyết định: lập kế hoạch truy xuất, chấm kết quả truy xuất, và truy xuất lại khi kết quả yếu (`docs/chancery/2026-12-03-agentic-rag/spec.md:30-32`).

Khảo sát của Singh và cộng sự [1] có hai lớp liên quan: bộ định tuyến một tác tử, và nhiều nguồn truy xuất dưới một bộ điều phối (`docs/research/H5-agentic-rag-patterns.md:12-13`). K3 thuộc hai lớp này: `Planner` chọn nguồn, bảy công cụ cổ điển là nguồn, code là bộ điều phối (`docs/chancery/2026-12-03-agentic-rag/spec.md:101`).

### 3.2 Bằng chứng đã công bố

Bằng chứng lấy từ ghi chú nghiên cứu `docs/research/H4` đến `H6`. Dự án không tái hiện bài báo nào.

- **ARAG [2] chỉ thắng mốc yếu.** Trên Amazon Clothing, ARAG đạt NDCG@5 là 0.43937, so với 0.30915 của cách xếp theo độ mới. Bỏ tác tử kiểm tra suy diễn ngôn ngữ (NLI) làm NDCG@5 giảm 0.0545, 0.0325 và 0.0154 trên ba miền. Bài không có mốc lọc cộng tác (`H6-agentic-rag-recsys.md:22`, `:27`, `:42`).
- **Tác tử giải thích của MATRAG [3] không thêm độ chính xác.** HR@10 trên Amazon Electronics là 0.521, bỏ tác tử giải thích còn 0.519, một tác tử duy nhất đạt 0.448. Hệ cần 6 lần gọi LLM và 5.3 giây mỗi yêu cầu (`H6-agentic-rag-recsys.md:59`, `:74`, `:77`).
- **Thêm tác tử không chắc có lợi.** Cùng ngân sách suy luận, một tác tử đứng trước nhiều tác tử ở 7 trên 8 dòng với 1,000 token [4]. Một đội ba tác tử chỉ hơn một tác tử +0.015 với p = 0.80, trong khi tốn 1.79 lần số lần gọi [5] (`H5-agentic-rag-patterns.md:173`, `:210`).
- **LLM chấm độ liên quan kém bộ chấm đã huấn luyện.** Trong CRAG [6], bộ chấm T5 đạt 84.3%, ChatGPT dùng lời nhắc (prompt) đạt từ 58.0% đến 64.7% (`H5-agentic-rag-patterns.md:62`).
- **Mốc cổ điển chỉnh tốt có thể thắng LLM.** Trên Beauty, SASRec với hàm mất mát CE đạt NDCG@5 là 0.0510, LlamaRec đạt 0.0405 [7] (`H4-eval-cost.md:56`, `:61`).
- **Rò rỉ nhãn làm điểm phồng lên.** Bỏ gợi ý nhãn khỏi lời nhắc làm NDCG@3 giảm từ 0.0729 xuống 0.0377 [8] (`H4-eval-cost.md:192`).
- **Tập ứng viên đóng làm đánh giá lạc quan.** Theo tóm tắt bài báo, đánh giá bộ xếp lại trên tập ứng viên đóng thổi phồng NDCG@10 từ 92 đến 95% [9] (`H6-agentic-rag-recsys.md:125-127`).

Bảng 3.1 nối từng bằng chứng với thiết kế.

*Bảng 3.1. Ảnh hưởng của bằng chứng đến thiết kế. Nguồn: các ghi chú nêu ở trên.*

| nghiên cứu | ảnh hưởng đến thiết kế |
|---|---|
| ARAG | Mỗi bước LLM phải thắng biến thể không có nó, và mốc gốc là danh sách gộp cổ điển đã chỉnh |
| MATRAG | Không có tác tử giải thích riêng. Lý do lấy từ phán quyết của `Verifier` |
| Một và nhiều tác tử | Ít tác tử, mỗi tác tử ít lần gọi |
| CRAG | Không dùng LLM làm giám khảo khi đánh giá |
| SASRec và LlamaRec | Chỉnh trọng số gộp trên validation trước khi so |
| Rò rỉ nhãn | Kiểm rò rỉ trên vết chạy (trace) của các lần chạy, Mục 9.3 |
| Tập ứng viên đóng | Báo cáo trần truy xuất, Mục 10.1 |

Thiết kế K3 rút ra ba kết luận (dòng 68-72). Mọi mẫu có phép thử loại bỏ thành phần (ablation) đã kiểm chứng đều để code điều khiển luồng. Ba vai trò có bằng chứng là tạo hồ sơ, thẩm định từng ứng viên, và phản biện rồi sửa. Các mức tăng được công bố đều đo trên mốc yếu.

## 4. Kiến trúc K3: code điều khiển, LLM làm tác tử có kiểu

### 4.1 Lựa chọn kiến trúc

Nhóm so sánh ba kiến trúc (thiết kế K3 dòng 78-98). K1 để một LLM điều phối chọn bước, bị loại vì khó kiểm soát và không có phép thử loại bỏ thành phần nào ủng hộ. K2 là đường ống cố định một lượt, bị loại vì thiếu cạnh phản hồi. K3 là một máy trạng thái (state machine) bằng code, bằng K2 cộng `Planner` và `Critic` với một vòng sửa.

Vì `Critic` chưa xây, hệ đang chạy khác K2 ở `Planner` và ở việc code chấm điểm thay cho LLM xếp hạng.

Năm nguyên tắc thiết kế (thiết kế K3 dòng 104-108):

1. Code chọn bước kế tiếp, LLM không bao giờ chọn bước.
2. LLM chỉ trả `book_id` thuộc tập ứng viên do code đưa vào.
3. Tập ứng viên nằm trong trạng thái lần chạy `RunState`. Danh sách 100 cuốn của công cụ ở lại trong code, chỉ 30 thẻ được gửi cho `Verifier`.
4. Mỗi tác tử có một cờ bật tắt. Trong code, chỉ `Profiler`, `Planner` và `Verifier` có cờ (`schemas.py:90-95`).
5. Mỗi bước ghi một dòng vết chạy.

### 4.2 Các tác tử

Bốn tác tử đã được xây, mỗi tác tử một hàm có kiểu (`profiler.py:49-52`, `planner.py:34-37`, `verifier.py:43-57`, `webscout.py:66-111`). `Critic` chưa xây: không có `critic.py`, và không code nào của luồng đọc cờ `use_critic` hay `use_revision` (`flow.py:25-31`, `schemas.py:94-95`). Bảng 4.1 tóm tắt các tác tử.

*Bảng 4.1. Các tác tử. Nguồn: thiết kế K3 dòng 112-118, đối chiếu với code.*

| tác tử | vai trò | chạy khi | đầu vào | đầu ra |
|---|---|---|---|---|
| `Profiler` | Dựng hồ sơ có dẫn chứng | Luồng 1, khi hồ sơ cũ | Sách điểm cao, sách điểm thấp, phản hồi gần nhất, hồ sơ cũ | `ReaderProfile` |
| `Planner` | Lập kế hoạch truy xuất | Tab tìm kiếm | Câu yêu cầu, hồ sơ, tên công cụ, thể loại hợp lệ | `Plan` |
| `Verifier` | Phán quyết từng ứng viên | Luồng 1, luồng 2, tìm kiếm | Hồ sơ, ý định hoặc rỗng, thẻ sách đã xáo trộn | Một `Verdict` mỗi thẻ |
| `WebScout` | Tìm sách ngoài danh mục bằng công cụ `web_search` | Luồng 2 | Ba khía cạnh sở thích (facet) mạnh nhất, ngày hôm nay | Danh sách `WebFind` |
| `Critic` | Phản biện danh sách | Thiết kế, chưa xây | Không áp dụng | Không áp dụng |

Các mô hình cổ điển là công cụ do code gọi, không phải tác tử. Có bảy công cụ: `user_cf`, `item_cf`, `svd`, `tfidf_query`, `tfidf_anchor`, `tag_filter` và `popularity` (`ml.py:286-287`). `tfidf_query` và `tag_filter` đọc câu yêu cầu, năm công cụ còn lại đọc lịch sử (`planner.py:10`).

Hàm gọi chung `llm.call` phục vụ `Profiler`, `Planner`, `Verifier` và lần gọi thứ hai của `WebScout`. Nó phân tích đầu ra theo lược đồ Pydantic, thử lại một lần khi lỗi mạng hoặc lỗi máy chủ, đặt giới hạn thời gian, và không ném lỗi ra ngoài (`llm.py:48-84`). Lần gọi tìm kiếm của `WebScout` gọi API trực tiếp, không lược đồ và không thử lại (`webscout.py:79-85`).

Tập đóng ngăn sách bịa: lược đồ của `Verifier` chỉ nhận `book_id` của các thẻ đã đưa vào, và code còn bỏ mã lạ hay trùng (`schemas.py:120-123`, `verifier.py:46`).

### 4.3 Tập ứng viên và điểm cuối

Tập ứng viên dùng gộp thứ hạng nghịch đảo (Reciprocal Rank Fusion, RRF) có trọng số (`rank.py:7-33`). Mỗi công cụ trả 100 cuốn. Một cuốn ở hạng r của công cụ có trọng số w nhận thêm w / (k + r) điểm, với k = 60. Trọng số là `user_cf` 1.0, `item_cf` 2.0, `svd` 1.0, `tfidf_anchor` 1.0 và `popularity` 0.5, đã chỉnh trên validation (`config.py:4-7`).

Code bỏ sách đã chấm và sách bị chặn, giữ tối đa 2 cuốn mỗi tác giả đầu tiên, rồi giữ 30 cuốn. Trang chủ hiện 10 cuốn đầu (`rank.py:4`, `config.py:2-3`).

Điểm cuối là `final = (1 - alpha) * rrf_norm + alpha * fit` (`score.py:8-24`), với `rrf_norm` là điểm gộp chia cho điểm cao nhất trong tập ứng viên. `fit` lấy từ phán quyết: `strong` 1.0, `ok` 0.6, `weak` 0.3, `contradict` 0.0 (`score.py:5`). `alpha` là 0.0 ở trang chủ và 0.5 ở tab tìm kiếm (`config.py:8-9`). Hình 1 cho thấy các khối này trong toàn hệ.

![Hình 1. Sơ đồ tổng thể](hld-1-tong-the.png)

*Hình 1. Sơ đồ tổng thể, từ `docs/chancery/2026-12-03-agentic-rag/hld-1-tong-the.png`. Khối màu cam "Ưu tiên thể loại", có nhãn "MỚI", là phần của đề xuất K3-GF và không có trong code của ứng dụng. Các khối còn lại là ứng dụng đang chạy.*

Bảng 4.2 so K3 với RAG truyền thống, đánh dấu hai chỗ dựa vào `Critic` là chưa xây.

*Bảng 4.2. K3 so với RAG truyền thống. Nguồn: thiết kế K3 dòng 372-381, đối chiếu với code.*

| khía cạnh | RAG truyền thống | K3 hôm nay |
|---|---|---|
| Truy xuất | Một lần, một nguồn | Một lần, nhiều nguồn. Truy xuất lần hai theo `Critic`: chưa xây |
| Vai trò của LLM | Đọc ngữ cảnh rồi viết danh sách | Dựng hồ sơ, lập kế hoạch, phán quyết từng cuốn. Không viết danh sách |
| Xếp hạng | Thứ tự do LLM sinh ra | Code tính điểm từ điểm gộp và `fit`, theo `alpha` |
| Luồng điều khiển | Đường thẳng | Đường thẳng. Cạnh quay lui qua `Critic`: chưa xây |

## 5. Luồng 1: gợi ý theo sở thích

Luồng 1 chạy S0, S1, S2, S3, S4, S5, S8 và S9 theo thứ tự đó, như Hình 2 (`flow.py:26-27`, `flow.py:208-245`).

```text
[code] S0  nạp lượt chấm, sách bị chặn, hồ sơ đã lưu
[LLM]  S1  Profiler, chỉ khi hồ sơ đã cũ      lỗi: hồ sơ đơn giản do code dựng
[code] S2  kế hoạch mặc định: năm công cụ
[code] S3  chạy công cụ, gộp RRF, giữ 30 ứng viên
[LLM]  S4  Verifier trên 30 thẻ đã xáo trộn   lỗi: alpha = 0, "xếp hạng cổ điển"
[code] S5  chấm điểm cuối theo alpha
[code] S8  kiểm tra cuối, bù đủ 10 cuốn, kiểm lời giải thích
[code] S9  lưu kết quả theo phiên bản phản hồi
```

*Hình 2. Các bước của luồng 1. Dựa trên thiết kế K3 dòng 218-236, đã bỏ S6 và S7 của `Critic` vì chưa xây.*

**Hồ sơ.** `Profiler` nhận 10 cuốn được chấm cao nhất, 5 cuốn thấp nhất, tối đa 10 phản hồi gần nhất và hồ sơ cũ (`profiler.py:32-46`). Nó trả các khía cạnh sở thích, mỗi khía cạnh có cực "thích" hoặc "tránh" và `book_id` dẫn chứng, cùng sách neo và một tóm tắt tiếng Việt (`profiler.py:11-25`). Code bỏ mã không có trong lịch sử, rồi cắt còn 8 khía cạnh, 5 sách neo và 60 từ (`profiler.py:55-67`, `schemas.py:132-134`).

Hồ sơ được dựng lại khi chưa có, khi có phản hồi "không hợp với tôi", khi có từ 3 phản hồi mới, hoặc khi lịch sử đổi (`profiler.py:88-97`).

**Phán quyết.** S3 gộp năm công cụ thành 30 thẻ không chứa điểm độc giả đã chấm (`rank.py:36-44`, `schemas.py:82-87`). S4 xáo trộn thẻ bằng một hạt giống cố định, để thứ tự không lộ hạng gộp (`verifier.py:33-40`). `Verifier` trả cho mỗi thẻ một bậc `fit`, các khía cạnh khớp và một câu lý do (`verifier.py:13-24`).

**`Verifier` không đổi thứ hạng trang chủ.** Với `ALPHA = 0.0`, `fit` nhân với 0, nên thứ tự cuối bằng thứ tự gộp và `Verifier` chỉ cung cấp lý do (`config.py:8`, `score.py:18`). Lựa chọn này dựa trên kết quả ở Mục 10.2.

**Kiểm tra cuối.** S8 bỏ mã lạ, sách bị chặn và mã trùng, rồi bù đủ 10 cuốn theo thứ tự gộp. Lý do rỗng, hoặc trích khía cạnh không có trong hồ sơ, bị thay bằng lời giải thích TF-IDF (`score.py:27-46`, `flow.py:182-205`). Bước dự phòng (fallback) khi tác tử lỗi được ghi trong Hình 2 và Bảng 8.1.

**Phản hồi.** Khi độc giả chấm hoặc bấm "không hợp với tôi", code bỏ cuốn đó khỏi kết quả đã lưu, bù một cuốn dự trữ và chạy lại luồng 3, không gọi LLM (`flow.py:411-449`). Lần chạy luồng 1 kế tiếp chỉ dựng lại hồ sơ khi có phản hồi "không hợp với tôi" hoặc đã đủ 3 phản hồi mới, đúng quy tắc ở trên (`profiler.py:88-97`).

## 6. Luồng 2: tìm sách mới trên web

Luồng 2 cho thấy một tác tử dùng công cụ ngoài dưới sự kiểm soát của code. Hình 3 vẽ các bước W0 đến W5 (`flow.py:30-31`, `flow.py:332-405`).

```text
[code] W0  nạp hồ sơ đã lưu                   lỗi: hồ sơ đơn giản do code dựng
[LLM]  W1  WebScout với web_search            lỗi: "kết quả lưu sẵn"
       W1.1, W1.2, ...  một bước con cho mỗi lần tìm kiếm
[code] W2  lọc: https, nguồn có trong kết quả tìm kiếm, năm đủ mới,
           không trùng, không có trong danh mục, đúng khía cạnh sở thích
[LLM]  W3  Verifier trên thẻ sách web         lỗi: "chưa kiểm tra độ hợp"
[code] W4  bỏ "contradict", xếp theo fit, hiện tối đa 5 cuốn
[code] W5  lưu kết quả và vết chạy
```

*Hình 3. Các bước của luồng 2. Dựa trên thiết kế K3 dòng 252-262, cập nhật theo code.*

**`WebScout`.** Đầu vào chỉ là 3 khía cạnh sở thích "thích" có nhiều dẫn chứng nhất và ngày hôm nay (`webscout.py:43-51`). Lần gọi đầu dùng `web_search` với tối đa 4 lần tìm kiếm, và viết tối đa 6 cuốn dưới dạng văn bản kèm đường dẫn nguồn. Lần gọi thứ hai đổi văn bản đó thành đầu ra có cấu trúc, với lời nhắc cấm thêm sách hay bịa đường dẫn (`webscout.py:79-82`, `webscout.py:103-104`).

**Bộ lọc W2 bằng code.** W2 áp các điều kiện trong Hình 3, với độ mới theo cấu hình 24 tháng và ngưỡng giống tên 0.9 cộng họ tác giả để nhận ra sách đã có trong danh mục (`webscout.py:118-147`). Đường dẫn phải nằm trong các nguồn mà công cụ tìm kiếm thực sự trả về, nên mọi đường dẫn do LLM tự viết bị loại. Điều kiện về năm so năm chứ không so ngày, nên một số sách cũ hơn 24 tháng vẫn qua (`webscout.py:133-134`).

**An toàn.** W3 và W4 chạy như Hình 3 (`flow.py:369-395`). Lời nhắc yêu cầu coi nội dung web là dữ liệu, và đoạn trích bị cắt còn 300 ký tự (`webscout.py:35`, `webscout.py:144`).

Luồng 2 gợi ý sách ngoài danh mục, nên lượt chấm có sẵn không chấm được độ chính xác của nó (`docs/chancery/2026-12-13-ml-vs-rag-eval/spec.md:157`). Số đo duy nhất là bốn lần chạy ở Bảng 10.4.

## 7. Tab tìm kiếm: agentic RAG và đề xuất K3-GF

Mục 7.1 đến 7.3 mô tả ứng dụng hôm nay. Mục 7.4 mô tả đề xuất K3-GF.

### 7.1 Các bước và kế hoạch truy xuất

Tab tìm kiếm chạy Q0, Q1, Q2, Q3, Q4 và Q7 (`flow.py:29`, `flow.py:274-329`). Ở Q0, câu yêu cầu dài từ 1 đến 500 ký tự và code nạp hồ sơ đã lưu, không gọi `Profiler` (`flow.py:248-253`, `flow.py:288`).

Ở Q1, `Planner` nhận câu yêu cầu, hồ sơ, tên 7 công cụ và 200 thể loại phổ biến nhất (`planner.py:12-31`, `flow.py:291-309`). Nó trả `must`, `should`, `avoid`, trọng số hồ sơ `profile_weight`, tối đa 5 lời gọi nguồn và danh sách giả định (`schemas.py:23-36`). Từ khoá là tiếng Anh vì danh mục là tiếng Anh. `Planner` không hỏi lại độc giả mà ghi điều nó đoán vào `assumptions` (`planner.py:20-23`).

Code kiểm kế hoạch: cắt còn 5 nguồn, kẹp `profile_weight` trong khoảng từ 0 đến 1, bỏ thể loại không hợp lệ và nguồn rỗng. Nếu không còn nguồn nào, code dùng kế hoạch dựng sẵn (`planner.py:40-54`, `schemas.py:137-140`).

### 7.2 Truy xuất, phán quyết và chấm điểm

Ở Q2, code chạy từng lời gọi nguồn rồi gộp bằng RRF. Công cụ đọc câu yêu cầu nhận trọng số nhân với `1 - profile_weight`, công cụ đọc lịch sử nhận trọng số nhân với `profile_weight`, nên `Planner` quyết định câu yêu cầu hay hồ sơ nặng hơn (`flow.py:262-271`, `planner.py:57-60`).

Ở Q3, `Verifier` nhận thêm ý định. Code chỉ giữ một mục vi phạm `violated` khi nó trùng nguyên văn một mục `must` hoặc `avoid` (`verifier.py:50-55`). Một cuốn có `fit` là `contradict` và có mục vi phạm bị bỏ hẳn (`score.py:15`, `flow.py:192`).

Ở Q4, code chấm điểm với `SEARCH_ALPHA = 0.5`, một giá trị chưa từng được chỉnh (`config.py:9`). Code bỏ cuốn có thể loại hoặc thẻ trùng một mục `avoid`, rồi bù đủ 10 cuốn (`flow.py:256-259`, `flow.py:317-322`). Code không tự kiểm `must`: một cuốn vi phạm `must` chỉ bị bỏ khi phán quyết của `Verifier` ghi như vậy.

Theo Mục 3.1, tab tìm kiếm có hai trong ba loại bước quyết định: lập kế hoạch truy xuất trên nhiều nguồn, và chấm từng kết quả. Tab không truy xuất lại, vì bảng bước không có cạnh quay lui (`flow.py:29`, `docs/chancery/2026-12-03-agentic-rag/spec.md:88-101`).

### 7.3 Ví dụ từ một lần chạy thật

Bảng 7.1 lấy từ một lần chạy tìm kiếm có trạng thái `ok`, với câu "Bây giờ tôi muốn tìm các sách về khoa học đặc biệt là về Machine learning".

*Bảng 7.1. Kế hoạch truy xuất và kết quả của một lần chạy thật. Nguồn: bảng `runs` và các bước Q1, Q7 trong `run_steps` của `bookrec.db`.*

| trường | giá trị |
|---|---|
| `must` | "sách về khoa học", "ưu tiên machine learning" |
| `should` | "thiên về nonfiction", "liên quan công nghệ hoặc dữ liệu", "nếu có thì gần với AI" |
| `avoid` | "fantasy, phép thuật", "truyện lãng mạn", "không khí u tối hoặc triết lý nặng" |
| nguồn theo câu | `tfidf_query`: machine, learning, science, technology, data, ai. `tag_filter`: Nonfiction, Science, Technology |
| nguồn theo lịch sử | `svd`, `item_cf`, `popularity` |
| một giả định | "Hồ sơ sở thích fantasy chỉ được dùng nhẹ để tránh đề xuất quá xa chủ đề, không dùng làm tiêu chí chính." |
| ba cuốn đầu | *Dataclysm: Who We Are (When We Think No One's Looking)*, *In the Plex: How Google Thinks, Works, and Shapes Our Lives*, *Elon Musk: Tesla, SpaceX, and the Quest for a Fantastic Future* |

`Planner` viết từ khoá tiếng Anh và đưa fantasy của hồ sơ vào `avoid`. Đây là ví dụ, không phải bằng chứng về chất lượng.

### 7.4 Đề xuất K3-GF

K3-GF là đề xuất chưa được duyệt và không có code trong ứng dụng: trong `repo/backend/bookrec/` không có cờ `use_ctx_first` (`docs/chancery/2026-12-03-agentic-rag/spec.md:3`). Luật đề xuất là ưu tiên thể loại: một phép sắp xếp ổn định đưa các cuốn mang thể loại của kế hoạch lên trước, giữ nguyên thứ tự trong mỗi nhóm. Luật áp trước khi cắt còn 30 ứng viên và áp lại sau khi chấm điểm, không thêm tác tử hay bước (cùng tài liệu, dòng 38, 133 và 137-143).

Hôm nay luật chỉ nằm trong bộ đánh giá, áp cho mọi nhánh thí nghiệm (arm) tìm kiếm có đọc câu yêu cầu (`evalsearch.py:59-64`, `evalllm.py:282-289`). Đáp án của bộ câu chỉ gồm sách thuộc thể loại được hỏi, nên mọi luật ưu tiên thể loại thắng một phần do định nghĩa, và mức tăng đó không được tính là bằng chứng cho LLM (`docs/chancery/2026-12-03-agentic-rag/spec.md:83`, `:309`). Hình 4 vẽ tab tìm kiếm cùng các khối đề xuất.

![Hình 4. Tab tìm kiếm](hld-2-tim-kiem.png)

*Hình 4. Tab tìm kiếm, từ `docs/chancery/2026-12-03-agentic-rag/hld-2-tim-kiem.png`. Phần đề xuất K3-GF, chưa có trong ứng dụng: khối cam "Ưu tiên thể loại", khối viền đứt "Q1b Planner lần 2", dòng "ưu tiên thể loại lần nữa" trong khối cam Q4, và chữ "chưa cắt" trong khối "Gộp RRF". Phần còn lại của Q4, gồm chấm điểm, bỏ sách vi phạm `avoid` và bù đủ 10 cuốn, đang chạy, cũng như mọi khối khác.*

## 8. Truy vết, dự phòng và an toàn

**Vết chạy.** Vết chạy nằm trong ba bảng `runs`, `run_steps` và `run_events`. Mỗi bước lưu tác tử, phiên bản lời nhắc, đầu vào, đầu ra, trạng thái, thời gian, token và lỗi (`db.py:291-310`). Mỗi lần chạy ghi 5 loại sự kiện vào `run_events` (`repo/backend/README.md:117-129`). Mỗi bước có đúng một sự kiện bắt đầu và một sự kiện kết thúc, và màn hình Agent Workflow dựng sơ đồ từ các sự kiện này (`db.py:250-315`, `repo/workflow-ui/src/reduce.ts:27-55`). Code kiểm thứ tự bước với một bảng cạnh cho phép (`flow.py:25-47`).

**Chạy lại và phát lại.** Một bước đã lưu của `Profiler`, `Planner` hoặc `Verifier` chạy lại được từ đầu vào đã lưu rồi so với đầu ra đã lưu (`flow.py:455-480`). Với `DEMO_REPLAY=1`, ứng dụng phát lại các lần chạy đã lưu và không tạo client OpenAI nào (`llm.py:41-45`, `flow.py:483-502`).

**Ngân sách thời gian.** Mặc định, mỗi lần gọi qua hàm chung có giới hạn 12 giây và thử lại 1 lần khi lỗi mạng hoặc lỗi máy chủ (`config.py:10`, `llm.py:55`, `llm.py:78-79`). Cả hai lần gọi của `WebScout` dùng giới hạn 25 giây, và lần gọi tìm kiếm web không được thử lại (`config.py:12`, `webscout.py:66`, `webscout.py:103-104`). Ngân sách luồng là `s1` 30 giây, `search` 30 giây, `s2` 40 giây, `s3` 30 giây, và mỗi lần gọi nhận giá trị nhỏ hơn giữa giới hạn của nó và thời gian còn lại (`config.py:11-12`, `llm.py:56-59`).

**An toàn và cờ.** Mỗi lời nhắc yêu cầu coi câu yêu cầu, thẻ sách hoặc trang web là dữ liệu, không phải chỉ dẫn (`planner.py:24`, `verifier.py:23-24`, `webscout.py:35`). Ba tác tử có cờ, dùng cho cả phép thử loại bỏ thành phần lẫn nút bật tắt trên giao diện (`schemas.py:90-95`, `evalllm.py:19-23`). Bảng 8.1 liệt kê bước dự phòng khi từng tác tử lỗi.

*Bảng 8.1. Bước dự phòng. Nguồn: thiết kế K3 dòng 344-351, đối chiếu với `flow.py:134-179`, `flow.py:304-308`, `flow.py:350-382`.*

| tác tử lỗi | hành vi thay thế | độc giả thấy |
|---|---|---|
| `Profiler` | Hồ sơ dựng bằng code từ thể loại | "hồ sơ đơn giản" |
| `Planner` | `tfidf_query` trên câu gốc cộng năm công cụ mặc định, `profile_weight` 0.3 | "không phân tích được yêu cầu" |
| `Verifier`, luồng 1 và tìm kiếm | `alpha` bằng 0, lời giải thích cổ điển | "xếp hạng cổ điển" |
| `Verifier`, luồng 2 | Giữ các cuốn đã qua W2, không có `fit` | "chưa kiểm tra độ hợp" |
| `WebScout` | Kết quả đã lưu của lần trước, nếu có | "kết quả lưu sẵn" hoặc "chưa tìm được sách mới trên web" |

## 9. Phương pháp đánh giá

### 9.1 Dữ liệu, chỉ số và luật giữ bước LLM

`eval.db` giữ lại 20% lượt chấm của mỗi độc giả được lấy mẫu, làm tập giữ lại (held-out set). Một cuốn giữ lại được chấm 4 hoặc 5 sao là đáp án đúng (`evalh.py:19-73`). Có ba nhóm: validation 300, test 700 và cold 300 độc giả, nhóm cold chỉ giữ 5 lượt chấm (`evalh.py:12`, `evalh.py:41`). Trên test, 699 độc giả có ít nhất một đáp án đúng (`eval_out/ml-test.json`).

NDCG@10 là chỉ số chính: sách đúng nằm càng cao trong 10 cuốn đầu thì điểm càng lớn, tối đa là 1. Kèm theo là Recall@10, HitRate@10, chỉ số ngoài độ chính xác và chi phí (`evalh.py:91-127`, `evalllm.py:544-572`). Hai nhánh thí nghiệm được so bằng bootstrap ghép cặp (paired bootstrap): lấy mẫu lại độc giả có hoàn lại 1,000 lần và báo khoảng tin cậy 95% của hiệu (`evalh.py:129-133`).

Một bước LLM chỉ được bật mặc định khi NDCG@10 tăng so với biến thể không có nó và khoảng tin cậy 95% không chứa 0 (thiết kế K3 dòng 440-443, `evalllm.py:276-278`). `Profiler` và `Verifier` chưa qua luật này nhưng vẫn bật để cung cấp hồ sơ và lý do. Tác động của `Verifier` lên thứ hạng thì đang tắt, vì `ALPHA` bằng 0.

### 9.2 Các nhánh thí nghiệm

Bảng 9.1 liệt kê các nhánh thí nghiệm. A4 và A5 hiện chạy giống A3, vì cờ `Critic` không có tác dụng (`docs/chancery/2026-12-13-ml-vs-rag-eval/spec.md:51`, `:90`). X3, X4 và X5 dùng chung kế hoạch của `Planner`, nên chỉ khác nhau ở cách xếp.

*Bảng 9.1. Các nhánh thí nghiệm. Nguồn: `evalllm.py:19-31`, `evalllm.py:140-178`, `docs/chancery/2026-12-13-ml-vs-rag-eval/spec.md:84-96`.*

| nhánh | mô tả | số bước LLM | đo điều gì |
|---|---|---|---|
| A0 | 10 cuốn đầu của danh sách gộp | 0 | Mốc ML cổ điển |
| M1 | A0 cộng ItemCF của `ml_module` | 0 | Mốc ML mạnh hơn |
| A1 | Một lần gọi LLM xếp lại 30 ứng viên, còn gọi là B6 | 1 | RAG một lượt |
| A2 | Luồng 1, `Verifier`, hồ sơ do code dựng | 1 | `Verifier` |
| A3 | A2 cộng `Profiler` | Tối đa 2 | `Profiler` |
| A4, A5 | Như A3 | Tối đa 2 | Luồng 1 hôm nay |
| X0 | Danh sách gộp, bỏ qua câu | 0 | Mốc không đọc câu |
| X2 | Ưu tiên thể loại đúng biết trước | 0 | Trần, không thuộc phía nào |
| XD | Khớp chuỗi tên thể loại, rồi ưu tiên thể loại | 0 | Mốc đọc câu không cần LLM |
| X4 | Tìm kiếm với `Planner`, không `Verifier` | 1 | `Planner` |
| X3 | Kế hoạch của X4, rồi một lần gọi xếp theo câu | 2 | RAG một lượt có kế hoạch |
| X5 | X4 cộng `Verifier` | 2 | `Verifier` khi có ý định |

### 9.3 Bộ câu yêu cầu, kiểm rò rỉ và khoá test

Mỗi độc giả có một câu yêu cầu, dựng từ thể loại của một cuốn giữ lại được chấm cao. Một nửa là câu mẫu chứa tên thể loại, nửa còn lại là cách nói tiếng Việt tự nhiên, và câu chứa tên sách giữ lại bị từ chối (`evalsearch.py:15-16`, `evalsearch.py:77-117`). Danh mục có 556 thể loại, 125 thể loại có ít nhất 50 sách, và còn 119 thể loại hợp lệ sau khi bỏ 6 nhãn chung như Fiction (`bookrec.db`, `evalsearch.py:15`).

Lệnh kiểm rò rỉ đọc vết chạy và kiểm: không mã sách giữ lại nào trong đầu vào của `Profiler` hay `Planner`, thẻ của `Verifier` không chứa điểm chấm, lời giải thích chỉ trích khía cạnh có dẫn chứng trong lịch sử huấn luyện, và không hồ sơ nào dựng từ lịch sử khác (`evalllm.py:419-506`).

Mọi lựa chọn làm trên validation, và luật kết luận được cố định trước, xem Mục 11 (`docs/chancery/2026-12-13-ml-vs-rag-eval/spec.md:129-136`). Trước test, nhánh thí nghiệm và `alpha` được ghi vào một file chỉ ghi một lần, và lần chạy test thứ hai bị từ chối (`evalllm.py:308-344`). Nhóm không dùng người chấm tay và không dùng LLM làm giám khảo (`docs/chancery/2026-12-13-ml-vs-rag-eval/spec.md:25`).

## 10. Kết quả đã đo

### 10.1 Mốc ML cổ điển

B5 là danh sách gộp với trọng số 1.0 cho mọi công cụ. B5t dùng trọng số đã chỉnh, và A0 bằng B5t (`evalh.py:180`, `rank.py:14`). Bảng 10.1 so B5 với công cụ đơn tốt nhất theo độ dài lịch sử.

*Bảng 10.1. NDCG@10 trên validation, n = 100 mỗi nhóm. Nguồn: `eval_out/validation.json`, khoá `groups.<nhóm>`.*

| nhóm | B5 | công cụ đơn tốt nhất | B5 trừ công cụ tốt nhất | khoảng tin cậy 95% | Recall@30 của tập ứng viên B5t |
|---|---|---|---|---|---|
| dài | 0.2360 | `svd@100`, 0.1883 | +0.0477 | [+0.0210, +0.0754] | 0.2319 |
| trung bình | 0.2177 | `svd@200`, 0.1620 | +0.0557 | [+0.0270, +0.0850] | 0.2571 |
| ngắn | 0.2099 | `item_cf`, 0.1902 | +0.0197 | [-0.0093, +0.0481] | 0.2691 |

Danh sách gộp thắng ở nhóm dài và trung bình, chưa thắng ở nhóm ngắn. Cột cuối cho thấy tập ứng viên 30 cuốn chỉ chứa nhiều nhất khoảng một phần tư số đáp án đúng, nên việc xếp lại có trần thấp.

Cổng kiểm tra `ml_module` thêm từng mô hình làm nguồn thứ sáu bên cạnh B5t. Chỉ 1 trong 6 mô hình qua cổng là ItemCF. UserCF, CBF, BiasedMF, XGBoost và NCF không qua. Trên validation, n = 300, B5t đạt 0.2302 và ItemCF thêm +0.0195, khoảng tin cậy 95% [+0.0123, +0.0270]. Trên test, n = 699, B5t đạt 0.2552 và ItemCF thêm +0.0238, khoảng tin cậy 95% [+0.0187, +0.0289] (`eval_out/ml-validation.json`, `eval_out/ml-test.json`).

### 10.2 Tác tử trên trang chủ

Bảng `runs` của `eval.db` lưu các lần chạy LLM thật ngày 2026-11-15: 165 lần chạy `s1`, gồm 157 lần `ok` và 8 lần có bước dự phòng, và 55 lần chạy `b6`, gồm 54 lần `ok` và 1 lần chưa xong, với 274 lần gọi LLM, 1,046,453 token vào và 323,256 token ra. Bảng 10.2 cho kết quả.

*Bảng 10.2. NDCG@10 ở trang chủ. Nguồn: tính lại từ `eval_out/test-arms.json` và `eval_out/validation-arms.json`, đáp án từ bảng `heldout` của `eval.db`, công thức của `evalh.py:95-97` và `evalh.py:129-133`.*

| so sánh | tập | trung bình, n | hiệu, n | khoảng tin cậy 95% | đọc thế nào |
|---|---|---|---|---|---|
| A1 trừ A0 | test, chạy dở dang, `alpha` 0.0 | A0 0.2201, n = 45. A1 0.1609, n = 44 | -0.0625, n = 44 | [-0.1051, -0.0151] | LLM xếp lại thua |
| A1 trừ A0 | validation, `alpha` 0.5 | A0 0.1406, n = 10. A1 0.1528, n = 10 | +0.0122, n = 10 | [-0.1044, +0.1095] | Chưa kết luận được |
| A2 trừ A0 | validation, `alpha` 0.5 | A2 0.1458, n = 20 | +0.0047, n = 10 | [-0.0617, +0.0653] | Chưa kết luận được |
| A3 trừ A2 | validation, `alpha` 0.5 | A3 0.1607, n = 20 | +0.0150, n = 20 | [-0.0139, +0.0469] | Chưa kết luận được |

Lần chạy test dừng sớm ở 44 độc giả, nên dòng đầu là kết quả của một lần chạy dở dang, không phải kết quả test đầy đủ (`eval_out/test-arms.json`, khoá `_meta`). Ba dòng validation có khoảng tin cậy 95% chứa 0, với từ 10 đến 20 độc giả.

**Thêm trọng số cho `Verifier` làm điểm giảm.** Trên validation, n = 60, NDCG@10 là 0.197 ở `alpha` 0 và 0.158 ở `alpha` 1. Nguồn duy nhất của 0.158 là thông điệp commit `3dc2aff`, cùng chú thích ở `config.py:8`.

Tính lại độc lập từ các bước S3 và S4 trong `run_steps` của `eval.db` cho 0.197 ở `alpha` 0 và từ 0.156 đến 0.162 ở `alpha` 1, tuỳ lần chạy nào của mỗi độc giả được dùng. Phép tính lại xác nhận giá trị đầu và chiều giảm, chưa xác nhận đúng giá trị cuối.

**Lời giải thích hợp lệ.** Trên 20 độc giả validation, tỉ lệ này của A3 là 1.0 cho cả 20 độc giả, của A2 là 1.0 cho 19 độc giả và 0.9 cho một độc giả (`eval_out/validation-arms.json`, khoá `_explained`).

### 10.3 Chi phí và độ trễ

Bảng 10.3 cho token và thời gian theo tác tử.

*Bảng 10.3. Token và thời gian theo tác tử, chỉ bước có trạng thái `ok`. Nguồn: bảng `run_steps` của `eval.db` cho ba dòng đầu, của `bookrec.db` cho hai dòng cuối.*

| tác tử | số bước n | token vào trung bình | token ra trung bình | giây trung bình |
|---|---|---|---|---|
| `Verifier`, `verifier-v2`, 30 thẻ | 119 | 4,051 | 1,778 | 8.8, chậm nhất 11.05 |
| `Profiler` | 60 | 2,171 | 474 | 3.5 |
| Xếp lại một lượt B6 | 54 | 5,215 | 264 | 2.5 |
| `Planner` | 3 | 1,421 | 403 | 4.9 |
| `WebScout`, hai lần gọi API | 4 | 17,609 | 2,196 | 15.6 |

Số của `Planner` và `WebScout` đến từ mẫu rất nhỏ, nên chỉ cho biết cỡ độ lớn. Tính cả hai phiên bản lời nhắc, có 3 trên 160 lần gọi `Verifier` thật chạm giới hạn 12 giây (`eval.db`, bảng `run_steps`).

Cả lần chạy có trạng thái `ok` mất trung bình như sau (bảng `runs`). Trên `eval.db`, `s1` mất 11.0 giây khi bật `Profiler`, n = 117, chậm nhất 18.0 giây, và 8.1 giây khi tắt, n = 40. Trên `bookrec.db`, với mẫu nhỏ, `search` mất 12.9 giây, n = 3, `s2` mất 18.5 giây, n = 4, và `s1` mất 12.0 giây, n = 5.

`Verifier` chiếm phần lớn thời gian chạy của luồng 1: trung bình 8.8 trong 11.0 giây. Một vòng `Critic` cần thêm hai bước LLM, mỗi bước tối đa 12 giây, và không vừa ngân sách 30 giây sau lần chạy chậm nhất 18.0 giây.

### 10.4 Luồng 2

*Bảng 10.4. Bốn lần chạy thật của luồng 2 cho độc giả mẫu có mã 2043, theo thứ tự thời gian. Nguồn: các bước W1, W2 và W5 trong `run_steps` của `bookrec.db`.*

| lần chạy | lần tìm kiếm web | `WebScout` trả về | W2 giữ | số cuốn hiện ra |
|---|---|---|---|---|
| 1 | 2 | 6 | 6 | 5 |
| 2 | 1 | 6 | 5 | 5 |
| 3 | 1 | 5 | 5 | 5 |
| 4 | 2 | 4 | 4 | 4 |

Bảng 10.4 là mẫu rất nhỏ, một độc giả và bốn lần chạy. Nó chỉ cho thấy luồng chạy được từ đầu đến cuối và W2 có loại sách trong thực tế.

## 11. Kết quả so sánh ML và agentic RAG (Chờ eval Task 9)

> Chờ eval Task 9. Mục này chưa có số liệu. Phép so sánh chưa chạy vì chưa có khoá API OpenAI. Các bảng dưới đây chỉ là khung.

**Vì sao còn trống.** Task 9 là bước có trả phí, cần nhóm đồng ý và cần khoá API (`docs/chancery/2026-12-13-ml-vs-rag-eval/plan.md:307-313`). `eval-rag.db` chưa có lần chạy nào. File `eval_out/genre-phrasings.json` chưa tồn tại, và Task 9.3 cần nó (`plan.md:311`).

**Các cột của Bảng 11.1 và 11.2** theo báo cáo tự động (`evalllm.py:612-613`). Độ chính xác gồm NDCG@10, NDCG@10 trên mọi sách giữ lại, Recall@10, HitRate@10, và ở tab tìm kiếm thêm tỉ lệ `Planner` chọn đúng thể loại.

Ngoài độ chính xác gồm độ phủ, độ mới, tỉ lệ sách phổ biến, số thể loại trong 10 cuốn, tỉ lệ sách bị chê và tỉ lệ lời giải thích hợp lệ. Chi phí gồm lần gọi và token mỗi độc giả, p50 và p95 tính bằng ms, và tỉ lệ bước dự phòng.

*Bảng 11.1. Trang chủ, validation, 300 độc giả. Nguồn sẽ là `eval_out/validation-home-arms.json`.*

| nhánh | n | độ chính xác | ngoài độ chính xác | chi phí |
|---|---|---|---|---|
| A0 | chờ | chờ | chờ | chờ |
| M1 | chờ | chờ | chờ | chờ |
| A1 | chờ | chờ | chờ | chờ |
| A5 | chờ | chờ | chờ | chờ |

*Bảng 11.2. Tab tìm kiếm, validation. Nguồn sẽ là `eval_out/validation-search-arms.json`.*

| nhánh | n | độ chính xác | ngoài độ chính xác | chi phí |
|---|---|---|---|---|
| X0 | chờ | chờ | chờ | chờ |
| XD | chờ | chờ | chờ | chờ |
| X4 | chờ | chờ | chờ | chờ |
| X3 | chờ | chờ | chờ | chờ |
| X5 | chờ | chờ | chờ | chờ |
| X2, trần, không thuộc phía nào | chờ | chờ | chờ | chờ |

Ở Bảng 11.2, n là số độc giả có câu yêu cầu, có thể dưới 300 (`plan.md`, quyết định 20 của người xây).

**Các dòng sau mỗi bảng**, đều chờ (`evalllm.py:598-630`): hiệu NDCG@10 ghép cặp của từng nhánh so với nhánh ML cổ điển tốt nhất, kèm khoảng tin cậy 95% và n. `alpha` chọn cho A5 và X5 từ lưới 0, 0.25, 0.5, 0.75 và 1. Dòng kết luận. Hiệu nhỏ nhất phát hiện được.

**Luật kết luận, cố định trước** (`docs/chancery/2026-12-13-ml-vs-rag-eval/spec.md:117-125`, `evalllm.py:575-590`):

1. Trên validation, mỗi phía chọn nhánh có NDCG@10 trung bình cao nhất.
2. Trên test, so hai nhánh được chọn bằng bootstrap ghép cặp.
3. RAG có tác tử thắng nếu cận dưới của khoảng tin cậy 95% lớn hơn 0. ML cổ điển thắng nếu cận trên nhỏ hơn 0.
4. Còn lại là hoà về độ chính xác. Khi hoà, phía có cả token và độ trễ p95 thấp hơn được ghi là hiệu quả hơn.
5. Chỉ số ngoài độ chính xác chỉ được báo cáo, không đổi kết luận.

**Chi phí dự kiến, là kế hoạch.** Validation dự kiến tốn 1,807 lần gọi và khoảng 8,140,500 token (`docs/chancery/2026-12-13-ml-vs-rag-eval/spec.md:148`), với trần 910 lần gọi cho mỗi phần (`plan.md:310-311`). Hiệu nhỏ nhất phát hiện được dự kiến là 0.032 với n = 300, nếu độ lệch chuẩn của hiệu ghép cặp là 0.20 (`spec.md:127`).

**Sau Task 9**, đều chờ: Task 10 chạy test một lần, có khoá, trên 300 độc giả test (`spec.md:133`). Task 11 chạy luồng 2 trên 30 độc giả, báo tỉ lệ sách có trong danh mục, xuất bản từ năm 2024, có đường dẫn nguồn, và được bộ lọc giữ lại (`plan.md:323-326`, `evalllm.py:347-353`).

**File sẽ chứa số liệu:** `eval_out/validation-home-arms.json`, `validation-search-arms.json`, `validation-report.md`, `rag-test-lock.json`, `test-report.md` và `s2-validation.json` (`plan.md`, quyết định 1 của người xây, `plan.md:324-326`).

**Số đã xem trên test.** Hiệu A1 trừ A0 bằng -0.0625 trên 44 độc giả và mức tăng +0.0238 của ItemCF trên 699 độc giả đã được xem trước khi khoá, nên cần tính đến khi đọc kết quả sau này (`evalllm.py:509-510`).

## 12. Thảo luận và hạn chế

Trang chủ không có câu yêu cầu, nên lượt chấm giữ lại chỉ đo mức đoán đúng những cuốn độc giả đã chấm, việc ML cổ điển làm tốt (`docs/chancery/2026-12-13-ml-vs-rag-eval/spec.md:13`). Ở đó, các tác tử hôm nay đóng góp hồ sơ và lý do, chưa đóng góp độ chính xác (Mục 10.2).

Kết quả CRAG ở Mục 3.2 là rủi ro đã biết cho `Verifier`, một LLM dùng lời nhắc để chấm độ hợp, và kết quả `alpha` ở Mục 10.2 cùng hướng. `Critic` bị gác lại vì tăng trọng số của `Verifier` đã làm điểm giảm, và `Verifier` đã chiếm phần lớn thời gian chạy (`docs/chancery/2026-12-03-agentic-rag/spec.md:63`, `:71`, `:133`).

- **Dữ liệu.** Lượt chấm không có thời gian. Ngữ cảnh duy nhất kiểm được là một nhãn thể loại, nên tâm trạng hay dịp đọc không đo được (`docs/chancery/2026-12-03-agentic-rag/spec.md:14`, `:303`).
- **Số đo.** Các nhánh có LLM có n nhỏ. Một lần chạy test dở dang đã được xem. Validation đã được dùng lại để chỉnh trọng số gộp và `alpha` (`docs/chancery/2026-12-03-agentic-rag/spec.md:311`, `evalllm.py:509-510`).
- **Code.** Code không tự kiểm `must` (`flow.py:256-259`). `SEARCH_ALPHA` chưa được chỉnh (`config.py:9`). Bộ lọc độ mới của luồng 2 so theo năm (`webscout.py:133-134`).

## 13. Kết luận và việc tiếp theo

Nhóm đã xây một hệ gợi ý trong đó code điều khiển mọi bước và bốn tác tử LLM có kiểu chỉ điền đầu ra trong tập đóng, có vết chạy cho từng bước. Ở trang chủ, để LLM đổi thứ hạng làm NDCG@10 giảm. Câu hỏi còn mở là RAG có tác tử có giúp ở tab tìm kiếm hay không.

Việc tiếp theo là Task 9, Task 10 và Task 11, theo thứ tự ở Mục 11 (`docs/chancery/2026-12-13-ml-vs-rag-eval/plan.md:307-326`). Đề xuất K3-GF chờ được duyệt và chờ kết quả của tab tìm kiếm.

## 14. Tài liệu tham khảo

1. Singh và cộng sự. *Agentic Retrieval-Augmented Generation: A Survey on Agentic RAG.* arXiv 2501.09136, 2025.
2. *ARAG: Agentic Retrieval Augmented Generation for Personalized Recommendation.* arXiv 2506.21931, 2025, SIGIR 2025.
3. *MATRAG: Multi-Agent Transparent Retrieval-Augmented Generation for Explainable Recommendations.* arXiv 2604.20848, 2026, WWW 2026.
4. Tran và Kiela. So sánh một tác tử và nhiều tác tử cùng ngân sách token suy luận. arXiv 2604.02460, 2026.
5. So sánh một tác tử và một đội tác tử cùng tổng số lần gọi LLM. arXiv 2609.04217. Ghi chú nghiên cứu không ghi năm.
6. *Corrective Retrieval Augmented Generation*, gọi tắt là CRAG. arXiv 2401.15884, 2024.
7. Xu và cộng sự. *Are LLM-based Recommenders Already the Best? Simple Scaled Cross-entropy Unleashes the Potential of Traditional Sequential Recommenders.* arXiv 2408.14238, 2024.
8. *RecRankerEval: A Flexible and Extensible Framework for Top-k LLM-based Recommendation.* arXiv 2507.05880, 2025.
9. *The Recall Ceiling of LLM Recommendation Reranking.* arXiv 2609.27953, 2026. Chỉ đọc tóm tắt.

Ghi chú nghiên cứu: `docs/research/H4-eval-cost.md`, `H5-agentic-rag-patterns.md`, `H6-agentic-rag-recsys.md`. Tài liệu nội bộ: thiết kế K3 ở `docs/superpowers/plans/2026-11-14-book-multiagent-arch-v2.md`, đề xuất K3-GF ở `docs/chancery/2026-12-03-agentic-rag/spec.md`, thiết kế và kế hoạch so sánh ở `docs/chancery/2026-12-13-ml-vs-rag-eval/spec.md` và `plan.md`, mô tả ứng dụng ở `repo/backend/README.md`.
