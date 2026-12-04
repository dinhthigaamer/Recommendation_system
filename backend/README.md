# Backend: database, luồng agent và API

Phần này gồm database SQLite, các luồng gợi ý dùng LLM agent và lớp API FastAPI phục vụ cả giao diện trong `app_demo/`.

App có 3 cột gợi ý trên trang chủ và một tab tìm kiếm:

| luồng | tên trong code | cách làm |
|---|---|---|
| Luồng 1, theo sở thích | `s1` | Profiler dựng hồ sơ, code lấy ứng viên, Verifier chấm độ khớp, code chấm điểm cuối. |
| Luồng 2, tìm web | `s2` | WebScout tìm sách mới trên web, code kiểm từng cuốn với nguồn tool trả về. |
| Luồng 3, thuật toán ML | `s3` | Thuật toán cổ điển, không dùng LLM. |
| Tìm kiếm | `search` | Planner đổi câu tìm kiếm thành kế hoạch, code chạy kế hoạch rồi Verifier chấm. |

Code giữ quyền điều khiển. LLM chỉ trả `book_id` nằm trong tập ứng viên do code đưa vào, và code kiểm lại sau khi nhận. LLM là OpenAI `gpt-5.4-mini`, gọi qua Responses API.

## Cài đặt

Cần Python 3.10 trở lên. Chạy các lệnh dưới đây trong thư mục `backend/`.

```bash
pip install -r requirements.txt
python -m bookrec build-db
```

`build-db` đọc `books_mapped.jsonl` và `data/*.csv` ở thư mục gốc của repo, rồi ghi `backend/bookrec.db`. Lệnh chạy khoảng 6 giây và tạo file khoảng 185 MB. File này không được commit.

Lệnh từ chối ghi đè DB đã có. Muốn dựng lại thì xoá `bookrec.db` trước.

### Dựng lại DB cũ

Bản `bookrec.db` và `eval.db` tạo trước nhánh `feat/k3-multiagent` dùng bảng `runs` theo lược đồ cũ. Code không tự chuyển đổi chúng. Mỗi thành viên cần xoá hai file đó rồi dựng lại:

```bash
rm bookrec.db eval.db
python -m bookrec build-db
python -m bookrec eval-db
```

Chỉ cần `eval-db` nếu bạn chạy phần đánh giá.

## Biến môi trường

| biến | mặc định | ý nghĩa |
|---|---|---|
| `OPENAI_API_KEY` | không có | Khoá API của OpenAI. Không có khoá thì mọi luồng chạy bằng bước dự phòng của code. |
| `BOOKREC_MODEL` | `gpt-5.4-mini` | Model dùng cho mọi agent. |
| `BOOKREC_LLM_TIMEOUT` | `12` | Số giây chờ mỗi lần gọi API. |
| `DEMO_REPLAY` | không có | Đặt `1` để phát lại các lần chạy đã lưu. Khi đó code không tạo client OpenAI và không gọi mạng, dù có khoá. |

## Chạy app

```bash
python -m bookrec serve              # http://127.0.0.1:8000
python -m bookrec serve --port 8765
DEMO_REPLAY=1 python -m bookrec serve
```

`serve` chỉ nghe ở `127.0.0.1` vì API không có xác thực. Cùng một server phục vụ giao diện ở `/` và màn Agent Workflow ở `/workflow/`, đọc từ thư mục `app_demo/`.

| đường dẫn | việc làm |
|---|---|
| `GET /api/users` | Danh sách 5 độc giả mẫu. |
| `POST /api/login` | Đăng nhập bằng `user_id` và bắt đầu chạy 3 luồng của trang chủ nếu chưa có kết quả. |
| `GET /api/home/{user_id}` | Kết quả mới nhất của 3 cột, cờ `saved` và lịch sử chấm. |
| `POST /api/runs` | Chạy một luồng (`s1`, `s2`, `s3` hoặc `search`). Câu tìm kiếm rỗng hoặc dài hơn 500 ký tự bị từ chối với mã 422. |
| `GET /api/runs/{run_id}` | Kết quả và các bước của một lần chạy. |
| `GET /api/runs/{run_id}/events` | Các sự kiện của lần chạy, dùng để dựng sơ đồ. Tham số `after` chỉ lấy sự kiện sau số thứ tự đó. |
| `GET /api/users/{user_id}/runs` | Các lần chạy gần đây của độc giả. |
| `POST /api/feedback` | Gửi một lượt chấm hoặc "không hợp" cho một cuốn. |

Khi `DEMO_REPLAY=1`, `POST /api/runs` trả lần chạy đã lưu, và các sự kiện của nó hiện dần theo đúng thời gian gốc.

## Dữ liệu mẫu cho trình chiếu

5 độc giả mẫu được khai báo ở `config.DEMO_USERS`: `2043`, `1029`, `496`, `34590` và `12874`. Hai câu tìm kiếm mẫu nằm ở `seed.SAMPLE_QUERIES`.

```bash
python -m bookrec seed-demo
python -m bookrec export-demo
python -m bookrec import-demo
```

- `seed-demo` chạy các luồng cho 5 độc giả mẫu và lưu kết quả vào DB. Không có `OPENAI_API_KEY` thì kết quả là các lần chạy dự phòng.
- `export-demo` ghi các lần chạy, sự kiện và ảnh chụp kết quả của độc giả mẫu ra `demo_seed.json`.
- `import-demo` nạp `demo_seed.json` vào DB và bỏ qua dòng đã có. Dùng lệnh này trên máy trình chiếu để có dữ liệu phát lại mà không cần khoá API.

## Lệnh khác

| lệnh | việc làm |
|---|---|
| `run STREAM USER_ID` | Chạy một luồng và in lần chạy dạng JSON. Luồng `search` cần thêm `--query`. Với `DEMO_REPLAY=1` và không có khoá, lệnh in lần chạy đã lưu. |
| `show RUN_ID` | In lại một lần chạy cũ cùng các bước của nó. |
| `replay RUN_ID SEQ` | Chạy lại một bước LLM đã lưu và so với kết quả cũ. |
| `eval-db` | Sao `bookrec.db` thành `eval.db` và chuyển 20% rating của độc giả được chọn sang bảng `heldout`. |
| `eval`, `tune` | Chấm các arm B1 đến B5t trên rating giữ lại, và chỉnh tham số trên tập validation. |
| `eval-llm` | Chấm các arm dùng LLM trên mẫu cân bằng, có trần số lần gọi `--max-calls`. |
| `tokens` | In bảng token, độ trễ p50 và p95 và tỉ lệ dự phòng của từng agent, lấy từ `run_steps`. |
| `audit` | Kiểm các trace trong `eval.db` xem có rò rỉ rating giữ lại không. |

## Database

| bảng | nội dung |
|---|---|
| `books` | 10.000 sách Goodbooks, kèm thể loại, 8 tag hàng đầu và mô tả. |
| `users` | 53.424 độc giả có trong `ratings.csv`. |
| `ratings` | 5.976.479 lượt chấm, mỗi cặp độc giả và sách một dòng. |
| `runs` | Mỗi lần chạy một luồng: độc giả, luồng, đầu vào, các cờ, phiên bản phản hồi, trạng thái, thời gian, số lần gọi LLM và token. |
| `run_steps` | Mỗi bước của một lần chạy: loại `code`, `llm` hoặc `tool`, tên agent, phiên bản prompt, đầu vào, đầu ra, trạng thái, thời gian, token và lỗi. |
| `run_events` | Sự kiện theo thứ tự của một lần chạy, kèm mốc thời gian `t_ms`. Giao diện dựng sơ đồ từ bảng này. |
| `profiles` | Hồ sơ sở thích mới nhất của mỗi độc giả, kèm mã băm lịch sử để biết khi nào hồ sơ cũ. |
| `feedback_events` | Phản hồi thật của độc giả: một lượt chấm hoặc "không hợp" (`not_for_me`). Chỉ phản hồi này được ghi vào hồ sơ. |
| `snapshots` | Kết quả của mỗi luồng theo từng phiên bản phản hồi. Trang chủ đọc bảng này, nên khi agent lỗi vẫn có kết quả cũ để hiện. |

Trạng thái của một bước là `ok`, `fallback`, `skipped` hoặc `error`. Trạng thái của cả lần chạy là `ok`, `fallback` hoặc `failed`.

### Sự kiện

Mỗi lần chạy ghi 5 loại sự kiện vào `run_events`:

| loại | ý nghĩa |
|---|---|
| `run_started` | Bắt đầu lần chạy, kèm luồng, độc giả và các cờ. Luôn là sự kiện đầu tiên. |
| `step_started` | Một bước bắt đầu, kèm loại bước, agent và thành phần thực hiện. |
| `step_finished` | Một bước kết thúc, kèm trạng thái, thời gian và token. |
| `edge` | Một cạnh nối hai nút trên sơ đồ, kèm nhãn. |
| `run_finished` | Kết thúc lần chạy, kèm trạng thái và số lần gọi LLM. Luôn là sự kiện cuối cùng và chỉ có một. |

Mỗi bước, kể cả bước `fallback` và `skipped`, có đúng một `step_started` và một `step_finished`. Thiếu một sự kiện là thiếu một nút trên sơ đồ.

## Cờ và ngân sách

Mỗi lần chạy nhận 5 cờ, đều bật mặc định: `use_profiler`, `use_planner`, `use_verifier`, `use_critic`, `use_revision`. Tắt một cờ thì bước tương ứng được bỏ qua và lần chạy dùng bước thay thế của code.

Hằng số nằm ở `bookrec/config.py`. Mỗi lần gọi LLM chờ tối đa 12 giây. Luồng 1 và tìm kiếm có 30 giây, luồng 2 có 40 giây. Mỗi lần chạy có tối đa 1 vòng sửa và tối đa 30 ứng viên.

## Đánh giá

`eval-db` tạo `eval.db`, trong đó độc giả validation, test và cold có 20% rating bị giữ lại. Sách bị giữ lại được chấm từ 4 sao là đáp án đúng. Độc giả cold chỉ giữ 5 rating để huấn luyện.

Kết quả trên tập validation, NDCG@10 của arm B5 (gộp RRF với tham số đã chỉnh ở task 18), theo nhóm độc giả:

| nhóm | NDCG@10 |
|---|---|
| long | 0.2360 |
| medium | 0.2177 |
| short | 0.2099 |

Số liệu đầy đủ của các arm không dùng LLM nằm ở `eval_out/baselines.md` và `eval_out/after-task18.txt`.

Kết quả của các arm dùng LLM chưa có. Chúng sẽ được thêm vào đây sau khi chạy task 25 và task 26 với `OPENAI_API_KEY`. Tập test chỉ chạy ở task 26 và task 32.

## Test

```bash
pytest -q
```

Test dùng một kho sách nhỏ tự tạo và một client OpenAI giả, nên không cần mạng hay khoá API. `tests/test_offline.py` kiểm riêng 2 điều: app trả đủ 3 cột và các câu tìm kiếm mẫu khi không có khoá, và chế độ `DEMO_REPLAY` không gọi API lần nào.

## Chưa làm

- Chưa chạy với API OpenAI thật, vì chưa có khoá API. Lần chạy thật đầu tiên nên xem kỹ prompt của từng agent.
- Chưa có form cho độc giả mới chưa có lịch sử chấm.
