# Kiến trúc v4 & Hướng dẫn Ghép nối Multi-Agent (`ARCHITECTURE_V4_AGENT_HANDOFF`)

Tài liệu này mô tả hiện trạng kiến trúc **v4** vừa được tách luồng độc giả/thực nghiệm, kèm các điểm ghép nối dự kiến để hoàn thiện phần **Multi-Agent (K3)** trên cùng nền tảng mà không làm vỡ giao diện độc giả hay các kiểm thử hiện có.

---

## 1. Kiến trúc v4 hiện tại (Hai bề mặt tách biệt, dùng chung lõi xếp hạng)

Bản v4 tách hẳn trải nghiệm độc giả khỏi khu vực thực nghiệm kỹ thuật, đồng thời giữ nguyên toàn bộ các module K3 (`flow.py`, `profiler.py`, `planner.py`, `verifier.py`, `webscout.py`, `rank.py`, `score.py`, `workflow-ui/`) để sẵn sàng ghép nối tiếp.

```mermaid
flowchart LR
  subgraph Reader["1. Luồng Độc giả (Công khai tại /)"]
    UI_R["app_demo/index.html + js/library.js"]
    API_LIVE["POST /api/live (Schema chặt, không trả số liệu kỹ thuật)"]
    API_FB["POST /api/feedback (Trả ok + feedback_version)"]
    API_RDR["GET/POST /api/readers, /history, /api/users"]
  end

  subgraph Guard["Middleware Phân quyền Cục bộ (admin_auth.py)"]
    AUTH["BOOKREC_ADMIN_PASSWORD -> Cookie HttpOnly; SameSite=Strict"]
  end

  subgraph Admin["2. Luồng Thực nghiệm & Agent (/admin/, /compare.html, /workflow/)"]
    UI_A["app_demo/admin/* (So sánh 4 trọng số, bảng phân rã)"]
    UI_C["app_demo/compare.html + workflow/ (Chỉ đọc & Agent trace)"]
    API_AL["POST /api/admin/live (Trả parts, weights, raw, penalty)"]
    API_K3["POST /api/runs, /api/login, /api/home/*, /api/ml-hybrid/*"]
  end

  subgraph Core["Lõi Xếp hạng & Dữ liệu Dùng chung"]
    REC["Catalog.recommend() + _explain_top() (readers.py)"]
    RNK["Ranker.score() (live.py + live_v3.npz)"]
    FLOW["flow.py (s1, s2, s3, search) + K3 Agents"]
    DB[("SQLite bookrec.db")]
  end

  UI_R --> API_LIVE & API_FB & API_RDR
  API_LIVE --> REC --> RNK
  API_FB --> FLOW --> DB
  REC --> DB

  UI_A & UI_C --> AUTH
  AUTH --> API_AL & API_K3
  API_AL --> REC
  API_K3 --> FLOW
```

### Tóm tắt phân chia route trong `backend/bookrec/api.py`
- **Công khai (`PUBLIC_PATHS` + `^/api/readers/\d+/history$`):**
  - `/`, `/index.html`, `/css/library.css`, `/js/library.js`
  - `/admin/login`, `/admin/login.html`, `/admin/css/admin.css`
  - `/api/users`, `/api/readers`, `/api/readers/{uid}/history`, `/api/live`, `/api/feedback`
  - `/api/admin/session`, `/api/admin/login`, `/api/admin/logout`
- **Bảo vệ qua `guard_admin_routes` (yêu cầu cookie hợp lệ; thiếu `BOOKREC_ADMIN_PASSWORD` trả `403` cho API hoặc chuyển hướng `/admin/login`):**
  - `/admin/`, `/compare.html`, `/workflow/`
  - `/api/admin/live`, `/api/login`, `/api/home/{user_id}`, `/api/ml-hybrid/{user_id}`, `/api/runs`, `/api/runs/{run_id}`, `/api/runs/{run_id}/events`, `/api/users/{user_id}/runs`
  - Tài liệu OpenAPI (`/docs`, `/redoc`, `/openapi.json`) đã tắt ở `FastAPI(...)`.

---

## 2. Kiến trúc mới dự tính khi ghép nối nốt phần Agent

Hướng phát triển tiếp theo là biến phần K3 Multi-Agent từ một màn hình đối chứng tĩnh (`/compare.html`) thành **nhánh xử lý thông minh song song** với đường nhanh `WeightedHybrid`:

```mermaid
flowchart TD
  REQ["Yêu cầu từ Độc giả (/api/live hoặc endpoint Agent mới)"] --> ROUTE{"Phân loại truy vấn"}
  ROUTE -->|"Trang chủ hoặc lọc cấu trúc đơn giản (~32 ms, offline)"| FAST["Fast Path: Catalog.recommend() + Ranker.score()"]
  ROUTE -->|"Câu hỏi ngữ nghĩa tự do & có OPENAI_API_KEY"| AGENT["Agent Path: flow.py"]

  subgraph Agent_Pipeline["Pipeline K3 Multi-Agent"]
    P1["Profiler (profiler.py) -> ReaderProfile"]
    P2["Planner (planner.py) -> Plan (must/should/avoid/sources)"]
    P3["Candidate Pool: Ranker.score() + ML tools (rank.py)"]
    P4["Verifier (verifier.py) -> Verdicts & reason tiếng Việt"]
    P5["Critic + Revision (schemas.py - cần cài đặt logic)"]
    W1["WebScout (webscout.py) -> Sách ngoài kho (tách riêng)"]
  end

  AGENT --> P1 --> P2 --> P3 --> P4 --> P5
  P5 -->|"Top-10 trong kho"| ADAPTER["Adapter chuẩn hóa về ReaderItem (không lộ số liệu kỹ thuật)"]
  W1 -->|"Khối 'Sách ngoài thư viện' riêng"| ADAPTER
  FAST --> OUT["Trả về giao diện /"]
  ADAPTER --> OUT
```

### Hiện trạng các module Agent đang có sẵn trong `backend/bookrec/`
| Tệp | Trạng thái hiện tại | Ghi chú ghép nối |
|---|---|---|
| `profiler.py` | Đã chạy được (LLM hoặc fallback `code_profile`) | Cache vào bảng `profiles`, tự làm mới theo `history_hash` |
| `planner.py` | Đã chạy được cho `stream="search"` | Chuyển câu tự do thành `Plan` (`must`, `should`, `avoid`, `sources`) |
| `verifier.py` | Đã chạy được cho `s1`, `s2`, `search` | Chấm `fit` và sinh `reason` dựa trên `matched_facets` |
| `webscout.py` | Đã chạy với `DEMO_REPLAY` cho 3 user mẫu | Cần kiểm chứng link `https://` hợp lệ trước khi hiển thị |
| `flow.py` | Điều phối `s1`, `s2`, `s3`, `search`, `on_feedback` | Hiện có `S0..S5, S8, S9` (chưa cài bước `S6 Critic` và `S7 Revision`) |
| `schemas.py` | Đã định nghĩa `Critique`, `RevisionOp`, `Flags` | `use_critic` và `use_revision` đang khóa ở UI (`app.js`) |
| `workflow-ui/` | Giao diện React Flow hoàn chỉnh trong `app_demo/workflow/` | Tự động vẽ graph từ `run_events` và `run_steps` |

### Ba điểm ghép nối trọng tâm cho bạn làm tiếp phần Agent
1. **Ghép tìm kiếm ngữ nghĩa có chọn lọc cho trang độc giả (`Planner` + `Verifier`):**
   - Giữ `Catalog.search()` (`readers.py`) làm **Fast Path** mặc định cho trang `/` (~32 ms, chạy hoàn toàn offline).
   - Khi người dùng gõ câu mô tả ngữ nghĩa phức tạp (vượt ngoài từ điển thể loại/số trang, hoặc bật công tắc "Tìm kiếm thông minh" khi server có `OPENAI_API_KEY`), gọi `flow.run_search(...)` hoặc tạo endpoint sạch `POST /api/search/agent`.
   - Ánh xạ kết quả trả về trang `/` đúng định dạng của `ReaderLiveRequest`: chỉ gồm thông tin sách, `reason` tiếng Việt thân thiện và `filter_note`, **không** trả điểm `final`/`rrf_norm`/`ranks`.
2. **Hoàn thiện vòng `Critic` (`S6`/`Q5`) và `Revision` (`S7`/`Q6`) + `WebScout` (`s2`):**
   - Trong `flow.py`, bổ sung bước `Critic` kiểm tra trùng lặp tác giả/series hoặc lệch `avoid` trên danh sách sau `Verifier`, thực thi `RevisionOp` (ví dụ `cap_per_author`, `exclude_ids`, `fetch_more`) tối đa `MAX_REVISIONS = 1`, rồi ghi trace đúng chuẩn `HLD_EDGES` (`db.py`) để `/workflow/` hiển thị được nút mới.
   - Mở khóa checkbox `use_critic` và `use_revision` trong `app_demo/js/app.js` (mục `FLAGS`).
   - Nếu đưa gợi ý web (`WebScout`) sang trang độc giả, hiển thị ở một mục tách biệt (*"Tham khảo ngoài thư viện"*) để không trộn với Top-10 trong kho Goodbooks-10k.
3. **Thay nguồn ứng viên cache tĩnh bằng `Ranker.score()` cho cả hồ sơ mới:**
   - Hiện tại `ml_hybrid_cache.json` chỉ có Top-30 tính sẵn cho 5 độc giả mẫu (`DEMO_USERS`).
   - Khi mở rộng Agent sang **hồ sơ mới tạo** (có `>= 1` hoặc `>= 5` lượt chấm), có thể gọi trực tiếp `Ranker.score()` (`live.py`) để lấy Top-30 ứng viên cá nhân hóa đưa vào `Verifier`/`Critic`, sau đó vẫn ghi trace vào `runs`/`run_steps`/`run_events` để quan sát trên `/workflow/`.

---

## 3. Hợp đồng kỹ thuật bắt buộc giữ nguyên khi ghép Agent

Để không phá vỡ giao diện v4 và bộ kiểm thử, cần giữ các bất biến sau:
1. **`POST /api/live` giữ lược đồ chặt (`ConfigDict(extra="forbid")`):** Cấm gửi `weights` hay cờ điều chỉnh kỹ thuật; response không chứa `score`, `parts`, `weights`, `stage`, `penalty`.
2. **Không làm hỏng chế độ offline (`DEMO_REPLAY=1`):** Khi không có `OPENAI_API_KEY`, mọi luồng chính cho độc giả (`/api/live`, `/api/feedback`, `/api/readers`) và đường phát lại đều phải chạy bình thường, không văng lỗi 500.
3. **Phân quyền ở tầng middleware (`api.py`):** Mọi endpoint debug, trace LLM, token, replay hoặc chỉnh cờ (`use_profiler`, `use_planner`, `use_verifier`, `use_critic`, `use_revision`) phải nằm sau `guard_admin_routes`.
4. **Không lưu cứng bí mật & không sửa số liệu báo cáo gốc:** Không ghi mật khẩu `BOOKREC_ADMIN_PASSWORD` hoặc `OPENAI_API_KEY` vào mã nguồn; giữ nguyên `backend/live_v3.npz` và các JSON trong `ml_module/results/`.

---

## 4. Vị trí Báo cáo, LaTeX và Lệnh kiểm thử

- **Báo cáo PDF v4 mới nhất:** [`report/Bao_Cao_Nhom8_IT4613_v4.pdf`](report/Bao_Cao_Nhom8_IT4613_v4.pdf)
- **Mã nguồn LaTeX & hình ảnh mới nhất:** [`report/LaTeX/main.tex`](report/LaTeX/main.tex) và [`report/LaTeX/figures/`](report/LaTeX/figures/) *(biên dịch 2 lần bằng `xelatex -interaction=nonstopmode main.tex`)*.
- **Khởi chạy demo cục bộ (Windows PowerShell):**
  ```powershell
  $env:BOOKREC_ADMIN_PASSWORD = "mat-khau-thuc-nghiem"
  .\run_demo.cmd 8001
  ```
- **Chạy kiểm thử sau khi chỉnh sửa code:**
  ```powershell
  python -m pytest -q backend/tests ml_module/test_study.py
  python backend/check_demo.py
  python backend/check_live.py
  ```
  *(Hiện tại bộ `pytest` đạt **184/184** ca; `check_demo.py` và `check_live.py` đều đạt.)*
