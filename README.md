# Hệ thống Gợi ý Sách Cá nhân hóa v4 (IT4613 – Nhóm 8)

**Đề tài:** Tủ Sách Gợi Ý — Xây dựng hệ thống gợi ý sách cá nhân hóa dựa trên học máy và lọc lai ghép  
**Học phần:** Hệ gợi ý (`IT4613`) — Lớp `172918`  
**Giảng viên hướng dẫn:** PGS.TS. Nguyễn Thị Kim Anh  

**Thành viên Nhóm 8:**
- Phạm Đình Thi — MSSV: `20230068`
- Nguyễn Xuân Duy Thắng — MSSV: `20235219`
- Ngô Đình Phong — MSSV: `20235186`

> **Tài liệu bàn giao ghép nối Agent & Báo cáo mới nhất:**
> - Kiến trúc v4 & hướng dẫn ghép nối Multi-Agent (K3): [`ARCHITECTURE_V4_AGENT_HANDOFF.md`](ARCHITECTURE_V4_AGENT_HANDOFF.md)
> - Báo cáo PDF v4: [`report/Bao_Cao_Nhom8_IT4613_v4.pdf`](report/Bao_Cao_Nhom8_IT4613_v4.pdf)
> - Mã nguồn LaTeX báo cáo: [`report/LaTeX/main.tex`](report/LaTeX/main.tex)

---

## 1. Điểm mới của bản v4 và giới hạn phạm vi

Bản v4 giữ nguyên phương pháp `WeightedHybrid`, các ngưỡng thiết kế (0, 1–4, 5–19, từ 20 lượt), tham số sách trong `backend/live_v3.npz` và các bảng đánh giá ngoại tuyến trong `ml_module/results/`, đồng thời tách hẳn hai trải nghiệm:

- **Trang độc giả (`/`):** Dành cho người đọc phổ thông. Không hiển thị công thức, thanh trượt trọng số, tỷ lệ mô hình, điểm dự đoán, nút **Đối chứng** hay **Agent Workflow**. Mỗi gợi ý trong Top-10 đi kèm lý do tiếng Việt ngắn gọn, sinh từ dữ liệu thật của chính độc giả (sách đã chấm từ 4 sao không nằm trong danh sách ẩn hoặc thể loại đã chọn) và không gọi LLM.
- **Khu vực thực nghiệm (`/admin/`):** Dành riêng cho nhóm trình bày và bảo vệ. Hỗ trợ chọn hồ sơ quan sát (không ghi đè lựa chọn trên trang đọc), thử 4 thanh trượt trọng số (`User-CF`, `Item-CF`, `BiasedMF`, `CBF`) chỉ trong yêu cầu hiện tại, so sánh song song **Mặc định** và **Thử nghiệm**, xem bảng phân rã điểm chưa làm tròn, chụp mốc so sánh trước/sau phản hồi, và truy cập màn hình đối chứng chỉ đọc (`/compare.html`) cùng `/workflow/`.

> **Giới hạn quan trọng về hồ sơ cục bộ và bảo mật:**
> - Hồ sơ độc giả trên `/` vẫn dùng cơ chế lưu cục bộ dùng chung máy chủ (chưa có mật khẩu riêng cho từng độc giả); bất kỳ ai mở trình duyệt trên cùng máy đều có thể chọn hồ sơ. Không dùng bản đóng gói này như hệ thống cách ly người dùng trên Internet.
> - Cookie phiên quản trị (`HttpOnly`, `SameSite=Strict`) chỉ kiểm soát khu vực thực nghiệm `/admin/`, `/compare.html`, `/workflow/` và các API kỹ thuật đi kèm.

---

## 2. Cài đặt và khởi chạy

Ứng dụng đã kèm dữ liệu Goodbooks-10k, giao diện tĩnh, ma trận và trọng số. Không cần huấn luyện lại, cài Node.js hoặc khóa OpenAI API khi chạy chế độ phát lại (`DEMO_REPLAY=1`). Yêu cầu Python 3.11 trở lên (đã kiểm thử trên Python 3.14.2 Windows).

### Chạy trên Windows (khuyến nghị thử trên cổng `8001` nếu v3 dùng `8000`)

Giải nén toàn bộ gói và mở PowerShell tại thư mục `Recommendation_system` chứa `run_demo.cmd`:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
$env:BOOKREC_ADMIN_PASSWORD = "mat-khau-thuc-nghiem-cua-ban"
.\run_demo.cmd 8001
```

- Lần đầu khởi động sẽ tạo `backend/bookrec.db` từ gần 6 triệu lượt chấm và nạp `demo_seed.json`.
- Mở trang độc giả tại `http://127.0.0.1:8001/`.
- Mở khu vực thực nghiệm tại `http://127.0.0.1:8001/admin/` (hoặc `/admin/login`) và nhập đúng giá trị đã đặt ở `BOOKREC_ADMIN_PASSWORD`.
- **Tắt quyền thực nghiệm:** Bỏ đặt biến môi trường (`Remove-Item Env:BOOKREC_ADMIN_PASSWORD -ErrorAction SilentlyContinue` rồi khởi động lại). Khi không có `BOOKREC_ADMIN_PASSWORD`, mọi đường dẫn `/admin/`, `/compare.html`, `/workflow/` và API kỹ thuật bị khóa, còn trang độc giả `/` vẫn hoạt động bình thường.
- Không có mật khẩu nào được lưu cứng trong mã nguồn, `run_demo.cmd`, nhật ký hay tệp nén.

### Chạy trên macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r backend/requirements.txt
cd backend
python -m bookrec build-db
python -m bookrec import-demo
DEMO_REPLAY=1 BOOKREC_ADMIN_PASSWORD="mat-khau-thuc-nghiem-cua-ban" python -m bookrec serve --port 8001
```

(Từ lần chạy thứ hai bỏ hai lệnh `build-db` và `import-demo`.)

---

## 3. Tái lập ví dụ #2043 và kịch bản demo ~2 phút

### Tái lập ví dụ #2043 trên dữ liệu mới
1. Mở trang độc giả `/` và chọn hồ sơ mẫu **Độc giả #2043** (92 lượt chấm). Cuốn đứng đầu là **The Last Olympian** (`#175`). Mở chi tiết để đọc lý do gợi ý tiếng Việt dựa trên sách đã chấm từ 4 sao.
2. Mở `/admin/`, đăng nhập bằng `BOOKREC_ADMIN_PASSWORD` và chọn **Mẫu #2043**: danh sách **Mặc định** khớp chính xác thứ tự trang đọc, `#175` đạt điểm `4,6081` (`User-CF 4,7845 × 10% + Item-CF 5,0000 × 30% + BiasedMF 3,8225 × 10% + CBF 4,4947 × 50%`).
3. Tại `/admin/`, bấm **Chụp mốc hiện tại**. Quay lại tab độc giả `/`, chấm **1 sao** cho `#175` (`The Last Olympian`) — đầu danh sách chuyển sang **Cardcaptor Sakura: Master of the Clow, Vol. 1** (`#7314`).
4. Vào mục **Đã đánh giá** trên trang đọc, sửa điểm `#175` thành **5 sao** và quay lại **Dành cho bạn** — đầu danh sách chuyển sang **The Son of Neptune** (`#294`). Quay về `/admin/` và bấm **Tải lại và so sánh** để đối chiếu hai thời điểm.

### Kịch bản trình bày trước lớp (khoảng 2 phút)
1. **30 giây — Độc giả mới:** Tạo hồ sơ, chọn 3 thể loại, chỉ ra Top-10 xuất hiện ngay mà không cần tìm kiếm và không lộ công thức.
2. **30 giây — Lý do và bộ lọc:** Chọn mẫu `#2043`, mở chi tiết một cuốn để đọc lý do gợi ý có căn cứ. Thử truy vấn `trinh thám dưới 300 trang không lãng mạn`, sau đó bấm **Xóa bộ lọc**.
3. **30 giây — Khu vực thực nghiệm:** Mở tab `/admin/` với cùng hồ sơ `#2043`, bấm **Bỏ CBF** để so sánh **Mặc định** và **Thử nghiệm**, chỉ ra số sách chung và cuốn `#175` tụt hạng, rồi bấm **Khôi phục mặc định**.
4. **30 giây — Phản hồi và kết luận:** Chấm sao ở tab độc giả, làm mới so sánh ở tab thực nghiệm để minh họa tác động trực tiếp lên thứ hạng; kết luận rằng danh sách trực tiếp minh họa cơ chế giải thích, còn chất lượng xếp hạng (`NDCG@10`) được đánh giá bằng thực nghiệm ngoại tuyến trên tập test trong báo cáo.

---

## 4. Tái lập thực nghiệm của báo cáo

Dừng dịch vụ và đứng tại thư mục `Recommendation_system`. Cài thêm phụ thuộc ML (PyTorch, XGBoost) trên một bản giải nén riêng nếu muốn chạy lại các tập lệnh thực nghiệm gốc:

```powershell
python -m pip install -r ml_module/requirements.txt
python -m ml_module.study
python -m ml_module.reader_case
python -m ml_module.prepare_v3
python -m ml_module.cold_v3
```

Chi tiết từng tập lệnh và cấu trúc dữ liệu giữ nguyên như bản v3:
- `ml_module/results/quick_42.json`, `quick_43.json`, `quick_44.json`, `ablation_v3.json`, `cold_v3.json` lưu kết quả ngoại tuyến của báo cáo.
- `backend/check_rrf.py` tái lập đánh giá RRF (`rrf_validation.json`).

---

## 5. Kiểm thử bản v4

Từ thư mục gốc `Recommendation_system` sau khi cài `backend/requirements.txt` và `ml_module/requirements.txt`:

```powershell
python -m pytest -q backend/tests ml_module/test_study.py
python backend/check_demo.py
python backend/check_live.py
```

Kết quả kiểm thử thực tế trên bản v4:
- **184 ca Python** (`pytest backend/tests ml_module/test_study.py`) đạt toàn bộ: bao gồm tách lược đồ chặt `POST /api/live` (từ chối `weights` với 422), bảo vệ phiên cookie `/admin/`, `/compare.html`, `/workflow/` và API kỹ thuật, vô hiệu phiên sau đăng xuất/hết hạn, lý do dựa trên sách đã chấm không dùng sách bị ẩn, các mốc 0 / 1 / 4 / 5 / 19 / 20 và lọc độ dài.
- **`check_demo.py`** đạt: dựng SQLite tạm, kiểm tra chặn chưa đăng nhập, đăng nhập tạm thời, 450 mục tính sẵn, 5 độc giả mẫu, tìm kiếm phát lại và phản hồi.
- **`check_live.py`** đạt trên `#2043` và hồ sơ mới: trung bình `32,54 ms` (`POST /api/live`), `33,84 ms` (`POST /api/admin/live`) và `626,13 ms` (`POST /api/feedback` + `POST /api/live`).
- **Kiểm thử trình duyệt Edge (Playwright):** Kiểm tra cả 10 kịch bản người dùng + thực nghiệm trên hai kích thước `390 px` và `1300 px`, hai tab song song, đóng hộp thoại bằng phím `Escape` — `0` lỗi JS, `0` tràn ngang.
- Giao diện `workflow-ui/` có thể kiểm thử riêng bằng `npm ci` và `npm test` (Node.js 24) trong `workflow-ui/`.

---

## 6. Dữ liệu và thư viện

Goodbooks-10k ở `data/` (https://github.com/zygmuntz/goodbooks-10k) kết hợp dữ liệu bổ sung từ Goodreads (`books_data_en.jsonl`, `books_mapped.jsonl`): 10.000 mã sách, 9.583 sách có mô tả và thể loại, 9.568 sách có trường trang dạng số, loại 48 bản ghi âm thanh khi lọc độ dài còn 9.520 sách.

Môi trường thực nghiệm: Python 3.14.2, NumPy 2.4.3, pandas 3.0.1, SciPy 1.17.1, scikit-learn 1.8.0, XGBoost 3.2.0, PyTorch 2.12.0, FastAPI 0.168.1, uvicorn 0.48.0, Pydantic 2.14.4, HTTPX 0.29.0, OpenAI SDK 3.69.1 và pytest 9.1.1.
