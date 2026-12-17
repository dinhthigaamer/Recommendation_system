# Phiên bản v4 (Backend)

Trang độc giả (`/`) và khu vực thực nghiệm (`/admin/`) dùng chung `Catalog.recommend()` (`bookrec/readers.py`) và `Ranker.score()` (`bookrec/live.py`) với `live_v3.npz`.

## Các endpoint chính ở v4

### Công khai cho trang độc giả (`/`)
- `GET /api/readers`, `POST /api/readers`, `GET /api/readers/{uid}/history`, `GET /api/users`: Quản lý hồ sơ cục bộ dùng chung máy và danh sách độc giả mẫu.
- `POST /api/live`: Chỉ nhận `user_id` và `query` (cấm trường thừa `extra="forbid"`, gửi `weights` trả về `422`). Trả về Top-10 gồm thông tin sách, `reason` tiếng Việt có căn cứ (tính trên Top-10 từ TF-IDF cosine tới sách `>= 4` sao không bị ẩn hoặc thể loại đã chọn), và `filter_note`. Không trả trường kỹ thuật.
- `POST /api/feedback`: Lưu lượt chấm hoặc ẩn sách (`not_for_me`), cập nhật snapshot nền và trả về `{"ok": true, "feedback_version": ...}`.

### Khu vực thực nghiệm (bảo vệ bằng `BOOKREC_ADMIN_PASSWORD`)
- `GET /api/admin/session`, `POST /api/admin/login`, `POST /api/admin/logout`: Đăng nhập bằng biến môi trường `BOOKREC_ADMIN_PASSWORD`, cấp cookie ngẫu nhiên `HttpOnly`, `SameSite=Strict`, hết hạn sau 8 giờ và thu hồi ngay khi đăng xuất. Khi chưa cấu hình `BOOKREC_ADMIN_PASSWORD`, khu vực thực nghiệm bị khóa (`403` / chuyển hướng `/admin/login`), còn trang độc giả vẫn hoạt động.
- `POST /api/admin/live`: Nhận `user_id`, `query` và `weights` tùy chọn (4 số không âm hữu hạn có tổng dương; từ chối nếu lịch sử bằng 0). Trả về đầy đủ điểm, từng thành phần `parts`, trọng số chuẩn hóa, mức ưu tiên khởi đầu, mức phạt ẩn sách và phiên bản phản hồi.
- `/admin/`, `/compare.html` (chỉ đọc), `/workflow/`, `/api/ml-hybrid/{user_id}`, `/api/home/{user_id}`, `/api/login`, `/api/runs*`, `/api/users/{user_id}/runs`: Tất cả đều qua middleware kiểm tra phiên quản trị trước khi mount static tại `/`.

Xem hướng dẫn cài đặt, chạy, demo và kiểm thử đầy đủ tại `../README.md`.
