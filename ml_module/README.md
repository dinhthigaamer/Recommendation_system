# Phiên bản v3

Bản v3 bổ sung `python -m ml_module.prepare_v3` để tạo ma trận phục vụ, đo ảnh hưởng khi bỏ từng nhánh và độ đa dạng. Chạy `python -m ml_module.cold_v3` để đánh giá lịch sử ngắn. Xem README gốc để biết thứ tự tái lập.

# Phân hệ dự đoán và xếp hạng

Xem README.md ở thư mục gốc để cài đặt và kiểm thử.

## Tái lập số liệu



Dừng server bằng Ctrl+C nếu cần. Quay lại thư mục gốc bằng `cd ..` khi đang ở backend. Các lệnh sau không gọi dịch vụ bên ngoài.

```bash
python -m pip install -r ml_module/requirements.txt
python -m ml_module.study
python -m ml_module.reader_case
```

- `study` chạy lại ba lần trên 2.000 độc giả mỗi lần (seed 42, 43, 44). Mỗi lần dùng cùng mẫu 150 độc giả cho các phương pháp. Kết quả thay thế các tệp quick tương ứng. Để giữ bản gốc, chạy trong một thư mục giải nén riêng.
- `ml_module/results/quick_42.json`, `quick_43.json`, `quick_44.json` lưu các chỉ số, danh sách từng người, độ phủ, số lượt trúng, khoảng bootstrap và độ bao phủ của tầng lấy 100 ứng viên. Khóa `study.without_label_mapping` ở seed 42 lưu phép thử tắt gộp đồng nghĩa và tách nhãn ghép. Lọc định dạng được giữ ở cả hai phía.
- `reader_case` in các danh sách cho #20507 cùng điểm kiểm thử nếu có. Để tạo biểu đồ từ JSON chạy `python -m ml_module.make_figure`, kết quả là quick_rank.pdf ở thư mục hiện tại.
- Để chạy riêng bảng chính 10 mô hình dùng `python -m ml_module.evaluate --mode quick`. Kết quả chính ghi vào `ml_module/benchmark_results.json` và `.md`. Những tệp này không có các phép kiểm bổ sung của study.
- Đánh giá RRF có giao thức riêng. Từ backend, chạy `python check_rrf.py`. Chương trình dựng SQLite tạm từ dữ liệu gốc, nạp trọng số cố định và chấm 300 độc giả validation với lịch sử ngắn, vừa, dài. Kết quả mới ở `rrf_reproduced.json`, bản đi kèm báo cáo ở `rrf_validation.json`.

