# `ml_module` — Module Machine Learning & Hybrid Filtering

Thư mục này triển khai độc lập các thuật toán gợi ý hướng **Machine Learning**, **Lọc kết hợp (Hybrid Filtering)** và bộ đánh giá đối chứng thống nhất trên tập Goodbooks-10k + `books_mapped.jsonl`.

Toàn bộ mã nguồn nằm gói gọn trong `ml_module/`, không chỉnh sửa các file hiện có (`ucf.py`, `content_filtering.py`, `app_demo/`, `data/`) để tránh xung đột khi merge.

## 1. Chức năng chính đã làm

1. **Chuẩn hóa dữ liệu & chống rò rỉ (`data_loader.py`):**
   * Hợp nhất `books.csv`, `tags.csv`, `book_tags.csv` và `books_mapped.jsonl`.
   * Lọc stop-tags/stop-genres, chuẩn hóa từ đồng nghĩa và tách tag ghép (`TAG_SYNONYMS`, `COMPOUND_TAGS`), tạo ma trận TF-IDF 12.000 chiều.
   * Chia tập `train / val / test` (80/10/10) phân tầng theo từng người dùng.
2. **Interface thống nhất chuẩn K3 (`base.py`):**
   * Lớp cơ sở `BaseRecommender` thống nhất `fit`, `attach_catalog`, `predict_rating`, `predict_batch`, `score_all_items` và `recommend(user_id, top_k)` trả về `{book_id, score, title, authors, reason}`.
3. **3 nhóm thuật toán (tổng 10 mô hình):**
   * **Classic Baselines (`classic_models.py`):** Bản ma trận thưa (`csr_matrix`) cho `SparseUserCF`, `SparseItemCF` (Adjusted Cosine), `ContentBasedModel` (TF-IDF + hồ sơ trọng số) để chạy chung benchmark và làm đầu vào cho Hybrid.
   * **Track 1 — Model-Based ML (`ml_models.py`):** `BiasedMFModel` (PyTorch, `.npz`), `XGBoostRecommender` (13 đặc trưng user/item/interaction + early stopping trên `val`, `.pkl`), `NCFRecommender` (PyTorch NeuMF: GMF + MLP, `.pt`).
   * **Track 2 — Hybrid Filtering (`hybrid_models.py`):** `WeightedHybridRecommender` (tổ hợp tuyến tính tối ưu trên `val`), `SwitchingHybridRecommender` (xử lý cold-start theo số lượt chấm $n_u$), `CascadeHybridRecommender` (lọc 2 tầng MF → CBF), `StackingHybridRecommender` (meta-model Ridge trên `val`).
4. **Đánh giá đối chứng (`evaluate.py`):**
   * Đo đồng thời cả 10 mô hình trên cùng bộ chia với 6 chỉ số: `RMSE`, `MAE`, `Precision@10`, `Recall@10`, `NDCG@10`, `HitRate@10`.

## 2. Các file chính trong `ml_module/`

* `base.py` — Lớp cơ sở `BaseRecommender`
* `data_loader.py` — Tiền xử lý metadata, chuẩn hóa tag/genre, chia `train/val/test`, dựng TF-IDF
* `classic_models.py` — `SparseUserCF`, `SparseItemCF`, `ContentBasedModel`
* `ml_models.py` — `BiasedMFModel`, `XGBoostRecommender`, `NCFRecommender`
* `hybrid_models.py` — `Weighted`, `Switching`, `Cascade`, `Stacking` Hybrid
* `evaluate.py` — Script chạy benchmark & xuất báo cáo
* `requirements.txt`, `benchmark_results.md`, `benchmark_results.json`

## 3. Cách cài đặt & chạy nhanh

Chạy từ thư mục gốc `Recommendation_system/`:

```bash
# Cài đặt thư viện cần thiết cho ml_module
pip install -r ml_module/requirements.txt

# Chạy benchmark nhanh (~2.000 người dùng)
python -m ml_module.evaluate --mode quick

# Chạy toàn bộ dữ liệu (53.424 người dùng, ~5.97 triệu ratings) + lưu checkpoint
python -m ml_module.evaluate --mode full --save-models
```

Kết quả được lưu tại `ml_module/benchmark_results.md` và `ml_module/benchmark_results.json`.

## 4. Tích hợp với kiến trúc K3 / Backend

```python
recs = model.recommend(user_id=2043, top_k=10, exclude_seen=True)
# -> [{"book_id": ..., "score": ..., "title": ..., "authors": ..., "reason": ...}, ...]
```

Khi nạp lại checkpoint đã lưu (`.npz` của `BiasedMFModel` hoặc `.pt` của `NCFRecommender`), gọi thêm `model.attach_catalog(train_df, books_df)` để khôi phục `books_meta` và `user_seen` trước khi gọi `recommend()`.
