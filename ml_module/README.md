# `ml_module` — Module Machine Learning & Lọc kết hợp (Hybrid Filtering)

Thư mục này triển khai **2 phương án song song** cho hệ thống gợi ý sách (Goodbooks-10k + `books_mapped.jsonl`), tách biệt khỏi `ucf.py` và `content_filtering.py` để dễ đánh giá đối chứng và tích hợp trực tiếp vào kiến trúc **K3**.

## 1. Cấu trúc module

* `base.py`: Interface chung `BaseRecommender` (`fit`, `attach_catalog`, `predict_rating`, `predict_batch`, `recommend(user_id, top_k)` trả về `{book_id, score, title, authors, reason}`).
* `data_loader.py`: Đọc `data/*.csv` và `books_mapped.jsonl`, lọc stop-tags/stop-genres, chuẩn hóa nhãn đồng nghĩa và tách tag ghép (`TAG_SYNONYMS`, `COMPOUND_TAGS`), chia tập `train / val / test` theo từng người dùng (chống rò rỉ dữ liệu), xây dựng ma trận TF-IDF (12.000 đặc trưng).
* `classic_models.py`: Phiên bản ma trận thưa (`scipy.sparse.csr_matrix`) của các thuật toán cơ sở:
  * `SparseUserCF` (User-Based CF)
  * `SparseItemCF` (Item-Based CF — Adjusted Cosine)
  * `ContentBasedModel` (TF-IDF + Cosine + hồ sơ trọng số)
* `ml_models.py` (**Phương án 1 — Model-Based Machine Learning**):
  * `BiasedMFModel`: Matrix Factorization có bias học qua PyTorch AdamW (lưu/tải `.npz`).
  * `XGBoostRecommender`: Trích xuất 13 đặc trưng `(user, book, interaction)` hoàn toàn từ `train_df` (`user_mean`, `book_mean`, `cbf_cosine`, `genre_affinity`, `author_match_count`, `svd_score`, ...).
  * `NCFRecommender`: Neural Collaborative Filtering (PyTorch NeuMF: GMF + MLP).
* `hybrid_models.py` (**Phương án 2 — Lọc kết hợp / Hybrid Filtering**):
  * `WeightedHybridRecommender`: Tổ hợp tuyến tính có trọng số tối ưu trên `val_df`.
  * `SwitchingHybridRecommender`: Chuyển mạch chiến lược theo số lượt chấm $n_u$ của độc giả (xử lý Cold-Start).
  * `CascadeHybridRecommender`: Lọc 2 tầng (`MF` lấy Top-100 ứng viên → `CBF` xếp hạng lại Top-K kèm giải thích).
  * `StackingHybridRecommender`: Meta-model `Ridge` học trọng số kết hợp các thuật toán cơ sở trên `val_df`.
* `evaluate.py`: Script benchmark chạy cùng lúc cả 10 mô hình trên 1 bộ chia chuẩn, xuất `RMSE`, `MAE`, `Precision@10`, `Recall@10`, `NDCG@10`, `HitRate@10`.

## 2. Cách cài đặt & chạy Benchmark

Chạy từ thư mục gốc `Recommendation_system/`:

```bash
# Cài đặt thư viện cần thiết cho ml_module
pip install -r ml_module/requirements.txt

# Chế độ nhanh (~2.000 người dùng) để kiểm thử & lấy số liệu nhanh
python -m ml_module.evaluate --mode quick

# Chế độ toàn bộ dữ liệu (53.424 người dùng, ~5.97 triệu ratings) + lưu checkpoint
python -m ml_module.evaluate --mode full --save-models
```

Kết quả được lưu tại `ml_module/benchmark_results.md` và `ml_module/benchmark_results.json`.

## 3. Tích hợp với kiến trúc K3 / Backend

Mọi mô hình đều kế thừa `BaseRecommender` và có cùng hàm gọi:

```python
recs = model.recommend(user_id=2043, top_k=10, exclude_seen=True)
# -> [{"book_id": ..., "score": ..., "title": ..., "authors": ..., "reason": ...}, ...]
```

Khi nạp lại checkpoint đã lưu (`.npz` của `BiasedMFModel` hoặc `.pt` của `NCFRecommender`), gọi thêm `model.attach_catalog(train_df, books_df)` để khôi phục `books_meta` và tập sách đã đọc `user_seen` trước khi gọi `recommend()`.
