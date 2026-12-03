# Benchmark Results (`mode=quick`)

- **Split:** Train `179,823` | Val `21,345` | Test `21,345`
- **Ranking eval users:** `150` (cutoff `K=10`, relevant `rating >= 4.0`)

| Track | Model | RMSE | MAE | Precision@10 | Recall@10 | NDCG@10 | HitRate@10 | Fit (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Classic Baselines | UCF | 0.9437 | 0.7198 | 0.0047 | 0.0059 | 0.0049 | 0.0467 | 0.74 |
| Classic Baselines | Item-CF | 0.8667 | 0.6496 | 0.0213 | 0.0317 | 0.0248 | 0.1800 | 3.44 |
| Classic Baselines | CBF | 0.8539 | 0.6568 | 0.0527 | 0.0716 | 0.0806 | 0.3800 | 1.51 |
| Track 1 (ML) | BiasedMF | 1.0215 | 0.7847 | 0.0080 | 0.0098 | 0.0128 | 0.0800 | 7.96 |
| Track 1 (ML) | XGBoost | 0.8376 | 0.6370 | 0.0347 | 0.0509 | 0.0500 | 0.3000 | 15.82 |
| Track 1 (ML) | NCF | 0.8738 | 0.6916 | 0.0027 | 0.0033 | 0.0049 | 0.0267 | 4.30 |
| Track 2 (Hybrid) | WeightedHybrid | 0.8447 | 0.6498 | 0.0613 | 0.0844 | 0.0933 | 0.3867 | 18.18 |
| Track 2 (Hybrid) | SwitchingHybrid | 0.9065 | 0.7004 | 0.0387 | 0.0507 | 0.0556 | 0.2733 | 0.82 |
| Track 2 (Hybrid) | CascadeHybrid | 0.9284 | 0.7211 | 0.0167 | 0.0192 | 0.0268 | 0.1467 | 0.82 |
| Track 2 (Hybrid) | StackingHybrid | 0.8434 | 0.6473 | 0.0580 | 0.0814 | 0.0885 | 0.3933 | 2.35 |

## Learned Hybrid & ML Diagnostics
- **WeightedHybrid weights:** `{'UCF': 0.1, 'Item-CF': 0.3, 'MF': 0.1, 'CBF': 0.5}`
- **StackingHybrid Ridge weights:** `{'UCF': 0.1501, 'Item-CF': 0.2797, 'MF': 0.1139, 'CBF': 0.5311, 'intercept': -0.3136}`
- **XGBoost feature importances:** `{'cbf_cosine': 0.4691, 'genre_affinity': 0.174, 'svd_score': 0.1109, 'user_mean': 0.0598, 'book_mean': 0.0517, 'author_match_count': 0.0422, 'user_std': 0.0367, 'book_std': 0.0249, 'book_count': 0.0083, 'log_ratings_count': 0.0072, 'user_count': 0.0067, 'num_pages': 0.0051, 'pub_year': 0.0034}`

## Sample Top-5 Recommendations (User `#2043`)

### XGBoost
1. **The Last Olympian (Percy Jackson and the Olympians, #5)** (Rick Riordan) — `4.699★` — _Điểm dự đoán 4.70★ từ mô hình XGBoost_
2. **The Mark of Athena (The Heroes of Olympus, #3)** (Rick Riordan) — `4.687★` — _Điểm dự đoán 4.69★ từ mô hình XGBoost_
3. **The Battle of the Labyrinth (Percy Jackson and the Olympians, #4)** (Rick Riordan) — `4.681★` — _Điểm dự đoán 4.68★ từ mô hình XGBoost_
4. **Percy Jackson and the Sword of Hades (Percy Jackson and the Olympians, #4.5)** (Rick Riordan) — `4.680★` — _Điểm dự đoán 4.68★ từ mô hình XGBoost_
5. **Vampire Knight, Vol. 4 (Vampire Knight, #4)** (Matsuri Hino, Nancy Thistlethwaite) — `4.679★` — _Điểm dự đoán 4.68★ từ mô hình XGBoost_

### WeightedHybrid
1. **The Battle of the Labyrinth (Percy Jackson and the Olympians, #4)** (Rick Riordan) — `4.601★` — _Lai có trọng số (CBF:0.50, Item-CF:0.30, UCF:0.10) · 4.60★_
2. **The Last Olympian (Percy Jackson and the Olympians, #5)** (Rick Riordan) — `4.534★` — _Lai có trọng số (CBF:0.50, Item-CF:0.30, UCF:0.10) · 4.53★_
3. **Cardcaptor Sakura: Master of the Clow, Vol. 1 (Cardcaptor Sakura, #7)** (Clamp) — `4.433★` — _Lai có trọng số (CBF:0.50, Item-CF:0.30, UCF:0.10) · 4.43★_
4. **Shugo Chara!, Vol. 1: Who Do You Want to Be?** (Peach-Pit) — `4.389★` — _Lai có trọng số (CBF:0.50, Item-CF:0.30, UCF:0.10) · 4.39★_
5. **The Lost Hero (The Heroes of Olympus, #1)** (Rick Riordan) — `4.378★` — _Lai có trọng số (CBF:0.50, Item-CF:0.30, UCF:0.10) · 4.38★_

### CascadeHybrid
1. **Half-Blood (Covenant, #1)** (Jennifer L. Armentrout) — `4.719★` — _Cascade (MF->CBF): Khớp nội dung & thể loại (Fantasy, Mythology, Paranormal) · 4.72★_
2. **Graceling (Graceling Realm, #1)** (Kristin Cashore) — `4.710★` — _Cascade (MF->CBF): Khớp nội dung & thể loại (Adventure, Fantasy, Fiction) · 4.71★_
3. **Clockwork Angel (The Infernal Devices, #1)** (Cassandra Clare) — `4.709★` — _Cascade (MF->CBF): Khớp nội dung & thể loại (Fantasy, Historical Fiction, Paranormal) · 4.71★_
4. **Throne of Glass (Throne of Glass, #1)** (Sarah J. Maas) — `4.704★` — _Cascade (MF->CBF): Khớp nội dung & thể loại (Fantasy, Fiction, Magic) · 4.70★_
5. **The Warrior Heir (The Heir Chronicles, #1)** (Cinda Williams Chima) — `4.704★` — _Cascade (MF->CBF): Khớp nội dung & thể loại (Fantasy, Fiction, Magic) · 4.70★_
