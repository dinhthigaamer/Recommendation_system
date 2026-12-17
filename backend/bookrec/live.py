"""Read-only serving model. Only the current reader's profile is fitted per request."""
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.preprocessing import normalize


class Ranker:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as a:
            def matrix(k):
                return csr_matrix(tuple(a[k+p] for p in ("data", "indices", "indptr")),
                                  shape=tuple(a[k+"shape"]))
            self.R, self.B, self.S, self.X = map(matrix, "RBSX")
            self.ids, self.weights, self.Q = a["ids"], a["weights"], a["Q"]
            self.users = {int(u): i for i, u in enumerate(a["users"])}
            self.base = a["bias"] + float(a["mu"])
        self.cols = {int(b): i for i,b in enumerate(self.ids)}
        self.norm = normalize(self.R)
        self.pop = np.log1p(np.asarray(self.B.sum(axis=0)).ravel())
        self.pop /= max(1, self.pop.max())
        self.design = np.column_stack([np.ones(len(self.ids), dtype="f"), self.Q])

    def policy(self, n):
        if n == 0:
            return "start", np.zeros(4)
        if n < 5:
            return "content", np.array([0., 0., 0., 1.])
        if n < 20:
            return "early", np.array([.05, .15, .1, .7])
        return "full", self.weights

    def components(self, uid, ratings):
        cols = np.array([self.cols[b] for b in ratings])
        values = np.asarray(list(ratings.values()), dtype="f")
        avg = values.mean()
        residual = values - avg
        unit = residual / max(1e-8, np.linalg.norm(residual))
        common = self.B[:, cols].sum(axis=1).A1
        sim = self.norm[:, cols] @ unit
        sim *= np.minimum(common, 30)/30
        sim[common < 3] = 0
        if uid in self.users:
            sim[self.users[uid]] = 0
        near = np.flatnonzero(sim > 0)
        if near.size > 25:
            near = near[np.argpartition(sim[near], -25)[-25:]]
        ucf = np.full(len(self.ids), avg, dtype="f")
        if near.size:
            num = sim[near] @ self.R[near]
            den = sim[near] @ self.B[near]
            ucf += np.divide(num, den, out=np.zeros_like(num), where=den > 1e-8)
        selected = self.S[:, cols]
        den = selected.sum(axis=1).A1
        item = avg + np.divide(selected @ residual, den, out=np.zeros_like(den), where=den >= .5)

        # Ridge fold-in with a regularized intercept. Item parameters never change.
        A = self.design[cols]
        coef = np.linalg.solve(A.T @ A + np.eye(A.shape[1], dtype="f"), A.T @ (values-self.base[cols]))
        mf = self.base + self.design @ coef

        # Centering a single vote at its own mean would discard the sign.
        signals = values - 3 if len(values) < 5 or not residual.any() else residual
        profile = signals @ self.X[cols]
        profile /= max(1e-8, np.linalg.norm(profile))
        anchor = 3. if len(values) < 5 or not residual.any() else avg
        cbf = anchor + 2 * max(.5, values.std()) * (self.X @ profile)
        return np.clip(np.stack([ucf, item, mf, cbf]), 1., 5.)

    def score(self, uid, ratings, affinity=0., override=None):
        stage, weights = self.policy(len(ratings))
        prior = .65 * affinity + .35 * self.pop
        if override is not None:
            if not ratings:
                raise ValueError("Hồ sơ chưa có lượt đánh giá nào nên chưa thể thử trọng số tùy chỉnh.")
            weights = np.asarray(override, dtype=float)
            total_w = float(weights.sum()) if weights.shape == (4,) else 0.0
            if (weights.shape != (4,) or not np.isfinite(weights).all() or weights.min() < 0
                    or not np.isfinite(total_w) or total_w <= 0):
                raise ValueError("Trọng số phải gồm 4 số không âm hữu hạn và có tổng dương.")
            weights = weights / total_w
            stage = "manual"
        elif not ratings:
            return stage, weights, None, 1 + 4*prior
        parts = self.components(uid, ratings)
        total = weights @ parts
        if stage == "content":
            # Use a small prior to order ties, particularly after a 3-star vote.
            total = .9 * total + .1 * (1+4*prior)
        return stage, weights, parts, total

    def top(self, scores, excluded, mask=None, k=10):
        valid = np.ones(len(scores), dtype=bool) if mask is None else mask.copy()
        valid[[self.cols[b] for b in excluded if b in self.cols]] = False
        pick = np.flatnonzero(valid)
        # Descending score, then popularity, then ascending book ID.
        return pick[np.lexsort((self.ids[pick], -self.pop[pick], -scores[pick]))[:k]]
