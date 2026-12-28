"""Repeatable nearest-neighbour lists.

The float32 pass only shortlists. Shortlisted pairs are scored again in float64, rounded
to 9 decimals and ordered by correlation, then identifier, so that block size, thread
count and tied duplicates cannot change the result."""

import numpy as np
import pandas as pd

GUARD = 1e-5  # wider than the float32 scoring error: 2.6e-6 at 400,000 CpGs, below 1e-6 at 5,000


def _complete(X):
    """Rows without a missing value."""
    out = np.empty(len(X), bool)
    for i in range(0, len(X), 1024):
        out[i : i + 1024] = np.isfinite(X[i : i + 1024]).all(1)
    return out


class Scorer:
    """Pairwise-complete Pearson r in float64, with work arrays kept between calls.

    Allocating them for every record took most of the run time. Sums use einsum, not BLAS:
    a BLAS sum can change with the thread count. A pair is scored the same way whatever
    else is in the call, so block size cannot matter."""

    def __init__(self, p):
        self.step = min(64, max(1, 2**17 // max(p, 1)))  # work arrays stay in the cache
        self.work = np.empty((3, self.step, p))
        self.x = np.empty(p)

    def __call__(self, x, Y, rows, full_x, full_y):
        """x: one profile. rows: rows of Y to score. full_x, full_y: no value is missing."""
        r = np.empty(len(rows))
        self.x[:] = x
        x = self.x
        seen = None
        with np.errstate(invalid="ignore", divide="ignore"):
            if full_x:
                a = x - x.mean()
                saa = np.einsum("i,i->", a, a)
            for want in (True, False):
                at = np.where((full_y[rows] & full_x) == want)[0]
                if not want and len(at):
                    seen = np.isfinite(x)
                for k in range(0, len(at), self.step):
                    q = at[k : k + self.step]
                    A, B, ok = (w[: len(q)] for w in self.work)
                    for t, j in enumerate(rows[q]):
                        B[t] = Y[j]
                    if want:
                        B -= B.mean(1)[:, None]
                        sab = np.einsum("j,ij->i", a, B)
                        r[q] = sab / np.sqrt(saa * np.einsum("ij,ij->i", B, B))
                        continue
                    np.multiply(np.isfinite(B), seen, out=ok)  # 1 where both are observed
                    gap = ok == 0
                    A[:] = x
                    n = ok.sum(1)
                    for Z in (A, B):
                        Z[gap] = 0
                        Z -= (Z.sum(1) / n)[:, None]
                        Z[gap] = 0
                    saa_, sbb = np.einsum("ij,ij->i", A, A), np.einsum("ij,ij->i", B, B)
                    r[q] = np.einsum("ij,ij->i", A, B) / np.sqrt(saa_ * sbb)
        return np.round(np.clip(r, -1, 1), 9)


def _ordered(r, ids, k):
    good = np.where(np.isfinite(r))[0]
    return good[np.lexsort((ids[good], -r[good]))][:k]


def neighbor_lists(Xtr, Xte, tr_ids, te_ids, blocks, top_k):
    """blocks: callable returning the score blocks. Returns (forward, backward, reverse_rank).

    forward: for each test row, arrays of training rows and r, best first.
    backward: the same for each training row against the test rows.
    reverse_rank: rank of each test row for its best training row; equal r shares a rank."""
    tr_ids, te_ids = np.asarray(tr_ids, str), np.asarray(te_ids, str)
    n_tr, n_te = len(tr_ids), len(te_ids)
    k, kb = min(top_k, n_tr), min(top_k, n_te)
    full_tr, full_te = _complete(Xtr), _complete(Xte)
    rescore = Scorer(Xtr.shape[1])
    forward = [None] * n_te
    column_top = np.full((n_tr, kb), -np.inf, np.float32)
    for start, S, _ in blocks():
        kth = np.partition(S, n_tr - k, axis=1)[:, n_tr - k]
        for i, row in enumerate(S):
            c = np.where(np.isfinite(row) & (row >= kth[i] - GUARD))[0]
            r = rescore(Xte[start + i], Xtr, c, full_te[start + i], full_tr)
            o = _ordered(r, tr_ids[c], k)
            forward[start + i] = (c[o], r[o])
        both = np.hstack([column_top, S.T])
        column_top = np.partition(both, both.shape[1] - kb, axis=1)[:, -kb:]
    limit = column_top.min(1) - GUARD
    best = np.array([f[0][0] if len(f[0]) else -1 for f in forward])
    used, position = np.unique(best[best >= 0], return_inverse=True)
    column = np.full(n_te, -1)
    column[best >= 0] = position
    scores = np.empty((len(used), n_te), np.float32)
    rows, cols = [], []
    for start, S, _ in blocks():
        scores[:, start : start + len(S)] = S[:, used].T
        a, b = np.where(np.isfinite(S) & (S >= limit))
        rows.append(a + start)
        cols.append(b)
    rows, cols = np.concatenate(rows), np.concatenate(cols)
    order = np.argsort(cols, kind="stable")
    cuts = np.searchsorted(cols[order], np.arange(n_tr + 1))
    backward = []
    for j in range(n_tr):
        c = rows[order[cuts[j] : cuts[j + 1]]]
        r = rescore(Xtr[j], Xte, c, full_tr[j], full_te)
        o = _ordered(r, te_ids[c], kb)
        backward.append((c[o], r[o]))
    reverse = np.full(n_te, -1)
    for i in np.where(best >= 0)[0]:
        c = scores[column[i]]
        near = np.where(np.abs(c - c[i]) <= GUARD)[0]
        ahead = np.count_nonzero(c > c[i]) - np.count_nonzero(c[near] > c[i])
        if len(near) > 1:
            r = rescore(Xtr[best[i]], Xte, near, full_tr[best[i]], full_te)
            ahead += np.count_nonzero(r > r[near == i])
        reverse[i] = 1 + ahead
    return forward, backward, reverse


def neighbor_table(lists, left_ids, right_ids, left, right, X, Y, exact_tol):
    """Long table of neighbour lists with rank, r, gap to the best, joint CpGs and equality."""
    p = X.shape[1]
    sizes = np.array([len(c) for c, _ in lists], int)
    i = np.repeat(np.arange(len(lists)), sizes)
    j = np.concatenate([c for c, _ in lists]).astype(int)
    r = np.concatenate([v for _, v in lists]).astype(float)
    top = np.repeat([v[0] if len(v) else np.nan for _, v in lists], sizes)
    rank = np.arange(len(i)) - np.repeat(np.cumsum(sizes) - sizes, sizes) + 1
    n = np.full(len(i), p, np.int64)
    full_x, full_y = _complete(X), _complete(Y)
    cuts = np.append(0, np.cumsum(sizes))
    for a in range(len(lists)):
        s = slice(cuts[a], cuts[a + 1])
        if sizes[a] and not (full_x[a] and full_y[j[s]].all()):
            n[s] = (np.isfinite(X[a]) & np.isfinite(Y[j[s]])).sum(1)
    exact = np.zeros(len(i), bool)
    for q in np.where(r > 0.9999)[0]:  # equal profiles always correlate above this
        d = np.abs(X[i[q]].astype(np.float64) - Y[j[q]])
        exact[q] = np.nanmax(d) < exact_tol
    return pd.DataFrame(
        {
            left: np.asarray(left_ids)[i],
            "rank": rank,
            right: np.asarray(right_ids)[j],
            "r": r,
            "gap_to_best": np.round(top - r, 9),
            "n_joint": n,
            "joint_fraction": n / p,
            "exact": exact,
        }
    )
