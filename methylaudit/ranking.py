"""Ranking evidence: runner-up margin and reverse rank for each best match."""

import numpy as np
import pandas as pd

from .core import _score_blocks


def rank_evidence(
    Xtr, Xte, idx, min_joint=1000, chunk=None, approx_impute=False, *, blocks=None
):
    """Describe how distinctive each test profile's best training match is.

    Xtr, Xte: sample-by-CpG matrices. idx: best training row per test row (-1 for none),
    as returned by best_matches. blocks: correlation blocks already computed for the
    same inputs; without them every pair is scored again. Other arguments as in best_matches.
    Returns a DataFrame with r_second (next-best training correlation), margin
    (best minus next-best; missing with fewer than two eligible training profiles),
    reverse_rank (rank of the test profile among all test profiles for its matched
    training profile; ties share the better rank) and is_mutual_nn (reverse_rank 1).
    These columns order candidates for review. They are not a decision rule."""
    idx = np.asarray(idx)
    n = len(idx)
    best = np.full(n, np.nan)
    second = np.full(n, np.nan)
    rev = np.full(n, np.nan)
    ok = idx >= 0
    uniq, pos = np.unique(idx[ok], return_inverse=True)
    col = np.full(n, -1)
    col[ok] = pos
    sub = np.empty((n, len(uniq)), np.float32)
    if blocks is None:
        blocks = _score_blocks(Xtr, Xte, min_joint, chunk, approx_impute)
    for start, S, _ in blocks:
        stop = start + len(S)
        sub[start:stop] = S[:, uniq]
        top = (
            np.sort(np.partition(S, -2, axis=1)[:, -2:], axis=1)
            if S.shape[1] > 1
            else S
        )
        best[start:stop] = top[:, -1]
        if S.shape[1] > 1:
            second[start:stop] = top[:, 0]
    second[~np.isfinite(second) | ~ok] = np.nan
    for i in np.where(ok)[0]:
        c = sub[:, col[i]]
        rev[i] = 1 + np.count_nonzero(c > c[i])
    return pd.DataFrame(
        {
            "r_second": np.clip(second, -1, 1),
            "margin": best - second,
            "reverse_rank": pd.array(
                [int(v) if np.isfinite(v) else pd.NA for v in rev], dtype="Int64"
            ),
            "is_mutual_nn": rev == 1,
        }
    )
