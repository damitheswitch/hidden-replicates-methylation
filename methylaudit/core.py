"""Core of methylaudit: nearest-neighbour copy detection between train and test methylation sets."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

KEEP_SCORES_BYTES = 5e8  # audit() scores pairs once, not twice, below this matrix size
DEFAULT_EDGES = np.round(np.arange(0.990, 1.00001, 0.0005), 4)


# ----------------------------------------------------------------------------- correlation
def _standardize(X: np.ndarray) -> np.ndarray:
    Z = X - X.mean(1, keepdims=True)
    Z /= np.linalg.norm(Z, axis=1, keepdims=True) + 1e-9
    return Z


def _score_blocks(Xtr, Xte, min_joint=1000, chunk=None, approx_impute=False):
    """Yield (first test row, correlation block, joint-count block or None).

    Ineligible pairs score -inf. The count is None when no value is missing."""
    Xtr = np.asarray(Xtr, np.float32)
    Xte = np.asarray(Xte, np.float32)
    if Xtr.ndim != 2 or Xte.ndim != 2 or Xtr.shape[1] != Xte.shape[1] or not len(Xtr):
        raise ValueError(
            "inputs require nonempty two-dimensional training rows and aligned features"
        )
    n_tr, p = Xtr.shape
    n_te = Xte.shape[0]
    if min_joint < 2 or p < min_joint:
        raise ValueError("insufficient aligned features for min_joint")
    chunk = chunk or int(max(16, min(512, 2e7 // max(n_tr, 1))))
    has_nan = bool(
        np.isnan(Xte).any()
        or any(np.isnan(Xtr[i : i + 2048]).any() for i in range(0, n_tr, 2048))
    )
    if has_nan and approx_impute:
        with np.errstate(all="ignore"):
            mu = np.nan_to_num(np.nanmean(Xtr, 0), nan=0.5).astype(np.float32)
        Xtr = np.where(np.isnan(Xtr), mu, Xtr)
        Xte = np.where(np.isnan(Xte), mu, Xte)
        has_nan = False
    if not has_nan:
        Z = np.empty((n_tr, p), np.float32)  # blockwise: Xtr may be a memmap
        for i in range(0, n_tr, 2048):
            Z[i : i + 2048] = _standardize(np.asarray(Xtr[i : i + 2048]))
        flat = np.linalg.norm(Z, axis=1) < 1e-8
        for i in range(0, n_te, chunk):
            block = Xte[i : i + chunk]
            S = _standardize(block) @ Z.T
            S[:, flat] = -np.inf
            S[np.std(block, axis=1) < 1e-8, :] = -np.inf
            yield i, S, None
        return
    Ms = (~np.isnan(Xtr)).astype(np.float32)
    mu = np.float32(
        np.nanmean(Xtr)
    )  # one global shift (r is shift-invariant; limits cancellation)
    Xs = np.where(Ms > 0, Xtr - mu, 0).astype(np.float32)
    Xs2 = Xs * Xs
    for i in range(0, n_te, chunk):
        blk = Xte[i : i + chunk]
        Mt = (~np.isnan(blk)).astype(np.float32)
        Xt = np.where(Mt > 0, blk - mu, 0).astype(np.float32)
        n = Mt @ Ms.T
        sx = Xt @ Ms.T
        sy = Mt @ Xs.T
        sxx = (Xt * Xt) @ Ms.T
        syy = Mt @ Xs2.T
        sxy = Xt @ Xs.T
        vx = n * sxx - sx * sx
        vy = n * syy - sy * sy
        S = (n * sxy - sx * sy) / np.sqrt(np.maximum(vx * vy, 1e-12))
        S[(n < min_joint) | (vx <= 1e-10) | (vy <= 1e-10) | ~np.isfinite(S)] = -np.inf
        yield i, S, n


def best_matches(
    Xtr, Xte, min_joint=1000, chunk=None, approx_impute=False, *, blocks=None
):
    """Find the best training profile for each test profile by Pearson correlation.

    Xtr, Xte: sample-by-CpG matrices. min_joint: minimum shared observations.
    chunk: test rows per block. approx_impute: use training means for missing values.
    blocks: correlation blocks already computed for the same inputs.
    Returns arrays of correlations, training row indices, and joint feature counts."""
    n_te = len(Xte)
    r = np.full(n_te, np.nan, np.float32)
    idx = np.full(n_te, -1, np.int64)
    nj = np.zeros(n_te, np.int64)
    if blocks is None:
        blocks = _score_blocks(Xtr, Xte, min_joint, chunk, approx_impute)
    for i, S, n in blocks:
        j = S.argmax(1)
        a = np.arange(len(j))
        v = S[a, j]
        ok = np.isfinite(v)
        r[i : i + len(j)] = np.where(ok, v, np.nan)
        idx[i : i + len(j)] = np.where(ok, j, -1)
        nj[i : i + len(j)] = np.where(ok, np.shape(Xtr)[1] if n is None else n[a, j], 0)
    return np.clip(r, -1, 1), idx, nj


# ----------------------------------------------------------------------------- calibration
def concordance_curve(
    r,
    dage,
    edges=DEFAULT_EDGES,
    age_tol=0.5,
    n_perm=200,
    seed=0,
    age_match=None,
    age_test=None,
):
    """Calculate age concordance by correlation bin.

    r, dage: correlations and age differences. edges: correlation-bin edges.
    age_tol: age agreement tolerance. n_perm, seed: permutation count and seed.
    age_match, age_test: paired ages for permutation estimates.
    Returns a DataFrame of counts, concordance, and permutation rates."""
    rng = np.random.default_rng(seed)
    lo = np.concatenate([[-np.inf], edges])
    hi = np.concatenate([edges, [np.inf]])
    r = np.asarray(r, float)
    dage = np.asarray(dage, float)
    ok = np.isfinite(dage) & np.isfinite(r)
    conc = ok & (np.abs(np.where(ok, dage, 0)) < age_tol)
    chance = np.full(len(lo), np.nan)
    if age_match is not None and ok.sum() > 1:
        am = np.asarray(age_match, float)[ok]
        at = np.asarray(age_test, float)[ok]
        b = np.searchsorted(lo, r[ok], side="right") - 1
        hits = np.zeros(len(lo))
        cnt = np.bincount(b, minlength=len(lo)).astype(float)
        for _ in range(n_perm):
            hits += np.bincount(
                b,
                weights=(np.abs(at - am[rng.permutation(len(am))]) < age_tol),
                minlength=len(lo),
            )
        with np.errstate(invalid="ignore", divide="ignore"):
            chance = hits / (cnt * n_perm)
    rows = []
    for k, (l, h) in enumerate(zip(lo, hi)):
        sel = np.isfinite(r) & (r >= l) & (r < h)
        nw = int((sel & ok).sum())
        nc = int((sel & conc).sum())
        rows.append(
            dict(
                bin_lo=l,
                bin_hi=h,
                n=int(sel.sum()),
                n_with_age=nw,
                n_concordant=nc,
                frac_concordant=nc / nw if nw else np.nan,
                chance_rate=chance[k],
            )
        )
    return pd.DataFrame(rows)


def calibrate_threshold(curve: pd.DataFrame, target=0.9):
    """Select the lowest bin edge meeting the concordance target in all higher nonempty bins.

    curve: concordance DataFrame. target: minimum concordance.
    Returns the threshold as a float, or None if no threshold qualifies."""
    c = curve[np.isfinite(curve.bin_lo)].reset_index(drop=True)
    thr = None
    for k in range(len(c) - 1, -1, -1):
        if c.n_with_age[k] == 0:
            continue
        if c.frac_concordant[k] >= target:
            thr = float(c.bin_lo[k])
        else:
            break
    return thr


# ----------------------------------------------------------------------------- result + audit
@dataclass
class AuditResult:
    matches: pd.DataFrame
    curve: pd.DataFrame
    threshold: float
    calibrated: bool
    chance_rate: float
    dataset_counts: pd.DataFrame
    split: dict
    params: dict = field(default_factory=dict)
    train_datasets: pd.Series | None = None
    shared_barcodes: pd.DataFrame | None = None

    def summary(self) -> dict:
        """Summarize the audit result.

        Returns a dictionary of counts, threshold, and parameters."""
        m = self.matches
        return dict(
            n_test=len(m),
            n_copies=int(m.is_copy.sum()),
            n_exact=int(m.exact.sum()),
            n_mutual_nn=int(m.is_mutual_nn.sum()),
            n_shared_barcode_pairs=None
            if self.shared_barcodes is None
            else len(self.shared_barcodes),
            threshold=self.threshold,
            threshold_calibrated=self.calibrated,
            chance_concordance=self.chance_rate,
            **self.params,
        )


def audit(
    train_betas,
    test_betas,
    train_meta=None,
    test_meta=None,
    *,
    age_col="age",
    dataset_col="dataset",
    min_joint=1000,
    age_tol=0.5,
    target_concordance=0.9,
    edges=DEFAULT_EDGES,
    fallback_threshold=0.9975,
    exact_tol=1e-6,
    chunk=None,
    approx_impute=False,
    n_perm=200,
    seed=0,
    barcode_col="barcode",
) -> AuditResult:
    """Audit test samples for candidate profile matches to training samples.

    train_betas, test_betas: CpG-by-sample DataFrames. train_meta, test_meta:
    optional sample-indexed metadata. age_col, dataset_col: metadata column names.
    min_joint: minimum joint CpGs. age_tol, target_concordance, edges: calibration
    settings. fallback_threshold: threshold when calibration fails. exact_tol:
    numerical equality tolerance. chunk: test rows per block. approx_impute:
    fill missing values with training means. n_perm, seed: permutation settings.
    barcode_col: optional metadata column holding Sentrix chip and position.
    Returns an AuditResult. Its matches table gives, for every test sample, the nearest
    training sample with r, margin over the runner-up, reverse rank and mutual status;
    same_barcode when both tables have barcodes; and SNP-probe concordance when both
    matrices hold rs probes. The historical is_copy field applies the correlation
    threshold only. It misses many reprocessed copies, so screen by rank and margin."""
    if train_betas.index.has_duplicates or test_betas.index.has_duplicates:
        raise ValueError("feature identifiers must be unique")
    if train_betas.columns.has_duplicates or test_betas.columns.has_duplicates:
        raise ValueError(
            "sample identifiers must be unique within each matrix; use composite keys"
        )
    cpgs = train_betas.index.intersection(test_betas.index)
    if len(cpgs) < min_joint:
        raise ValueError(f"only {len(cpgs)} shared CpGs (< min_joint={min_joint})")
    Xtr = train_betas.loc[cpgs].to_numpy(np.float32).T
    Xte = test_betas.loc[cpgs].to_numpy(np.float32).T
    tr_ids = np.asarray(train_betas.columns)
    te_ids = np.asarray(test_betas.columns)
    blocks = None
    if 4 * len(tr_ids) * len(te_ids) <= KEEP_SCORES_BYTES:
        blocks = list(_score_blocks(Xtr, Xte, min_joint, chunk, approx_impute))
    r, idx, nj = best_matches(Xtr, Xte, min_joint, chunk, approx_impute, blocks=blocks)

    def col(meta, ids, name):
        isage = name == age_col
        if meta is None or name not in meta.columns:
            return np.full(
                len(ids), np.nan if isage else None, dtype=float if isage else object
            )
        return meta.reindex(ids)[name].to_numpy(float if isage else object)

    ok = idx >= 0
    j = np.where(ok, idx, 0)
    age_te = col(test_meta, te_ids, age_col)
    age_tr = np.where(ok, col(train_meta, tr_ids, age_col)[j], np.nan)
    ds_te = col(test_meta, te_ids, dataset_col)
    ds_tr = np.where(ok, col(train_meta, tr_ids, dataset_col)[j], None)
    exact = np.zeros(len(te_ids), bool)
    for i in np.where(ok)[0]:
        a, b = Xte[i], Xtr[j[i]]
        both = ~(np.isnan(a) | np.isnan(b))
        exact[i] = (
            both.sum() >= min_joint
            and np.abs(a[both].astype(np.float64) - b[both]).max() < exact_tol
        )

    curve = concordance_curve(
        r,
        np.abs(age_te - age_tr),
        np.asarray(edges, float),
        age_tol,
        n_perm,
        seed,
        age_tr,
        age_te,
    )
    thr = calibrate_threshold(curve, target_concordance)
    calibrated = thr is not None
    if not calibrated:
        thr = float(fallback_threshold)
    ev = curve[curve.n_with_age > 0]
    chance = (
        float(np.nansum(ev.chance_rate * ev.n_with_age) / ev.n_with_age.sum())
        if len(ev)
        else np.nan
    )

    m = pd.DataFrame(
        dict(
            test_id=te_ids,
            test_dataset=ds_te,
            best_train_id=np.where(ok, tr_ids[j], None),
            train_dataset=ds_tr,
            r=r,
            n_joint=nj,
            test_age=age_te,
            train_age=age_tr,
            delta_age=age_te - age_tr,
            exact=exact,
        )
    ).set_index("test_id")
    m["is_copy"] = (m.r >= thr) | m.exact
    from .evidence import parse_sentrix, shared_barcodes, snp_concordance
    from .ranking import rank_evidence

    ranks = rank_evidence(Xtr, Xte, idx, min_joint, chunk, approx_impute, blocks=blocks)
    for c in ranks:
        m[c] = ranks[c].array
    shared = None
    if all(t is not None and barcode_col in t.columns for t in (train_meta, test_meta)):
        tr_b = pd.DataFrame({barcode_col: train_meta[barcode_col].reindex(tr_ids)})
        te_b = pd.DataFrame({barcode_col: test_meta[barcode_col].reindex(te_ids)})
        shared = shared_barcodes(tr_b, te_b, barcode_col)
        p, q = parse_sentrix(tr_b[barcode_col]), parse_sentrix(te_b[barcode_col])
        m["same_barcode"] = pd.array(
            [
                pd.NA
                if not ok[i] or q[i] is None or p[j[i]] is None
                else q[i] == p[j[i]]
                for i in range(len(te_ids))
            ],
            dtype="boolean",
        )
    if any(str(c).startswith("rs") for c in cpgs):
        snp = snp_concordance(train_betas, test_betas, m.best_train_id, te_ids)
        for c in snp:
            m[c] = snp[c].to_numpy()
    counts = (
        m.assign(test_dataset=m.test_dataset.fillna("(all)"))
        .groupby("test_dataset")
        .agg(
            n_test=("r", "size"), n_copies=("is_copy", "sum"), n_exact=("exact", "sum")
        )
    )
    counts["frac_copies"] = counts.n_copies / counts.n_test
    split = dict(
        test_keep=m.index[~m.is_copy].tolist(),
        test_drop=m.index[m.is_copy].tolist(),
        train_drop_alternative=sorted(
            m.best_train_id[m.is_copy].dropna().unique().tolist()
        ),
    )
    params = dict(
        min_joint=min_joint,
        age_tol=age_tol,
        target_concordance=target_concordance,
        n_shared_cpgs=len(cpgs),
        approx_impute=approx_impute,
        n_train=len(tr_ids),
    )
    return AuditResult(
        m,
        curve,
        thr,
        calibrated,
        chance,
        counts,
        split,
        params,
        pd.Series(col(train_meta, tr_ids, dataset_col), index=tr_ids),
        shared,
    )
