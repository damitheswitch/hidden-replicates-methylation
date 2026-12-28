"""Core of methylaudit: nearest-neighbour copy detection between train and test methylation sets."""

from __future__ import annotations

import warnings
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


def _flat(X):
    """Rows whose observed values span less than 1e-6, or that have none: no correlation exists."""
    out = np.empty(len(X), bool)
    for i in range(0, len(X), 2048):
        b = np.asarray(X[i : i + 2048])
        span = np.fmax.reduce(b, 1) - np.fmin.reduce(b, 1)
        out[i : i + 2048] = ~(span >= 1e-6)
    return out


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
    flat_tr, flat_te = _flat(Xtr), _flat(Xte)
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
        for i in range(0, n_te, chunk):
            block = Xte[i : i + chunk]
            S = _standardize(block) @ Z.T
            S[:, flat_tr] = -np.inf
            S[flat_te[i : i + chunk]] = -np.inf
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
        S[:, flat_tr] = -np.inf
        S[flat_te[i : i + chunk]] = -np.inf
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


def calibrate_threshold(
    curve: pd.DataFrame, target=0.9, min_pairs=20, max_chance=0.5
):
    """Select the lowest bin edge meeting the concordance target in all higher nonempty bins.

    curve: concordance DataFrame. target: minimum concordance. min_pairs: aged pairs a bin
    needs before it can set the threshold. max_chance: bins whose ages agree by chance at
    this rate or more carry no information, and end the search.
    Returns the threshold as a float, or None if no threshold qualifies."""
    c = curve[np.isfinite(curve.bin_lo)].reset_index(drop=True)
    thr = None
    for k in range(len(c) - 1, -1, -1):
        if c.n_with_age[k] == 0:
            continue
        if c.frac_concordant[k] < target or c.chance_rate[k] >= max_chance:
            break
        if c.n_with_age[k] >= min_pairs:
            thr = float(c.bin_lo[k])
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
    neighbors: pd.DataFrame | None = None
    reverse_neighbors: pd.DataFrame | None = None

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
    top_k=10,
    companion_margin=0.001,
    cpg_call_rate=0.9,
    calibrate=False,
    value_scale="beta",
) -> AuditResult:
    """Audit test samples for candidate profile matches to training samples.

    train_betas, test_betas: CpG-by-sample DataFrames. train_meta, test_meta:
    optional sample-indexed metadata. age_col, dataset_col: metadata column names.
    min_joint: minimum joint CpGs. fallback_threshold: the threshold behind is_copy.
    calibrate: replace it with one read from the age-concordance curve; off by default,
    because it lets the audited data set the rule. age_tol, target_concordance, edges:
    settings of that curve. exact_tol:
    numerical equality tolerance. chunk: test rows per block. approx_impute:
    fill missing values with training means. n_perm, seed: permutation settings.
    barcode_col: optional metadata column holding Sentrix chip and position.
    top_k: neighbours kept per record. companion_margin: other neighbours this close to the
    best match of a strong pair, and matches this far ahead of the rest, are exported. cpg_call_rate: keep only CpGs
    observed in at least this share of records in every dataset (None or 0 keeps all);
    failed arrays do not count (fewer than min_joint values, or under half the
    median of their dataset).
    Without it, records compared on different CpGs can outrank a true copy.
    value_scale: 'beta' rejects values outside [0, 1]; 'any' accepts them.
    SNP (rs) probes never enter the correlation.
    Returns an AuditResult. Its matches table gives, for every test sample, the nearest
    training sample with r, margin over the runner-up, reverse rank and mutual status;
    same_barcode when both tables have barcodes; and SNP-probe concordance when both
    matrices hold rs probes. neighbors holds the top_k list for every test sample, and
    reverse_neighbors the same for every training sample. The historical is_copy field applies the correlation
    threshold only. It misses many reprocessed copies, so screen by rank and margin."""
    from .neighbors import neighbor_lists, neighbor_table
    from .validate import ages, check_columns, check_matrix, check_meta

    if top_k < 1 or companion_margin < 0:
        raise ValueError("top_k must be at least 1 and companion_margin nonnegative")
    if cpg_call_rate is not None and not 0 <= cpg_call_rate <= 1:
        raise ValueError("cpg_call_rate must lie between 0 and 1, or be None")
    train_betas = check_matrix(train_betas, "training matrix", value_scale)
    test_betas = check_matrix(test_betas, "test matrix", value_scale)
    tr_ids = np.asarray(train_betas.columns)
    te_ids = np.asarray(test_betas.columns)
    names = (age_col, dataset_col, barcode_col)
    train_meta = check_meta(train_meta, tr_ids, "training metadata", names)
    test_meta = check_meta(test_meta, te_ids, "test metadata", names)
    check_columns(
        {
            "age_col": (age_col, "age"),
            "dataset_col": (dataset_col, "dataset"),
            "barcode_col": (barcode_col, "barcode"),
        },
        (train_meta, test_meta),
    )
    shared_features = train_betas.index.intersection(test_betas.index)
    rs = shared_features.str.match(r"rs\d")
    cpgs = shared_features[~rs]
    smaller = min((~x.index.str.match(r"rs\d")).sum() for x in (train_betas, test_betas))
    if len(cpgs) < 0.9 * smaller:
        warnings.warn(
            f"only {len(cpgs)} of {smaller} CpGs of the smaller matrix match by name; "
            "check for identifier suffixes or different platforms",
            stacklevel=2,
        )
    if len(cpgs) < min_joint:
        raise ValueError(f"only {len(cpgs)} shared CpGs (< min_joint={min_joint})")

    def by_sample(df):  # one sample after another in memory: reading a profile is 10 times faster
        return np.ascontiguousarray(df.loc[cpgs].to_numpy(np.float32, na_value=np.nan).T)

    Xtr = by_sample(train_betas)
    Xte = by_sample(test_betas)

    def col(meta, ids, name):
        isage = name == age_col
        if meta is None or name not in meta.columns:
            return np.full(
                len(ids), np.nan if isage else None, dtype=float if isage else object
            )
        values = meta.reindex(ids)[name].to_numpy(object)
        return ages(values, "metadata") if isage else values

    # call rate per CpG and dataset: records scored on different CpGs are not comparable.
    # Failed arrays do not count, because one could empty a small dataset: too few values to
    # be matched, or under half as many as the median record of the same dataset.
    n_shared = len(cpgs)
    lowest = np.ones(n_shared)
    worst = (0, None, 0)
    unnamed = False
    for X, meta, ids in ((Xtr, train_meta, tr_ids), (Xte, test_meta, te_ids)):
        d = pd.Series(col(meta, ids, dataset_col)).fillna("").astype(str)
        gaps = False
        for name, rows in d.groupby(d).indices.items():
            seen = np.isfinite(X[rows])
            count = seen.sum(1)
            gaps |= bool(count.min() < n_shared)
            seen = seen[(count >= min_joint) & (count >= np.median(count) / 2)]
            if len(seen):
                rate = seen.mean(0)
                lowest = np.minimum(lowest, rate)
                low = int((rate < (cpg_call_rate or 0)).sum())
                worst = max(worst, (low, name, len(rows)), key=lambda w: w[0])
        unnamed |= gaps and bool((d == "").any())
    if cpg_call_rate and unnamed:
        warnings.warn(
            f"values are missing and some records have no dataset name (column {dataset_col!r}), "
            "so those records count as one dataset and gaps of a single dataset can be missed",
            stacklevel=2,
        )
    if cpg_call_rate:
        keep = lowest >= cpg_call_rate
        if keep.sum() < min_joint:
            raise ValueError(
                f"only {keep.sum()} CpGs reach call rate {cpg_call_rate} in every dataset "
                f"(< min_joint={min_joint}). A dataset with large gaps, or very few records, may "
                "need a lower cpg_call_rate; 0 keeps every CpG"
            )
        cpgs, Xtr, Xte = cpgs[keep], Xtr[:, keep], Xte[:, keep]
        if len(cpgs) < n_shared / 2:
            warnings.warn(
                f"the call-rate filter kept {len(cpgs)} of {n_shared} CpGs; dataset {worst[1]!r} "
                f"({worst[2]} records) alone removes {worst[0]}. Either it lacks those CpGs "
                "altogether, or it is small and has scattered gaps, where a lower cpg_call_rate helps",
                stacklevel=2,
            )
    elif (lowest < 0.5).any():
        warnings.warn(
            f"{int((lowest < 0.5).sum())} of {n_shared} CpGs are mostly missing in at least "
            "one dataset, which can distort the ranking; the default cpg_call_rate=0.9 removes them",
            stacklevel=2,
        )
    Str, Ste = Xtr, Xte
    if approx_impute:
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mu = np.nan_to_num(np.nanmean(Xtr, 0), nan=0.5).astype(np.float32)
        Str, Ste = np.where(np.isnan(Xtr), mu, Xtr), np.where(np.isnan(Xte), mu, Xte)

    def score():
        return _score_blocks(Str, Ste, min_joint, chunk)

    if 4 * len(tr_ids) * len(te_ids) <= KEEP_SCORES_BYTES:
        kept = list(score())

        def score():
            return kept

    forward, backward, reverse = neighbor_lists(Str, Ste, tr_ids, te_ids, score, top_k)
    near = neighbor_table(
        forward, te_ids, tr_ids, "test_id", "train_id", Xte, Xtr, exact_tol
    )
    back = neighbor_table(
        backward, tr_ids, te_ids, "train_id", "test_id", Xtr, Xte, exact_tol
    )
    idx = np.array([f[0][0] if len(f[0]) else -1 for f in forward])
    r = np.array([f[1][0] if len(f[0]) else np.nan for f in forward])
    second = np.array([f[1][1] if len(f[0]) > 1 else np.nan for f in forward])
    first = near[near["rank"] == 1].set_index("test_id").reindex(te_ids)
    nj = first.n_joint.fillna(0).to_numpy(np.int64)
    ok = idx >= 0
    j = np.where(ok, idx, 0)
    age_te = col(test_meta, te_ids, age_col)
    age_tr = np.where(ok, col(train_meta, tr_ids, age_col)[j], np.nan)
    ds_te = col(test_meta, te_ids, dataset_col)
    ds_tr = np.where(ok, col(train_meta, tr_ids, dataset_col)[j], None)
    exact = first.exact.eq(True).to_numpy(bool)

    if not ok.all():
        warnings.warn(
            f"{int((~ok).sum())} of {len(ok)} test records share fewer than min_joint={min_joint} "
            "CpGs with every training record, or are constant; they were not screened",
            stacklevel=2,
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
    thr = calibrate_threshold(curve, target_concordance) if calibrate else None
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
    from .evidence import MAX_COPIES, parse_sentrix, shared_barcodes, snp_concordance

    m["r_second"] = second
    m["margin"] = np.round(r - second, 9)
    m["reverse_rank"] = pd.array([v if v > 0 else pd.NA for v in reverse], dtype="Int64")
    m["is_mutual_nn"] = reverse == 1
    m["joint_fraction"] = nj / len(cpgs)
    close = near[near.gap_to_best <= companion_margin].groupby("test_id").size()
    m["n_close"] = close.reindex(te_ids).fillna(0).to_numpy(int)
    train_ds = pd.Series(col(train_meta, tr_ids, dataset_col), index=tr_ids)
    own = pd.Series(ds_te, index=te_ids)
    m["same_record"] = [
        t in train_ds.index and pd.notna(own[t]) and own[t] == train_ds[t] for t in te_ids
    ]
    shared = None
    n_barcodes = None
    has = [t is not None and barcode_col in t.columns for t in (train_meta, test_meta)]
    if any(has) and not all(has):
        warnings.warn("barcodes supplied for one table only; not compared", stacklevel=2)
    if all(has):
        tr_b = pd.DataFrame({barcode_col: train_meta[barcode_col].reindex(tr_ids)})
        te_b = pd.DataFrame({barcode_col: test_meta[barcode_col].reindex(te_ids)})
        shared = shared_barcodes(tr_b, te_b, barcode_col)
        p, q = parse_sentrix(tr_b[barcode_col]), parse_sentrix(te_b[barcode_col])
        n_barcodes = [sum(x is not None for x in v) for v in (p, q)]
        if not all(n_barcodes):
            warnings.warn(
                f"column {barcode_col!r}: {n_barcodes[0]} training and {n_barcodes[1]} test values "
                "hold a chip and position such as 200134080018_R01C01, so no barcode was compared",
                stacklevel=2,
            )
        m["same_barcode"] = pd.array(
            [
                pd.NA
                if not ok[i] or q[i] is None or p[j[i]] is None
                else q[i] == p[j[i]]
                for i in range(len(te_ids))
            ],
            dtype="boolean",
        )
    if rs.any():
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
    # by the threshold alone; reprocessed copies stay in test_keep until their pairs are reviewed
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
        n_cpgs_before_call_rate_filter=n_shared,
        cpg_call_rate=cpg_call_rate,
        n_snp_probes=int(rs.sum()),
        top_k=top_k,
        companion_margin=companion_margin,
        max_copies_before_gap=MAX_COPIES,
        exact_tol=exact_tol,
        fallback_threshold=fallback_threshold,
        calibrate=calibrate,
        value_scale=value_scale,
        n_perm=n_perm,
        seed=seed,
        chunk=chunk,
        barcodes_parsed_train_test=n_barcodes,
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
        train_ds,
        shared,
        near,
        back,
    )
