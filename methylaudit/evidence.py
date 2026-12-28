"""Evidence beyond profile similarity: array barcodes, SNP control probes, review tables.

Barcodes speak to array identity. SNP probes speak to donor identity and say nothing
about whether two records are the same array.
"""

import re

import numpy as np
import pandas as pd

_SENTRIX = re.compile(r"(?<!\d)(\d{10}|\d{12})_(R\d{2}C\d{2})(?![0-9A-Za-z])", re.I)


def parse_sentrix(values):
    """Extract 'chip_position' array identifiers (e.g. 5730504024_R01C01) from text.

    values: iterable of strings such as file names or barcode fields.
    Returns a list with the normalised identifier, or None when there is no identifier
    or the text holds conflicting ones. Covers 10- and 12-digit 450K/EPIC chip numbers;
    27K positions are not parsed."""
    out = []
    for v in values:
        found = (
            {f"{a}_{b.upper()}" for a, b in _SENTRIX.findall(v)}
            if isinstance(v, str)
            else set()
        )
        out.append(found.pop() if len(found) == 1 else None)
    return out


def shared_barcodes(train_meta, test_meta, barcode_col="barcode"):
    """List every train/test pair with the same array barcode, whatever its similarity.

    train_meta, test_meta: sample-indexed metadata with a barcode column.
    Returns a DataFrame with test_id, train_id and barcode."""
    a = pd.DataFrame(
        {"test_id": test_meta.index, "barcode": parse_sentrix(test_meta[barcode_col])}
    ).dropna(subset=["barcode"])
    b = pd.DataFrame(
        {
            "train_id": train_meta.index,
            "barcode": parse_sentrix(train_meta[barcode_col]),
        }
    ).dropna(subset=["barcode"])
    return a.merge(b, on="barcode")[["test_id", "train_id", "barcode"]]


def _genotype(x):
    g = np.full(x.shape, np.nan)
    g[x < 0.2] = 0
    g[(x >= 0.3) & (x <= 0.7)] = 1
    g[x > 0.8] = 2
    return g


def snp_concordance(
    train_betas,
    test_betas,
    train_ids,
    test_ids,
    *,
    min_calls=30,
    same=0.90,
    different=0.70,
):
    """Compare rs control probes for given pairs of samples.

    train_betas, test_betas: CpG-by-sample DataFrames that include rs probes.
    train_ids, test_ids: paired sample names. min_calls: joint calls required.
    same, different: concordance cut-offs. Beta below 0.2, 0.3 to 0.7 and above 0.8 are
    called; other values are not. These are the study thresholds of the accompanying
    paper, which also applied a 90% per-probe call rate that this helper leaves to the
    caller. Returns a DataFrame with snp_calls, snp_concordance and donor_evidence
    (supports_same_donor, supports_different_donor, indeterminate or insufficient)."""
    rs = [
        p
        for p in train_betas.index.intersection(test_betas.index)
        if re.fullmatch(r"rs\d+.*", str(p))
    ]
    rows = []
    for a, b in zip(train_ids, test_ids):
        n, c = 0, np.nan
        if rs and pd.notna(a):
            x = _genotype(train_betas.loc[rs, a].to_numpy(float))
            y = _genotype(test_betas.loc[rs, b].to_numpy(float))
            joint = np.isfinite(x) & np.isfinite(y)
            n = int(joint.sum())
            c = float((x[joint] == y[joint]).mean()) if n else np.nan
        if n < min_calls:
            call = "insufficient"
        elif c >= same:
            call = "supports_same_donor"
        elif c <= different:
            call = "supports_different_donor"
        else:
            call = "indeterminate"
        rows.append((n, c, call))
    return pd.DataFrame(
        rows, columns=["snp_calls", "snp_concordance", "donor_evidence"]
    )


MAX_COPIES = 5  # training records listed for one test record because a clear gap follows them


def _ahead_of_gap(neighbors, tol):
    """Pairs that stand clear of the background of each test record.

    Copies of one array lie together above everyone else, so the widest gap in the ranked
    list ends them. It must be at least tol and follow one of the first MAX_COPIES places;
    otherwise only a nearest match at least tol ahead of the runner-up counts."""
    out = []
    n = neighbors.sort_values(["test_id", "rank"], kind="stable")
    for t, g in n.groupby("test_id", sort=False):
        r = g.r.to_numpy()
        gap = np.round(r[:-1] - r[1:], 9)
        if not len(gap):
            continue
        k = int(gap.argmax()) + 1
        if k > MAX_COPIES:
            k = 1
        if gap[k - 1] >= tol:
            out += [(tr, t) for tr in g.train_id.iloc[:k]]
    return out


def candidate_pairs(result, *, train_dataset="train", test_dataset="test"):
    """Turn an audit into records and pairs tables for build_partitions.

    result: AuditResult. train_dataset, test_dataset: dataset names used where the audit
    had no dataset metadata. Exported pairs and their reason: same_record (one dataset and
    sample key in both tables), shared_barcode, mutual nearest neighbours, threshold,
    clear_margin (a nearest match that stands clear of the others although another test
    record is closer to the same training record: two test copies of one array) and
    companion (two training copies of one array). Matches stand clear when they come before
    the widest gap of the test record's neighbour list, at most five of them, and that gap
    is at least companion_margin; those after the nearest are companions. If the widest gap
    comes later than that, only a nearest match companion_margin ahead of the second counts. For a strong pair
    (same record key or barcode, equal values, or r at the threshold) every neighbour in
    either direction within companion_margin of the best match is a companion too. Weaker
    pairs do not bring those, because unrelated records are often that close together.
    margin and reverse_rank describe the nearest match only. Every disposition is
    'unreviewed'. Returns (records, pairs)."""
    m = result.matches
    ds_te = m.test_dataset.where(m.test_dataset.notna(), test_dataset).astype(str)
    ds_tr = result.train_datasets
    ds_tr = ds_tr.where(ds_tr.notna(), train_dataset).astype(str)
    twice = {t for t in m.index[m.same_record]}
    twice |= {t for t in m.index if t in ds_tr.index and ds_te[t] == ds_tr[t]}
    ds_te = pd.Series([f"{d} [test]" if t in twice else d for t, d in ds_te.items()], m.index)
    tol = result.params["companion_margin"]
    fwd, back = result.neighbors, result.reverse_neighbors
    reason = {(t, t): "same_record" for t in twice}
    if result.shared_barcodes is not None:
        shared = list(zip(result.shared_barcodes.train_id, result.shared_barcodes.test_id))
        for p in shared:
            reason.setdefault(p, "shared_barcode")
    else:
        shared = []
    strong = set(reason)
    clear = _ahead_of_gap(fwd, tol)
    ahead = set(clear)
    for t, tr, mutual, copy in zip(m.index, m.best_train_id, m.is_mutual_nn, m.is_copy):
        if pd.isna(tr):
            continue
        if copy:
            strong.add((tr, t))
        if mutual or copy or (tr, t) in ahead:
            why = "mutual" if mutual else "threshold" if copy else "clear_margin"
            reason.setdefault((tr, t), why)
    for p in clear:
        reason.setdefault(p, "companion")
    seeds_tr, seeds_te = ({p[i] for p in strong} for i in (0, 1))
    f = fwd[fwd.test_id.isin(seeds_te) & (fwd.gap_to_best <= tol)]
    b = back[back.train_id.isin(seeds_tr) & (back.gap_to_best <= tol)]
    for q in (f, b):
        for p in zip(q.train_id, q.test_id):
            reason.setdefault(p, "companion")
    score = {}
    for q in (back, fwd):
        for tr, t, r, n, x in zip(q.train_id, q.test_id, q.r, q.n_joint, q.exact):
            score[(tr, t)] = (r, n, x)
    shared = set(shared)
    rows = []
    for (tr, t), why in reason.items():
        r, n, exact = score.get((tr, t), (np.nan, pd.NA, False))
        nearest = m.best_train_id[t] == tr
        evidence = (
            "same_array"
            if (tr, t) in shared or why == "same_record"
            else "exact_profile"
            if exact
            else "correlation_candidate"
        )
        rows.append(
            (ds_tr[tr], tr, ds_te[t], t, evidence, "unreviewed", why, r)
            + ((m.margin[t], m.reverse_rank[t]) if nearest else (np.nan, pd.NA))
            + (n,)
        )
    pairs = pd.DataFrame(
        rows,
        columns="dataset_a sample_a dataset_b sample_b evidence disposition reason r margin "
        "reverse_rank n_joint".split(),
    )
    for c in ("reverse_rank", "n_joint"):
        pairs[c] = pd.array(pairs[c].tolist(), dtype="Int64")
    # strongest evidence first; within it by the clearest match of the record, companions beside it
    lead = pairs.groupby(["dataset_b", "sample_b"]).margin.transform("max")
    level = pairs.evidence.map({"same_array": 0, "exact_profile": 1, "correlation_candidate": 2})
    pairs = (
        pairs.assign(_level=level, _lead=-lead.fillna(-1), _r=-pairs.r.fillna(-2))
        .sort_values(["_level", "_lead", "dataset_b", "sample_b", "_r", "dataset_a", "sample_a"])
        .drop(columns=["_level", "_lead", "_r"])
        .reset_index(drop=True)
    )
    records = pd.concat(
        [
            pd.DataFrame(
                {"dataset_id": d.to_numpy(), "sample_id": d.index, "partition": side}
            )
            for d, side in ((ds_tr, "train"), (ds_te, "bench"))
        ],
        ignore_index=True,
    )
    return records, pairs
