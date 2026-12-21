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


def candidate_pairs(result, *, train_dataset="train", test_dataset="test"):
    """Turn an audit into records and pairs tables for build_partitions.

    result: AuditResult. train_dataset, test_dataset: dataset names used where the audit
    had no dataset metadata. Pairs include mutual nearest neighbours, flagged candidates
    and all shared-barcode pairs. Shared barcodes give same_array, numerical equality
    gives exact_profile, and other matches give correlation_candidate. Ranking fields
    are populated only for nearest matches. Every disposition is 'unreviewed'.
    Returns (records, pairs)."""
    m = result.matches
    ds_te = m.test_dataset.where(m.test_dataset.notna(), test_dataset)
    ds_tr = m.train_dataset.where(m.train_dataset.notna(), train_dataset)
    train_ds = result.train_datasets.where(result.train_datasets.notna(), train_dataset)
    same = (
        m.same_barcode.eq(True).fillna(False).astype(bool)
        if "same_barcode" in m
        else pd.Series(False, index=m.index)
    )
    keep = m.best_train_id.notna() & (m.is_mutual_nn | m.is_copy | same)
    pairs = pd.DataFrame(
        {
            "dataset_a": ds_tr[keep].to_numpy(),
            "sample_a": m.best_train_id[keep].to_numpy(),
            "dataset_b": ds_te[keep].to_numpy(),
            "sample_b": m.index[keep],
            "evidence": np.where(
                same[keep],
                "same_array",
                np.where(m.exact[keep], "exact_profile", "correlation_candidate"),
            ),
            "disposition": "unreviewed",
            "r": m.r[keep].to_numpy(),
            "margin": m.margin[keep].to_numpy(),
            "reverse_rank": m.reverse_rank[keep].array,
            "n_joint": m.n_joint[keep].astype("Int64").array,
        }
    )
    if result.shared_barcodes is not None and not result.shared_barcodes.empty:
        shared = result.shared_barcodes
        barcode_keys = pd.MultiIndex.from_frame(shared[["train_id", "test_id"]])
        match_keys = pd.MultiIndex.from_frame(pairs[["sample_a", "sample_b"]])
        extra = shared.loc[~barcode_keys.isin(match_keys)]
        if not extra.empty:
            barcode_pairs = pd.DataFrame(
                {
                    "dataset_a": extra.train_id.map(train_ds),
                    "sample_a": extra.train_id,
                    "dataset_b": extra.test_id.map(ds_te),
                    "sample_b": extra.test_id,
                    "evidence": "same_array",
                    "disposition": "unreviewed",
                    "r": pd.Series(np.nan, index=extra.index, dtype=pairs.r.dtype),
                    "margin": pd.Series(np.nan, index=extra.index, dtype=pairs.margin.dtype),
                    "reverse_rank": pd.array([pd.NA] * len(extra), dtype="Int64"),
                    "n_joint": pd.array([pd.NA] * len(extra), dtype="Int64"),
                }
            )
            pairs = pd.concat([pairs, barcode_pairs], ignore_index=True)
    pairs = pairs.sort_values(["margin", "r"], ascending=False, ignore_index=True)
    records = pd.concat(
        [
            pd.DataFrame(
                {
                    "dataset_id": train_ds.to_numpy(),
                    "sample_id": train_ds.index,
                    "partition": "train",
                }
            ),
            pd.DataFrame(
                {
                    "dataset_id": ds_te.to_numpy(),
                    "sample_id": m.index,
                    "partition": "bench",
                }
            ),
        ],
        ignore_index=True,
    )
    return records, pairs
