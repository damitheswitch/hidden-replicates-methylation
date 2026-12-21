"""Write an AuditResult to disk: CSV/JSON plus a short markdown report."""

import json
from pathlib import Path

from .evidence import candidate_pairs


def save(res, out):
    """Write audit outputs to a directory.

    res: AuditResult to write. out: output directory path. Returns None."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    res.matches.to_csv(out / "matches.csv")
    records, pairs = candidate_pairs(res)
    records.to_csv(out / "records.csv", index=False)
    pairs.to_csv(out / "review_pairs.csv", index=False)
    if res.shared_barcodes is not None:
        res.shared_barcodes.to_csv(out / "shared_barcodes.csv", index=False)
    res.curve.to_csv(out / "concordance_curve.csv", index=False)
    res.dataset_counts.to_csv(out / "dataset_counts.csv")
    (out / "split.json").write_text(json.dumps(res.split, indent=1))
    (out / "summary.json").write_text(
        json.dumps(res.summary(), indent=1, default=float)
    )
    (out / "report.md").write_text(markdown(res), encoding="utf-8")


def markdown(res):
    """Render an audit report.

    res: AuditResult to summarize. Returns the report as a Markdown string."""
    s = res.summary()
    m = res.matches
    how = (
        "calibrated from the age-concordance curve"
        if res.calibrated
        else "FALLBACK: curve never reached the target concordance, threshold is not data-driven"
    )
    show = [
        "best_train_id",
        "r",
        "margin",
        "reverse_rank",
        "n_joint",
        "delta_age",
        "exact",
    ]
    show += [c for c in ("same_barcode", "donor_evidence") if c in m]
    top = (
        m[m.is_mutual_nn]
        .sort_values(["margin", "r"], ascending=False)
        .head(10)[show]
        .to_string()
        if m.is_mutual_nn.any()
        else "No mutual nearest neighbours."
    )
    L = [
        "# methylaudit report",
        "",
        "Similarity and age calibration identify candidates, not independently verified copies. Unflagged records are not certified independent.",
        "",
        f"- test samples: {s['n_test']}; train samples: {s['n_train']}; shared CpGs: {s['n_shared_cpgs']}",
        f"- copy threshold: r >= {res.threshold:.4f} ({how}; target concordance {s['target_concordance']})",
        f"- flagged candidates: **{s['n_copies']}** ({s['n_copies'] / max(s['n_test'], 1):.1%}); "
        f"exact (max |dbeta| < 1e-6): {s['n_exact']}",
        f"- mutual nearest neighbours: **{s['n_mutual_nn']}** (reverse rank 1; every row needs review, see review_pairs.csv)",
        "- the threshold misses many reprocessed copies; rank by margin and reverse rank, then check barcodes or depositor records",
        f"- chance age-concordance (permutation): {res.chance_rate:.3f}",
        "",
        "## Candidate flags per test dataset",
        "",
        "```",
        res.dataset_counts.to_string(),
        "```",
        "",
        f"## Age-concordance curve (|dage| < {s['age_tol']} y)",
        "",
        "| r bin | n with age | concordant | chance |",
        "|---|---|---|---|",
    ]
    for _, c in res.curve[res.curve.n_with_age > 0].iterrows():
        L.append(
            f"| [{c.bin_lo:.4f}, {c.bin_hi:.4f}) | {c.n_with_age} | {c.frac_concordant:.2f} | {c.chance_rate:.3f} |"
        )
    L += [
        "",
        "## Candidate-based split suggestion",
        "",
        f"Keep {len(res.split['test_keep'])} test samples, drop {len(res.split['test_drop'])} (split.json). "
        f"Alternative: drop the {len(res.split['train_drop_alternative'])} matched training samples instead.",
        "",
        "Mutual nearest neighbours with the largest margins:",
        "",
        "```",
        top,
        "```",
        "",
    ]
    return "\n".join(L)
