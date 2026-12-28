"""Write an AuditResult to disk: CSV/JSON plus a short markdown report."""

import hashlib
import json
import math
import os
import platform
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .evidence import candidate_pairs


def sha256(path):
    """SHA-256 of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _plain(x):
    """Values that strict JSON can hold."""
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray)):
        return [_plain(v) for v in x]
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return float(x) if math.isfinite(x) else None
    return x if x is None or isinstance(x, str) else str(x)


def review_burden(res, pairs):
    """Counts of what a reviewer must read, and of queries for which nothing is proposed."""
    m = res.matches
    listed = m.index.isin(pairs.sample_b)
    none = m.best_train_id.isna().to_numpy()
    return dict(
        queries=len(m),
        review_rows=len(pairs),
        review_rows_per_1000_queries=round(1000 * len(pairs) / len(m), 1),
        rows_by_reason=pairs.reason.value_counts().to_dict(),
        queries_without_proposal=int((~listed).sum()),
        no_eligible_training_record=int((~listed & none).sum()),
        nearest_match_not_proposed=int((~listed & ~none).sum()),
    )


def code_hash(folder):
    """One hash for the Python files of a folder, the same for either kind of line ending."""
    h = hashlib.sha256()
    for f in sorted(Path(folder).glob("*.py"), key=lambda f: f.name):
        h.update(f.name.encode() + f.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()


def _csv(df, path, index=False):
    """Same bytes on every system, so that output hashes can be compared."""
    df.to_csv(path, index=index, lineterminator="\n", encoding="utf-8")


def _text(text, path):
    path.write_bytes(text.encode("utf-8"))


def run_record(res, out, pairs, inputs=None):
    """What was run: version, code hash, libraries, parameters, input and output hashes."""
    from . import __version__

    threads = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
    return dict(
        methylaudit=__version__,
        code_sha256=code_hash(Path(__file__).parent),
        finished_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        python=platform.python_version(),
        numpy=np.__version__,
        pandas=pd.__version__,
        system=platform.platform(),
        cpu_count=os.cpu_count(),
        thread_settings={k: os.environ.get(k) for k in threads},
        parameters=res.params,
        n_test=len(res.matches),
        threshold=res.threshold,
        review=review_burden(res, pairs),
        inputs={
            k: {"file": Path(v).name, "sha256": sha256(v)} for k, v in (inputs or {}).items() if v
        },
        outputs={f.name: sha256(f) for f in sorted(Path(out).iterdir()) if f.name != "run.json"},
    )


def save(res, out, inputs=None):
    """Write audit outputs to a new or empty directory.

    res: AuditResult to write. out: output directory path. inputs: optional mapping of
    names to input file paths, hashed into run.json. Returns None."""
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} is not empty; choose a new output folder")
    out.mkdir(parents=True, exist_ok=True)
    _csv(res.matches, out / "matches.csv", index=True)
    _csv(res.neighbors, out / "neighbors.csv")
    _csv(res.reverse_neighbors, out / "reverse_neighbors.csv")
    records, pairs = candidate_pairs(res)
    _csv(records, out / "records.csv")
    _csv(pairs, out / "review_pairs.csv")
    if res.shared_barcodes is not None:
        _csv(res.shared_barcodes, out / "shared_barcodes.csv")
    _csv(res.curve, out / "concordance_curve.csv")
    _csv(res.dataset_counts, out / "dataset_counts.csv", index=True)
    split = {
        "basis": "threshold only; see test_keep_but_listed_for_review before using test_keep",
        **res.split,
        "test_keep_but_listed_for_review": _kept_but_listed(res, pairs),
    }
    _text(json.dumps(split, indent=1), out / "split.json")
    _text(json.dumps(_plain(res.summary()), indent=1, allow_nan=False), out / "summary.json")
    _text(markdown(res), out / "report.md")
    record = _plain(run_record(res, out, pairs, inputs))
    _text(json.dumps(record, indent=1, allow_nan=False), out / "run.json")


def _kept_but_listed(res, pairs):
    """Test records the threshold keeps although a pair in the review list involves them."""
    listed = set(pairs.sample_b)
    return [t for t in res.split["test_keep"] if t in listed]


def markdown(res):
    """Render an audit report.

    res: AuditResult to summarize. Returns the report as a Markdown string."""
    s = res.summary()
    m = res.matches
    waiting = len(_kept_but_listed(res, candidate_pairs(res)[1]))
    how = (
        "calibrated from the age-concordance curve"
        if res.calibrated
        else "fixed"
        if not s["calibrate"]
        else "fixed: the age-concordance curve did not support a threshold"
    )
    show = [
        "best_train_id",
        "r",
        "margin",
        "n_close",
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
        f"- test samples: {s['n_test']}; train samples: {s['n_train']}; CpGs used: {s['n_shared_cpgs']} of {s['n_cpgs_before_call_rate_filter']} shared (call rate {s['cpg_call_rate'] or 0} in every dataset)",
        f"- copy threshold: r >= {res.threshold:.4f} ({how}; target concordance {s['target_concordance']})",
        f"- flagged candidates: **{s['n_copies']}** ({s['n_copies'] / max(s['n_test'], 1):.1%}); "
        f"exact (max |dbeta| < 1e-6): {s['n_exact']}",
        f"- mutual nearest neighbours: **{s['n_mutual_nn']}** (reverse rank 1; every row needs review, see review_pairs.csv)",
        "- the threshold misses many reprocessed copies; read the ranking (neighbors.csv, review_pairs.csv), then check barcodes or depositor records",
        f"- n_close counts training records within {s['companion_margin']} of the best match, up to top_k = {s['top_k']}. Several close records are either copies of one array or merely similar people: unrelated records are often this close, so n_close is no evidence of reuse by itself",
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
        "## Split by the threshold alone",
        "",
        "This split misses reprocessed copies. "
        f"**{waiting} of the test samples it keeps are in review_pairs.csv.** "
        "Review them first, then use 'methylaudit graph' and 'methylaudit folds'.",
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
