"""Command line: methylaudit audit --train train.parquet --test test.parquet --out report/"""

import argparse
import sys

import pandas as pd

from .core import audit
from .report import _csv, _text, save


def _read(path):
    """Parquet (index kept) or csv/tsv (first column = index, read as text)."""
    p = str(path).lower()
    if p.endswith((".parquet", ".pq")):
        df = pd.read_parquet(path)
        return (
            df
            if df.index.name or not isinstance(df.index, pd.RangeIndex)
            else df.set_index(df.columns[0])
        )
    sep = "\t" if p.endswith((".tsv", ".txt", ".tsv.gz", ".txt.gz")) else ","
    head = pd.read_csv(path, sep=sep, header=None, nrows=1, dtype=str).iloc[0, 1:]
    if head.duplicated().any():  # pandas would rename the second copy without a word
        raise ValueError(f"{path}: repeated column {head[head.duplicated()].iloc[0]!r}")
    row = pd.read_csv(path, sep=sep, header=None, skiprows=1, nrows=1, dtype=str)
    if row.shape[1] == len(head) + 2:  # R leaves out the first header field
        raise ValueError(
            f"{path}: the header has one field fewer than the rows. In R, use write.csv, or "
            "write.table with col.names=NA"
        )
    df = pd.read_csv(path, sep=sep, converters={0: str})  # with index_col, 007 becomes 7
    return df.set_index(df.columns[0]).rename_axis(None)


def _read_graph(path):
    """Graph tables: every identifier stays text, so that 007 and 7 differ."""
    return pd.read_csv(path, dtype=str)


def _folds(argv):
    """methylaudit folds: assign folds to groups.csv, or check a fold column already there.

    Exit status: 0 nothing crosses, 1 a documented group crosses, 3 only groups joined by
    unreviewed candidate pairs cross."""
    import json
    import warnings
    from pathlib import Path

    from .groups import ARRAY_CANDIDATE, CANDIDATE, assign_folds, check_folds

    p = argparse.ArgumentParser(prog="methylaudit folds")
    p.add_argument("--groups", required=True, help="groups.csv from 'methylaudit graph'")
    p.add_argument(
        "--level",
        default="donor",
        choices=["array", "donor", "source_family", "donor_candidate"],
        help="donor_candidate also keeps records of unreviewed candidate pairs together",
    )
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--fold-col", help="check this column instead of assigning folds")
    p.add_argument("--out", required=True, help="new csv file; a json report is written beside it")
    o = p.parse_args(argv)
    out = Path(o.out)
    if out.suffix.lower() != ".csv":
        raise ValueError(f"--out must name a .csv file, not {out.name!r}")
    report = out.with_suffix(".json")
    if out.exists() or report.exists():
        raise FileExistsError(f"{out} or its report exists")
    g = _read_graph(o.groups)
    level = o.level + "_group"
    if o.fold_col and o.fold_col not in g:
        raise ValueError(f"{o.groups} has no column {o.fold_col!r}")
    for c in {level, "donor_group", ARRAY_CANDIDATE, CANDIDATE} & set(g):
        g[c] = g[c].astype(int)
    g["fold"] = g[o.fold_col] if o.fold_col else assign_folds(g, o.k, level)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # printed below
        res = check_folds(g, g.fold, level, strict=False)
    _csv(g, out)
    _text(json.dumps(res, indent=1), report)
    print(res["statement"])
    if res["unreviewed_crossing_groups"]:
        print(
            "NOT SAFE YET: possible copies are in different folds. Review the pairs, or use "
            "--level donor_candidate to keep them together."
        )
    if res["unreviewed_crossing_groups"] is None:
        print("NOT SAFE YET: the groups file has no candidate columns, so unreviewed pairs were not checked.")
    return 1 if res["crossing_groups"] else 0 if res["unreviewed_crossing_groups"] == [] else 3


def main(argv=None):
    """Run the command-line interface.

    argv: Optional argument list; defaults to process arguments.
    Returns None after writing output files."""
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv == ["--version"]:
        from . import __version__

        print(f"methylaudit {__version__}")
        return 0
    if argv and argv[0] == "graph":
        from pathlib import Path
        import json
        from .graph import build_partitions
        from .groups import relationship_groups

        parser = argparse.ArgumentParser(prog="methylaudit graph")
        parser.add_argument("--records", required=True)
        parser.add_argument("--pairs", required=True)
        parser.add_argument("--out", required=True)
        parser.add_argument("--total-benchmark-records", type=int)
        parser.add_argument(
            "--reviewed-only", action="store_true", help="use only pairs marked confirmed"
        )
        args = parser.parse_args(argv[1:])
        records, pairs = _read_graph(args.records), _read_graph(args.pairs)
        result = build_partitions(
            records,
            pairs,
            benchmark_population_size=args.total_benchmark_records,
            reviewed_only=args.reviewed_only,
        )
        groups = relationship_groups(records, pairs, reviewed_only=args.reviewed_only)
        dest = Path(args.out)
        dest.mkdir(parents=True, exist_ok=False)
        _csv(result.ledger.drop(columns=["a", "b"]), dest / "ledger.csv")
        _csv(result.masks.drop(columns=["key"]), dest / "masks.csv")
        _csv(groups, dest / "groups.csv")
        _text(json.dumps(result.checks, indent=2), dest / "checks.json")
        print("Graph output:", dest)
        return 0
    if argv and argv[0] == "folds":
        return _folds(argv[1:])
    if argv and argv[0] == "audit":  # the bare form without a subcommand still works
        argv = argv[1:]
    a = argparse.ArgumentParser(
        prog="methylaudit audit",
        description="Find candidate profile matches between training and test samples. "
        "Use 'methylaudit graph' to build relationship-aware masks from reviewed pairs.",
    )
    a.add_argument(
        "--train", required=True, help="CpGs x samples table (parquet/csv/tsv)"
    )
    a.add_argument("--test", required=True)
    a.add_argument(
        "--train-meta", help="table indexed by sample id with age/dataset columns"
    )
    a.add_argument("--test-meta")
    a.add_argument("--age-col", default="age")
    a.add_argument("--dataset-col", default="dataset")
    a.add_argument(
        "--barcode-col",
        default="barcode",
        help="metadata column with Sentrix chip and position",
    )
    a.add_argument("--out", default="report")
    a.add_argument("--min-joint", type=int, default=1000)
    a.add_argument("--age-tol", type=float, default=0.5)
    a.add_argument("--target-concordance", type=float, default=0.9)
    a.add_argument(
        "--threshold", "--fallback-threshold", dest="fallback_threshold", type=float, default=0.9975,
        help="correlation behind is_copy",
    )
    a.add_argument(
        "--approx-impute",
        action="store_true",
        help="mean-impute NaN, skip pairwise-complete r",
    )
    a.add_argument("--chunk", type=int)
    a.add_argument("--top-k", type=int, default=10, help="neighbours kept per record")
    a.add_argument(
        "--companion-margin",
        type=float,
        default=0.001,
        help="neighbours this close to the best match of a strong pair are exported with it; so are up to five matches followed by a gap this wide",
    )
    a.add_argument(
        "--cpg-call-rate",
        type=float,
        default=0.9,
        help="keep CpGs observed in this share of records in every dataset; 0 keeps all",
    )
    a.add_argument(
        "--calibrate",
        action="store_true",
        help="set the threshold from the ages of the audited data (off by default)",
    )
    a.add_argument("--value-scale", choices=["beta", "any"], default="beta")
    a.add_argument("--n-perm", type=int, default=200)
    o = a.parse_args(argv)
    from pathlib import Path

    if Path(o.out).exists() and any(Path(o.out).iterdir()):  # before the work, not after it
        raise FileExistsError(f"{o.out} is not empty; choose a new output folder")
    res = audit(
        _read(o.train),
        _read(o.test),
        _read(o.train_meta) if o.train_meta else None,
        _read(o.test_meta) if o.test_meta else None,
        age_col=o.age_col,
        dataset_col=o.dataset_col,
        min_joint=o.min_joint,
        age_tol=o.age_tol,
        target_concordance=o.target_concordance,
        fallback_threshold=o.fallback_threshold,
        approx_impute=o.approx_impute,
        chunk=o.chunk,
        n_perm=o.n_perm,
        barcode_col=o.barcode_col,
        top_k=o.top_k,
        companion_margin=o.companion_margin,
        cpg_call_rate=o.cpg_call_rate,
        calibrate=o.calibrate,
        value_scale=o.value_scale,
    )
    files = dict(train=o.train, test=o.test, train_meta=o.train_meta, test_meta=o.test_meta)
    save(res, o.out, files)
    s = res.summary()
    print(
        f"threshold r>={res.threshold:.4f} ({'calibrated' if res.calibrated else 'fixed'}); "
        f"{s['n_copies']}/{s['n_test']} test samples flagged as candidates ({s['n_exact']} numerically exact); "
        f"{s['n_mutual_nn']} mutual nearest neighbours to review. Report: {o.out}/report.md"
    )
    return 0


def console():
    """Entry point: main() with errors in the input shown as one line, not a traceback."""
    try:
        return main()
    except (ValueError, OSError) as e:
        print(f"methylaudit: error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(console())
