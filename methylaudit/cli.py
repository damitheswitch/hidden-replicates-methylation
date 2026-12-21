"""Command line: methylaudit audit --train train.parquet --test test.parquet --out report/"""

import argparse
import sys

import pandas as pd

from .core import audit
from .report import save


def _read(path):
    """Parquet (index kept) or csv/tsv (first column = index)."""
    p = str(path).lower()
    if p.endswith((".parquet", ".pq")):
        df = pd.read_parquet(path)
        return (
            df
            if df.index.name or not isinstance(df.index, pd.RangeIndex)
            else df.set_index(df.columns[0])
        )
    sep = "\t" if (".tsv" in p or ".txt" in p) else ","
    return pd.read_csv(path, sep=sep, index_col=0)


def main(argv=None):
    """Run the command-line interface.

    argv: Optional argument list; defaults to process arguments.
    Returns None after writing output files."""
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "graph":
        from pathlib import Path
        import json
        from .graph import build_partitions

        parser = argparse.ArgumentParser(prog="methylaudit graph")
        parser.add_argument("--records", required=True)
        parser.add_argument("--pairs", required=True)
        parser.add_argument("--out", required=True)
        parser.add_argument("--total-benchmark-records", type=int)
        args = parser.parse_args(argv[1:])
        result = build_partitions(
            pd.read_csv(args.records),
            pd.read_csv(args.pairs),
            benchmark_population_size=args.total_benchmark_records,
        )
        dest = Path(args.out)
        dest.mkdir(parents=True, exist_ok=False)
        result.ledger.drop(columns=["a", "b"]).to_csv(dest / "ledger.csv", index=False)
        result.masks.drop(columns=["key"]).to_csv(dest / "masks.csv", index=False)
        (dest / "checks.json").write_text(json.dumps(result.checks, indent=2))
        print("Graph output:", dest)
        return 0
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
    a.add_argument("--fallback-threshold", type=float, default=0.9975)
    a.add_argument(
        "--approx-impute",
        action="store_true",
        help="mean-impute NaN, skip pairwise-complete r",
    )
    a.add_argument("--chunk", type=int)
    a.add_argument("--n-perm", type=int, default=200)
    o = a.parse_args(argv)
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
    )
    save(res, o.out)
    s = res.summary()
    print(
        f"threshold r>={res.threshold:.4f} ({'calibrated' if res.calibrated else 'FALLBACK'}); "
        f"{s['n_copies']}/{s['n_test']} test samples flagged as candidates ({s['n_exact']} numerically exact); "
        f"{s['n_mutual_nn']} mutual nearest neighbours to review. Report: {o.out}/report.md"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
