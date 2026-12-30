"""Produce aggregate Markdown for a donor-fold audit using the default primary policy."""
import argparse
from pathlib import Path

import pandas as pd

from methylaudit import __version__, check_folds, relationship_groups


def render(folds, pairs, simulated=False):
    if "fold" not in folds or folds.fold.fillna("").astype(str).str.strip().eq("").any():
        raise ValueError("A fold is required for each record")
    if folds.fold.nunique() < 2 or set(folds.partition) != {"train", "bench"}:
        raise ValueError("Supply at least two folds and both original partitions")
    columns = ["dataset_id", "sample_id", "partition"]
    columns += [c for c in ["donor_id", "donor_scope", "source_family"] if c in folds]
    groups = relationship_groups(folds[columns], pairs)
    for col in ("array_group", "donor_group", "donor_candidate_group", "donor_status"):
        if col not in folds or not folds[col].astype(str).eq(groups[col].astype(str)).all():
            raise ValueError(f"Check {col} against the reviewed pairs and primary policy")
    r = check_folds(groups, folds.fold, "donor_group", strict=False)
    cross = len(r["crossing_groups"])
    waiting = len(r["unreviewed_crossing_groups"])
    pending = pairs.disposition.isin(["unreviewed", "unresolved"]).sum()
    count = pairs.disposition.value_counts()
    bench = groups.partition.eq("bench")
    linked = groups.array_group.isin(groups.loc[~bench, "array_group"])
    n = int((bench & linked).sum())
    title = "Simulated example" if simulated else "Supplied data"
    attention = cross or waiting or pending or r["records_donor_conflict"]
    decision = "Review needed" if attention else "No listed donor group crosses folds"
    sizes = sorted(r["records_per_fold"].values())
    return f"""# {title} | Donor separation across folds

**{decision}.** The check covers documented relationships and listed candidates only.
Missing links can remain. Unknown donor status limits what the check can establish.

## Original training and evaluation split

| Measure | Count |
|---|---:|
| Training records | {int((~bench).sum())} |
| Evaluation records | {int(bench.sum())} |
| Evaluation records sharing a primary array group with training | {n} / {int(bench.sum())} |
| Listed pairs across supplied data | {len(pairs)} |
| Pairs marked confirmed | {count.get("confirmed", 0)} |
| Pairs marked same donor, distinct arrays | {count.get("same_donor_distinct", 0)} |
| Pairs marked rejected or different donor | {count.get("rejected", 0) + count.get("different_donor", 0)} |
| Unreviewed or unresolved pairs | {pending} |

Primary array groups join accepted same-array and exact-profile evidence and confirmed pairs.
A group can contain several records. The pair counts include any supplied within-partition links.

## Supplied folds

| Measure | Count |
|---|---:|
| Folds | {len(sizes)} |
| Records per fold, smallest to largest | {", ".join(map(str, sizes))} |
| Documented donor groups crossing folds | {cross} |
| Additional candidate groups crossing folds | {waiting} |
| Records with unknown donor status | {r["records_donor_unknown"]} / {len(groups)} |
| Records with conflicting donor evidence | {r["records_donor_conflict"]} |

## Methods draft

We used methylaudit {__version__} with the primary grouping policy. Of {int(bench.sum())} evaluation
records, {n} shared an array group with training. Across {len(sizes)} folds, {cross} documented
donor groups and {waiting} additional candidate groups crossed folds. Donor status was
unknown for {r["records_donor_unknown"]} of {len(groups)} records. There were {pending} pending pairs
and {r["records_donor_conflict"]} records with conflicting donor evidence.

Add the data sources, screening settings, review evidence, treatment of unresolved links
and performance comparison before publication. This summary does not estimate accuracy.
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folds", type=Path)
    parser.add_argument("pairs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--simulated", action="store_true", help="label a simulation explicitly")
    args = parser.parse_args()
    text = render(pd.read_csv(args.folds, dtype=str), pd.read_csv(args.pairs, dtype=str),
                  simulated=args.simulated)
    with args.output.open("x", encoding="utf-8", newline="\n") as f:
        f.write(text)


if __name__ == "__main__":
    main()
