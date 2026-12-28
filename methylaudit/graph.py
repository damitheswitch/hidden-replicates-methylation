"""Evidence-labelled, joint train/evaluation component policies.

Components encode candidate connectivity only. They do not certify identity.
"""

from dataclasses import dataclass
import pandas as pd


@dataclass
class GraphResult:
    ledger: pd.DataFrame
    masks: pd.DataFrame
    checks: dict


NOT_REUSE = ["different_donor", "same_donor_distinct", "rejected"]
DISPOSITIONS = {"unreviewed", "unresolved", "confirmed", *NOT_REUSE}


def prepare(records, pairs, *, reviewed_only=False):
    """Validate records and pairs, and mark the pairs that join records under each policy."""
    r = records.copy()
    e = pairs.copy()
    required = {"dataset_id", "sample_id", "partition"}
    if not required.issubset(r):
        raise ValueError("records require dataset_id, sample_id, partition")
    if not {
        "dataset_a",
        "sample_a",
        "dataset_b",
        "sample_b",
        "evidence",
        "disposition",
    }.issubset(e):
        raise ValueError("missing pair evidence fields")
    if (
        r[list(required)].isna().any().any()
        or e[
            [
                "dataset_a",
                "sample_a",
                "dataset_b",
                "sample_b",
                "evidence",
                "disposition",
            ]
        ]
        .isna()
        .any()
        .any()
    ):
        raise ValueError("missing identifiers or evidence")
    r["key"] = list(zip(r.dataset_id.astype(str), r.sample_id.astype(str)))
    if r.key.duplicated().any():
        raise ValueError("duplicate composite record key")
    if not set(r.partition).issubset({"train", "bench"}):
        raise ValueError("partition must be train or bench")
    e["a"] = list(zip(e.dataset_a.astype(str), e.sample_a.astype(str)))
    e["b"] = list(zip(e.dataset_b.astype(str), e.sample_b.astype(str)))
    allowed = {"same_array", "exact_profile", "correlation_candidate", "unresolved"}
    if not set(e.evidence).issubset(allowed) or not set(e.disposition).issubset(DISPOSITIONS):
        raise ValueError("unknown evidence or disposition")
    keys = set(r.key)
    edgekeys = [tuple(sorted((a, b))) for a, b in zip(e.a, e.b)]
    if any(a == b or a not in keys or b not in keys for a, b in edgekeys):
        raise ValueError("pair contains invalid or unknown endpoint")
    if len(set(edgekeys)) != len(edgekeys):
        raise ValueError("duplicate unordered pair")
    if (e.evidence.eq("same_array") & e.disposition.isin(NOT_REUSE[:2])).any():
        raise ValueError(
            "a same_array pair cannot be reviewed as different_donor or same_donor_distinct; "
            "correct its evidence or mark it rejected"
        )
    allowed_edge = ~e.disposition.isin(NOT_REUSE)
    if reviewed_only:
        allowed_edge &= e.disposition.eq("confirmed")
    confirmed = e.disposition.eq("confirmed")
    e["primary_edge"] = allowed_edge & (
        e.evidence.isin(["same_array", "exact_profile"]) | confirmed
    )
    e["candidate_edge"] = allowed_edge & (e.evidence.ne("unresolved") | confirmed)
    return r, e


def build_partitions(records, pairs, *, benchmark_population_size=None, reviewed_only=False):
    """Create within and combined masks from labelled relationship edges.

    records: DataFrame with dataset_id, sample_id, and partition. pairs: DataFrame
    with endpoint keys, evidence, and disposition. benchmark_population_size:
    optional total benchmark count for scope reporting. reviewed_only: use only pairs whose
    disposition is confirmed. Contradictory components
    are quarantined. The integer primary_group and candidate_group columns of masks can be
    passed as groups to scikit-learn GroupKFold. Returns a GraphResult containing ledger, masks, and checks."""
    r, e = prepare(records, pairs, reviewed_only=reviewed_only)
    negatives = e[e.disposition.isin(["different_donor", "same_donor_distinct"])]
    n_bench = int((r.partition == "bench").sum())
    if benchmark_population_size is not None and benchmark_population_size < n_bench:
        raise ValueError("population size is smaller than scoped records")
    checks = {
        "coverage": {
            "scoped_records": len(r),
            "scoped_benchmark_records": n_bench,
            "declared_benchmark_population": benchmark_population_size,
            "outside_scope": None
            if benchmark_population_size is None
            else int(benchmark_population_size - n_bench),
        }
    }
    out = r.copy()
    lookup = r.set_index("key").partition.to_dict()
    for policy in ["primary", "candidate"]:
        par = {}
        size = {}

        def find(x):
            if x not in par:
                par[x] = x
                size[x] = 1
            root = x
            while par[root] != root:
                root = par[root]
            while par[x] != x:
                parent = par[x]
                par[x] = root
                x = parent
            return root

        def union(a, b):
            a = find(a)
            b = find(b)
            if a == b:
                return
            if size[a] < size[b]:
                a, b = b, a
            par[b] = a
            size[a] += size[b]

        for row in e[e[policy + "_edge"]].itertuples():
            union(row.a, row.b)
        groups = {}
        for x in list(par):
            groups.setdefault(find(x), []).append(x)
        bad = {
            find(row.a)
            for row in negatives.itertuples()
            if row.a in par and row.b in par and find(row.a) == find(row.b)
        }
        tr = {find(k) for k in r.loc[r.partition == "train", "key"] if k in par}
        out[policy + "_component"] = [
            min(groups[find(k)]) if k in par else k for k in r.key
        ]
        number = {c: i for i, c in enumerate(sorted(set(out[policy + "_component"])))}
        out[policy + "_group"] = out[policy + "_component"].map(number)
        out[policy + "_quarantine"] = [k in par and find(k) in bad for k in r.key]
        for order in ["first", "last"]:
            within = set()
            combined = set()
            for root, members in groups.items():
                candidates = sorted(k for k in members if lookup[k] == "bench")
                if root in bad or not candidates:
                    continue
                chosen = candidates[0] if order == "first" else candidates[-1]
                within.add(chosen)
                if root not in tr:
                    combined.add(chosen)
            single = {k for k in r.loc[r.partition == "bench", "key"] if k not in par}
            out[policy + "_within_" + order] = [
                k in within or k in single for k in r.key
            ]
            out[policy + "_combined_" + order] = [
                k in combined or k in single for k in r.key
            ]
        kept = out.loc[out[policy + "_combined_first"], "key"]
        retained_train_paths = sum(k in par and find(k) in tr for k in kept)
        retained_contradictions = sum(k in par and find(k) in bad for k in kept)
        if retained_train_paths or retained_contradictions:
            raise AssertionError("partition safety validation failed")
        checks[policy] = {
            "edges": int(e[policy + "_edge"].sum()),
            "unreviewed_edges": int(
                (e[policy + "_edge"] & e.disposition.eq("unreviewed")).sum()
            ),
            "contradictory_components": len(bad),
            "retained_train_paths": retained_train_paths,
            "retained_contradictions": retained_contradictions,
        }
    return GraphResult(e, out, checks)
