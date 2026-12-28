"""Array, donor and source-family groups, and a check that folds respect them.

The layers are nested: an array group lies in one donor group, a donor group in one
source family. Donors come from supplied identifiers and reviewed pairs only; the package
does not discover them, so every record whose donor is not documented stays 'unknown'.
Two more labels, array_candidate_group and donor_candidate_group, also join the pairs
nobody has reviewed yet."""

import warnings

import numpy as np
import pandas as pd

from .graph import prepare

LEVELS = ("array_group", "donor_group", "source_family_group")
CANDIDATE = "donor_candidate_group"
ARRAY_CANDIDATE = "array_candidate_group"
# entries that say a label is missing; read as a label they would join unrelated records
BLANK = {
    "", "?", "-", "--", ".", "na", "n/a", "#n/a", "nan", "<na>", "none", "null", "nil", "unknown", "unk",
    "missing", "not available", "not applicable", "not collected", "not provided", "not reported",
    "not recorded", "not specified", "undetermined", "unspecified",
}


def _components(keys, edges):
    par = {k: k for k in keys}

    def find(x):
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x

    for a, b in edges:
        a, b = find(a), find(b)
        if a != b:
            par[max(a, b)] = min(a, b)  # the smallest key is the root: labels ignore order
    return {k: find(k) for k in keys}


def _star(keys, labels):
    first, out = {}, []
    for k, v in zip(keys, labels):
        if v is not None:
            out.append((first.setdefault(v, k), k))
    return out


def relationship_groups(records, pairs, *, policy="primary", reviewed_only=False):
    """Label every record with its array, donor and source-family group.

    records, pairs: as for build_partitions. records may add donor_id, donor_scope (the
    study within which donor_id is unique; default: the dataset) and source_family.
    policy: 'primary' or 'candidate' pairs join array groups. Pairs reviewed as
    same_donor_distinct join donor groups only. Entries such as 'unknown' or 'n/a' count as
    missing. Returns records with array_group, donor_group and source_family_group
    (integers), array_candidate_group and donor_candidate_group (array_group and donor_group
    joined further by every candidate pair that is still unreviewed, whatever policy and
    reviewed_only say) and donor_status: recorded (an
    identifier exists in the group), linked (joined to another record, no identifier),
    unknown, or conflict (the group holds a different_donor pair or two identifiers of one
    scope). SNP agreement is never used here: it is a hint for the reviewer."""
    if policy not in ("primary", "candidate"):
        raise ValueError("policy must be 'primary' or 'candidate'")
    r, e = prepare(records, pairs, reviewed_only=reviewed_only)
    keys = sorted(r.key)

    def column(name):
        if name not in r:
            return [None] * len(r)
        text = [None if pd.isna(v) else str(v).strip() for v in r[name]]
        return [None if v is None or v.casefold() in BLANK else v for v in text]

    scope = [s or f"dataset:{d}" for s, d in zip(column("donor_scope"), r.dataset_id.astype(str))]
    donor = [None if d is None else (s, d) for s, d in zip(scope, column("donor_id"))]
    link = lambda q: list(zip(q.a, q.b))  # noqa: E731
    array = link(e[e[policy + "_edge"]])
    same = link(e[e.disposition == "same_donor_distinct"])
    A = _components(keys, array)
    donor_edges = array + same + _star(r.key, donor)
    D = _components(keys, donor_edges)
    F = _components(keys, donor_edges + _star(r.key, column("source_family")))
    # whatever the evidence says: a listed pair counts until somebody settles it
    pending = e.disposition.isin(["unreviewed", "unresolved"])
    B = _components(keys, array + link(e[pending]))
    C = _components(keys, donor_edges + link(e[pending]))
    conflict = {D[a] for a, b in link(e[e.disposition == "different_donor"]) if D[a] == D[b]}
    # arrays reviewed as distinct, yet joined into one array group
    conflict |= {D[a] for a, b in same if A[a] == A[b]}
    ids = {}
    for k, d in zip(r.key, donor):
        if d is not None:
            ids.setdefault(D[k], {}).setdefault(d[0], set()).add(d[1])
    conflict |= {g for g, s in ids.items() if any(len(v) > 1 for v in s.values())}
    size = pd.Series(D).value_counts()
    r["donor_status"] = [
        "conflict"
        if D[k] in conflict
        else "recorded"
        if D[k] in ids
        else "linked"
        if size[D[k]] > 1
        else "unknown"
        for k in r.key
    ]
    for name, g in zip((*LEVELS, ARRAY_CANDIDATE, CANDIDATE), (A, D, F, B, C)):
        number = {v: i for i, v in enumerate(sorted(set(g.values())))}
        r[name] = [number[g[k]] for k in r.key]
    return r.drop(columns="key")


def check_folds(groups, fold, level="donor_group", *, strict=True):
    """Report groups that cross folds, and how many records have no documented donor.

    groups: output of relationship_groups. fold: one label per row. With strict, crossing
    groups raise ValueError. A pass covers documented relationships only, so the report also
    counts groups that unreviewed candidate pairs would join and that cross folds
    (unreviewed_crossing_groups), and warns about them. At level array_group it also states
    how many documented donors cross, which that level allows. Review those pairs, or build the
    folds from donor_candidate_group."""
    if level not in (*LEVELS, CANDIDATE):
        raise ValueError(f"level must be one of {(*LEVELS, CANDIDATE)}")
    if groups[level].isna().any():
        raise ValueError(f"every record needs a {level}")
    fold = list(fold)
    if len(fold) != len(groups) or pd.isna(pd.Series(fold, dtype=object)).any():
        raise ValueError("every record needs a fold")
    n = pd.Series(fold).groupby(groups[level].to_numpy()).nunique()
    crossing = [int(g) for g in n[n > 1].index]
    donors = None
    if level == "array_group" and "donor_group" in groups:
        donors = int((pd.Series(fold).groupby(groups.donor_group.to_numpy()).nunique() > 1).sum())
    status = groups.donor_status.value_counts()
    waiting = []
    if level != CANDIDATE:
        wider = ARRAY_CANDIDATE if level == "array_group" else CANDIDATE
        if wider not in groups:
            waiting = None
        else:
            g = pd.DataFrame(
                {"c": groups[wider].to_numpy(), "d": groups[level].to_numpy(), "f": fold}
            ).groupby("c")
            # several groups of this level joined only by unreviewed pairs, in different folds
            waiting = [int(c) for c in g.f.nunique().index[(g.f.nunique() > 1) & (g.d.nunique() > 1)]]
    report = {
        "level": level,
        "records": len(groups),
        "crossing_groups": crossing,
        "unreviewed_crossing_groups": waiting,
        "records_in_unreviewed_crossing_groups": None
        if waiting is None
        else int(groups[wider].isin(waiting).sum())
        if waiting
        else 0,
        "donor_groups_crossing": donors,
        "records_per_fold": {str(k): int(v) for k, v in pd.Series(fold).value_counts().sort_index().items()},
        "records_donor_unknown": int(status.get("unknown", 0)),
        "records_donor_conflict": int(status.get("conflict", 0)),
    }
    report["statement"] = (
        f"{len(crossing)} {'' if level == CANDIDATE else 'documented '}{level}s cross folds; "
        + (
            "unreviewed candidate pairs were not checked; "
            if waiting is None
            else ""
            if level == CANDIDATE
            else f"unreviewed candidate pairs join {len(waiting)} further groups "
            f"({report['records_in_unreviewed_crossing_groups']} records) that cross folds; "
        )
        + (f"{donors} documented donor_groups cross folds; " if donors else "")
        + (
            f"{report['records_donor_conflict']} records have conflicting donor evidence; "
            if report["records_donor_conflict"]
            else ""
        )
        + "the donor of "
        f"{report['records_donor_unknown']} of {len(groups)} records is unknown"
    )
    if strict and crossing:
        raise ValueError(report["statement"])
    if waiting:
        warnings.warn(report["statement"], stacklevel=2)
    return report


def assign_folds(groups, k=5, level="donor_group"):
    """Balanced, repeatable folds that keep each group whole: largest group first, to the
    fold with the fewest records. Returns an integer array."""
    size = groups[level].value_counts()
    if k < 2 or len(size) < k:
        raise ValueError(f"k must be from 2 to the number of groups ({len(size)})")
    order = sorted(size.index, key=lambda g: (-size[g], g))
    load = np.zeros(k, int)
    to = {}
    for g in order:
        to[g] = int(load.argmin())
        load[to[g]] += size[g]
    return groups[level].map(to).to_numpy()
