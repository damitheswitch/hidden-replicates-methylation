import pandas as pd
import pytest
from methylaudit import build_partitions


def test_composite_keys_transitive_train_and_representatives():
    r = pd.DataFrame(
        [
            ("t", "s", "train"),
            ("a", "s", "bench"),
            ("b", "s", "bench"),
            ("c", "s", "bench"),
        ],
        columns=["dataset_id", "sample_id", "partition"],
    )
    e = pd.DataFrame(
        [
            ("t", "s", "a", "s", "exact_profile", "unreviewed"),
            ("a", "s", "b", "s", "exact_profile", "unreviewed"),
            ("b", "s", "c", "s", "exact_profile", "unreviewed"),
        ],
        columns=[
            "dataset_a",
            "sample_a",
            "dataset_b",
            "sample_b",
            "evidence",
            "disposition",
        ],
    )
    x = build_partitions(r, e).masks.set_index("dataset_id")
    assert not x.loc[["a", "b", "c"], "primary_combined_first"].any()
    assert x.loc["a", "primary_within_first"] and x.loc["c", "primary_within_last"]


def test_contradiction_quarantines_transitive_component():
    r = pd.DataFrame(
        [("a", "1", "bench"), ("b", "2", "bench"), ("c", "3", "bench")],
        columns=["dataset_id", "sample_id", "partition"],
    )
    e = pd.DataFrame(
        [
            ("a", "1", "b", "2", "correlation_candidate", "unreviewed"),
            ("b", "2", "c", "3", "correlation_candidate", "unreviewed"),
            ("a", "1", "c", "3", "correlation_candidate", "different_donor"),
        ],
        columns=[
            "dataset_a",
            "sample_a",
            "dataset_b",
            "sample_b",
            "evidence",
            "disposition",
        ],
    )
    z = build_partitions(r, e)
    assert z.checks["candidate"]["contradictory_components"] == 1
    assert z.masks.candidate_quarantine.all()
    assert not z.masks.candidate_within_first.any()


def test_missing_ids_and_unknown_evidence_rejected():
    r = pd.DataFrame(
        [("a", None, "train")], columns=["dataset_id", "sample_id", "partition"]
    )
    e = pd.DataFrame(
        columns=[
            "dataset_a",
            "sample_a",
            "dataset_b",
            "sample_b",
            "evidence",
            "disposition",
        ]
    )
    with pytest.raises(ValueError):
        build_partitions(r, e)


import numpy as np
from methylaudit import best_matches


def test_missingness_enforces_joint_coverage():
    train = np.array([[0.0, 1.0, np.nan, 0.2]])
    test = np.array([[0.0, 1.0, 0.5, np.nan]])
    r, i, n = best_matches(train, test, min_joint=3)
    assert np.isnan(r[0]) and i[0] == -1 and n[0] == 0


def test_complete_path_respects_minimum_and_constant_profiles():
    with pytest.raises(ValueError):
        best_matches(np.ones((1, 3)), np.ones((1, 3)), min_joint=4)
    r, i, n = best_matches(np.ones((1, 4)), np.ones((1, 4)), min_joint=2)
    assert np.isnan(r[0]) and i[0] == -1 and n[0] == 0


def test_donor_link_is_not_copy_and_coverage_unknown_is_explicit():
    r = pd.DataFrame(
        [("a", "1", "train"), ("b", "2", "bench")],
        columns=["dataset_id", "sample_id", "partition"],
    )
    e = pd.DataFrame(
        [("a", "1", "b", "2", "correlation_candidate", "same_donor_distinct")],
        columns=[
            "dataset_a",
            "sample_a",
            "dataset_b",
            "sample_b",
            "evidence",
            "disposition",
        ],
    )
    z = build_partitions(r, e, benchmark_population_size=3)
    assert z.checks["coverage"]["outside_scope"] == 2
    assert z.masks.loc[z.masks.partition == "bench", "candidate_combined_first"].all()


def test_long_chain_iterative_deterministic_and_quarantine():
    n = 1200
    records = pd.DataFrame(
        [("d", f"{i:04}", "train" if i == 0 else "bench") for i in range(n)],
        columns=["dataset_id", "sample_id", "partition"],
    )
    edges = pd.DataFrame(
        [
            ("d", f"{i:04}", "d", f"{i + 1:04}", "exact_profile", "unreviewed")
            for i in range(n - 1)
        ],
        columns=[
            "dataset_a",
            "sample_a",
            "dataset_b",
            "sample_b",
            "evidence",
            "disposition",
        ],
    )
    a = build_partitions(records, edges).masks.set_index("sample_id")
    b = build_partitions(records, edges.iloc[::-1]).masks.set_index("sample_id")
    for policy in ["primary", "candidate"]:
        assert all(x == ("d", "0000") for x in a[policy + "_component"])
        for name in [
            "component",
            "quarantine",
            "within_first",
            "within_last",
            "combined_first",
            "combined_last",
        ]:
            assert a[policy + "_" + name].equals(b[policy + "_" + name])
        assert (
            a.loc["0001", policy + "_within_first"]
            and a.loc["1199", policy + "_within_last"]
        )
        assert not a[policy + "_combined_first"].any()
    neg = pd.DataFrame(
        [("d", "0000", "d", "1199", "correlation_candidate", "different_donor")],
        columns=edges.columns,
    )
    q = build_partitions(records, pd.concat([edges, neg], ignore_index=True))
    assert q.masks.primary_quarantine.all() and q.masks.candidate_quarantine.all()
    assert (
        q.checks["primary"]["contradictory_components"]
        == q.checks["candidate"]["contradictory_components"]
        == 1
    )
