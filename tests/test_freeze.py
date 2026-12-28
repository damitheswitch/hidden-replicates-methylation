"""Behaviour fixed for the frozen release. Each block names the fault it guards against."""

import itertools
import json
import sys
import warnings

import numpy as np
import pandas as pd
import pytest

from methylaudit import (
    assign_folds,
    audit,
    best_matches,
    build_partitions,
    calibrate_threshold,
    candidate_pairs,
    check_folds,
    relationship_groups,
    save,
    snp_concordance,
)
from methylaudit.cli import console, main
from methylaudit.core import _score_blocks
from methylaudit.evidence import _ahead_of_gap
from methylaudit.report import code_hash, review_burden
from methylaudit.validate import check_matrix

P = 1500


def profiles(n=40, p=P, seed=0, sd=0.03):
    rng = np.random.default_rng(seed)
    return np.clip(rng.beta(0.4, 0.4, p) + rng.normal(0, sd, (n, p)), 0, 1), rng


def table(X, name, start=0):
    return pd.DataFrame(X.T, [f"cg{i}" for i in range(X.shape[1])], [f"{name}{i + start}" for i in range(len(X))])


def noisy(X, rng, sd=0.004):
    return np.clip(X + rng.normal(0, sd, X.shape), 0, 1)


def run(tr, te, *a, **k):
    """audit() on small matrices, without the call-rate filter unless a test asks for it."""
    return audit(tr, te, *a, **{"min_joint": 500, "cpg_call_rate": None, **k})


def at(X, r, rng, along=None):
    """Profiles with an exact correlation r to the rows of X."""
    z = rng.normal(0, 1, X.shape) if along is None else along
    c = X - X.mean(1, keepdims=True)
    z = z - z.mean(1, keepdims=True)
    z = z - c * ((z * c).sum(1) / (c * c).sum(1))[:, None]
    scale = np.sqrt((c**2).sum(1) / (z**2).sum(1))[:, None]
    return X + z * scale * np.sqrt(1 / np.asarray(r, float).reshape(-1, 1) ** 2 - 1)


# ---- several copies of one record
def test_second_copy_is_listed_exported_and_grouped():
    X, rng = profiles()
    tr = table(np.vstack([X, noisy(X[:5], rng)]), "tr")  # tr40-44 repeat tr0-4
    te = table(np.vstack([noisy(X[:10], rng), noisy(X[:2], rng)]), "te")
    res = run(tr, te)
    top2 = res.neighbors[res.neighbors["rank"] <= 2].groupby("test_id").train_id.apply(set)
    assert all(top2[f"te{i}"] == {f"tr{i}", f"tr{i + 40}"} for i in range(5))
    assert (res.matches.n_close[:5] >= 2).all()
    records, pairs = candidate_pairs(res)
    got = set(zip(pairs.sample_a, pairs.sample_b))
    truth = {(f"tr{i}", f"te{i}") for i in range(10)} | {(f"tr{i + 40}", f"te{i}") for i in range(5)}
    truth |= {("tr0", "te10"), ("tr40", "te10"), ("tr1", "te11"), ("tr41", "te11")}
    assert truth <= got
    assert not pairs.duplicated(["dataset_a", "sample_a", "dataset_b", "sample_b"]).any()
    g = build_partitions(records, pairs).masks.set_index("sample_id").candidate_group
    assert g[["tr0", "tr40", "te0", "te10"]].nunique() == 1


def test_weak_mutual_pairs_bring_no_companions():
    # Unrelated people of one tissue: everyone is close to everyone.
    X, rng = profiles(80, p=6000, sd=0.045)
    res = run(table(X[:40], "tr"), table(X[40:], "te"))
    records, pairs = candidate_pairs(res)
    assert (res.matches.n_close > 1).mean() > 0.5 and not res.matches.is_copy.any()
    assert set(pairs.reason) <= {"mutual", "clear_margin"} and len(pairs) <= 40
    m = res.matches[res.matches.is_mutual_nn]
    assert (m.margin < 0.001).any() and set(m.index) <= set(pairs.sample_b)  # mutual is enough
    assert build_partitions(records, pairs).masks.groupby("candidate_group").size().max() < 10


def test_companions_come_from_either_side_of_a_strong_pair_only():
    rng = np.random.default_rng(3)
    X = rng.random((6, 4000))
    # te0 equals tr0; te1 is within 0.001 of tr0's best match; te2 is not
    Y = np.vstack([X[0], at(X[[0, 0]], [0.9995, 0.9985], rng), at(X[3:4], 0.9, rng)])
    Y = np.vstack([Y, at(X[3:4], 0.8995, rng)])
    res = run(table(X, "tr"), table(Y, "te"), value_scale="any", fallback_threshold=1.1)
    why = candidate_pairs(res)[1].set_index("sample_b").reason.to_dict()
    assert why["te0"] == "mutual" and why["te3"] == "mutual"
    assert why["te1"] == "clear_margin"  # its own best match, far ahead of the runner-up
    # the same, when a second training record hides the margin
    Z = np.vstack([X, at(X[:1], 0.9999, rng)])
    res = run(table(Z, "tr"), table(Y, "te"), value_scale="any", fallback_threshold=1.1)
    q = candidate_pairs(res)[1]
    got = {(a, b): c for a, b, c in zip(q.sample_a, q.sample_b, q.reason)}
    assert got[("tr6", "te0")] == "companion" and {("tr0", "te1"), ("tr6", "te1")} <= set(got)
    assert got[("tr6", "te2")] == "companion"  # two copies ahead of te2's widest gap
    assert not any(a == "tr3" and c == "companion" for (a, b), c in got.items())


@pytest.mark.parametrize("copies, sd", [(2, 0.01), (2, 0.03), (3, 0.02), (5, 0.02)])
def test_reprocessed_copies_in_training_are_all_listed(copies, sd):
    # None reaches the threshold, and the first copy hides the margin of the second.
    X, rng = profiles(50, p=4000, sd=0.05)
    k = 8
    tr = table(np.vstack([noisy(X, rng, 0.03), *[noisy(X[:k], rng, sd) for _ in range(copies - 1)]]), "tr")
    tr.columns = [f"tr{i}" for i in range(50)] + [f"c{j}_{i}" for j in range(1, copies) for i in range(k)]
    te = table(np.vstack([noisy(X[:k], rng, 0.045), noisy(X[:k], rng, 0.045)]), "te")
    res = run(tr, te)
    assert not res.matches.is_copy.any()
    q = candidate_pairs(res)[1]
    truth = {(f"tr{i}", f"te{i + h}") for i in range(k) for h in (0, k)}
    truth |= {(f"c{j}_{i}", f"te{i + h}") for j in range(1, copies) for i in range(k) for h in (0, k)}
    assert truth <= set(zip(q.sample_a, q.sample_b)) and len(q) <= len(truth) + 2


def test_strong_pairs_bring_companions_without_a_clear_gap():
    rng = np.random.default_rng(12)
    X = rng.random((4, 4000))
    X = np.vstack([X, at(X[[0] * 6], 0.99999, rng)])  # seven copies: too many for a clear gap
    seven = {"tr0", *(f"tr{i}" for i in range(4, 10))}
    te = table(at(X[:1], 0.9990, rng), "te")
    got = lambda t: set(candidate_pairs(run(table(X, "tr"), te, value_scale="any", fallback_threshold=t))[1].sample_a)  # noqa: E731
    assert got(0.9975) == seven  # reaching the threshold is strong
    assert len(got(1.1)) == 1
    # seen from the training side: te1 is close to the best match of tr0, te2 is not
    te = table(np.vstack([X[:1], at(X[[0, 0]], [0.9995, 0.9985], rng)]), "te")
    q = candidate_pairs(run(table(X, "tr"), te, value_scale="any", fallback_threshold=1.1))[1]
    assert q[(q.sample_a == "tr0") & (q.sample_b == "te1")].reason.tolist() == ["companion"]
    assert "te2" not in set(q.sample_b)


def test_the_widest_gap_ends_the_copies():
    def listed(*r, tol=0.001):
        n = pd.DataFrame({"test_id": "t", "rank": range(1, len(r) + 1), "train_id": list("abcdefghij")[: len(r)], "r": r})
        return "".join(a for a, _ in _ahead_of_gap(n.sample(frac=1, random_state=1), tol))

    assert listed(0.99, 0.98, 0.95, 0.949) == "ab"
    assert listed(0.99, 0.95, 0.94, 0.939) == "a"
    assert listed(0.99, 0.9895, 0.9890) == ""  # no gap of 0.001
    assert listed(0.99, 0.989) == "a" and listed(0.99, 0.98901) == ""  # exactly 0.001 counts
    assert listed(*[0.99] * 5, 0.95) == "abcde" and listed(*[0.99] * 6, 0.95) == ""
    assert listed(0.99, *[0.98] * 5, 0.95) == "a"  # too many before the widest gap: nearest only
    assert listed(0.99) == ""


def test_reaching_the_threshold_is_enough_for_export():
    rng = np.random.default_rng(6)
    X = rng.random((4, 4000))
    X = np.vstack([X, at(X[:1], 0.99995, rng)])  # tr0 and tr4 are two copies: no clear margin
    te = table(np.vstack([X[0], at(X[:1], 0.9980, rng)]), "te")  # te0 takes the mutual place
    res = run(table(X, "tr"), te, value_scale="any")
    m = res.matches.loc["te1"]
    assert m.is_copy and not m.is_mutual_nn and m.margin < 0.001
    q = candidate_pairs(res)[1]
    assert q[(q.sample_a == m.best_train_id) & (q.sample_b == "te1")].reason.tolist() == ["threshold"]


def test_second_test_copy_of_one_array_is_exported():
    X, rng = profiles(60)
    te = table(np.vstack([noisy(X[:15], rng, 0.030), noisy(X[:15], rng, 0.040)]), "te")
    res = run(table(X, "tr"), te)
    m = res.matches
    lost_before = ~m.is_mutual_nn & ~m.is_copy
    assert lost_before.sum() >= 10 and (m.margin[lost_before] >= 0.001).all()
    q = candidate_pairs(res)[1]
    got = set(zip(q.sample_a, q.sample_b))
    assert {(f"tr{i}", f"te{i + k}") for i in range(15) for k in (0, 15)} <= got
    assert set(q[q.sample_b.isin(m.index[lost_before])].reason) == {"clear_margin"}


def test_margin_decides_export_and_n_close_at_the_companion_margin():
    rng = np.random.default_rng(8)
    X = rng.random((2, 4000))
    y = X[0:1]
    # the runner-up is 0.0008 or 0.0012 behind; te1 (equal to tr0) takes the mutual place
    for gap, close, exported in ((0.0008, 2, False), (0.0012, 1, True)):
        q = at(y, 0.95, rng)
        rivals = at(q, 0.95 - gap, rng)
        res = run(table(np.vstack([y, rivals]), "tr"), table(np.vstack([q, y]), "te"), value_scale="any")
        assert res.matches.n_close["te0"] == close and res.matches.margin["te0"] == pytest.approx(gap, abs=1e-5)
        pairs = candidate_pairs(res)[1]
        why = pairs[(pairs.sample_a == "tr0") & (pairs.sample_b == "te0")].reason.tolist()
        assert why == (["clear_margin"] if exported and not res.matches.is_mutual_nn["te0"] else why)
        assert bool(why) == (exported or bool(res.matches.is_mutual_nn["te0"]))


def test_review_list_puts_the_clearest_evidence_first():
    X, rng = profiles(40)
    Y = np.vstack([noisy(X[:3], rng, 0.05), noisy(X[3:6], rng, 0.01), X[6:8]])
    q = candidate_pairs(run(table(X, "tr"), table(Y, "te")))[1]
    q = q[q.reason != "companion"]
    assert q.evidence.iloc[:2].eq("exact_profile").all()
    rest = q[q.evidence.eq("correlation_candidate")].margin.dropna()
    assert len(rest) >= 6 and rest.is_monotonic_decreasing
    records, _ = candidate_pairs(run(table(X, "tr"), table(Y, "te")))
    assert records.partition.value_counts().to_dict() == {"train": 40, "bench": 8}


@pytest.mark.parametrize("missing", [0, 0.02, 0.4])
def test_neighbour_lists_match_brute_force(missing):
    X, rng = profiles(30)
    Y = np.vstack([noisy(X[:8], rng), profiles(6, seed=0)[0]])
    for A in (X, Y):
        A[rng.random(A.shape) < missing] = np.nan
    tr, te = table(X, "tr"), table(Y, "te")
    res = run(tr, te, min_joint=300, top_k=5)
    R = pd.concat([te, tr], axis=1).corr().loc[te.columns, tr.columns]
    for t, q in res.neighbors.groupby("test_id"):
        s = R.loc[t].sort_values(ascending=False)[:5]
        assert list(q.train_id) == list(s.index)
        assert np.abs(q.r.to_numpy() - s.to_numpy()).max() < 1e-6
    for t, q in res.reverse_neighbors.groupby("train_id"):
        assert list(q.test_id) == list(R[t].sort_values(ascending=False)[:5].index)
    j = (tr["tr0"].notna() & te["te0"].notna()).sum()
    row = res.neighbors[(res.neighbors.test_id == "te0") & (res.neighbors.train_id == "tr0")].iloc[0]
    assert row.n_joint == j and row.joint_fraction == pytest.approx(j / P)


def test_result_does_not_depend_on_blocks_or_input_order_when_copies_tie():
    X, rng = profiles(60)
    X = np.vstack([X, X[:10]])  # bit-identical duplicates
    X[rng.random(X.shape) < 0.02] = np.nan
    X[60:] = X[:10]
    Y = np.vstack([noisy(np.nan_to_num(X[:20], nan=0.5), rng), noisy(np.nan_to_num(X[:5], nan=0.5), rng)])
    Y[20:] = Y[:5]
    tr, te = table(X, "tr"), table(Y, "te")
    ref = run(tr, te)
    for chunk in (1, 7, 16):
        x = run(tr, te, chunk=chunk)
        pd.testing.assert_frame_equal(ref.neighbors, x.neighbors)
        pd.testing.assert_frame_equal(ref.matches, x.matches)
    x = run(tr.iloc[:, ::-1], te)
    pd.testing.assert_frame_equal(ref.neighbors, x.neighbors)
    m = ref.matches
    assert (m.reverse_rank[20:].to_numpy() == m.reverse_rank[:5].to_numpy()).all()  # ties share a rank
    assert m.best_train_id["te0"] == "tr0"  # tr0 and tr60 are equal; the first identifier wins


# ---- bad input
def bad(kind):
    X, rng = profiles(12)
    tr, te = table(X, "tr"), table(noisy(X[:4], rng), "te")
    trm = pd.DataFrame({"barcode": [f"57305040{i:02d}_R01C01" for i in range(12)]}, tr.columns)
    tem = pd.DataFrame({"barcode": list(trm.barcode[:4])}, te.columns)
    if kind == "infinite value":
        tr.iloc[3, 5] = np.inf
    elif kind == "missing-value code":
        te.iloc[3, 1] = -9
    elif kind == "M-values":
        tr = np.log2((tr + 0.01) / (1.01 - tr))
    elif kind == "metadata of other samples":
        tem.index = [f"other{i}" for i in range(4)]
    elif kind == "Barcode, not barcode":
        tem = tem.rename(columns={"barcode": "Barcode"})
    elif kind == "repeated sample":
        te.columns = ["te0", "te0", "te2", "te3"]
    elif kind == "repeated CpG":
        tr.index = ["cg0", *tr.index[:-1]]
    elif kind == "repeated metadata row":
        tem.index = ["te0", "te0", "te2", "te3"]
    elif kind == "slightly negative":
        te.iloc[3, 1] = -0.001
    elif kind == "text ages":
        trm["age"] = "45 years"
    elif kind == "text values":
        te["te1"] = te["te1"].astype(str)
    return tr, te, trm, tem


@pytest.mark.parametrize(
    "kind, message",
    [
        ("infinite value", "infinite"),
        ("missing-value code", "beta values"),
        ("M-values", "beta values"),
        ("slightly negative", "beta values"),
        ("text ages", "ages must be numbers, found '45 years'"),
        ("metadata of other samples", "no row matches"),
        ("Barcode, not barcode", "'Barcode' found"),
        ("repeated sample", "sample identifiers must be unique"),
        ("repeated CpG", "feature identifiers must be unique"),
        ("repeated metadata row", "sample identifiers must be unique"),
        ("text values", "non-numeric"),
    ],
)
def test_bad_input_is_refused(kind, message):
    with pytest.raises(ValueError, match=message):
        run(*bad(kind))


def test_rounding_beyond_one_is_accepted_and_ages_keep_their_sign():
    tr, te, trm, tem = bad("")
    te.iloc[3, 1] = 1.0000001
    trm["age"], tem["age"] = "40", 45
    m = run(tr, te, trm, tem).matches
    assert (m.delta_age == 5).all() and (m.train_age == 40).all()


def test_metadata_and_features_are_joined_by_name():
    X, rng = profiles(12)
    tr, te = table(X, "tr"), table(noisy(X[:4], rng), "te")
    a = pd.DataFrame({"dataset": [f"A{i}" for i in range(12)], "age": range(40, 52)}, tr.columns)
    a["barcode"] = [f"573050{i:04d}_R01C01" for i in range(12)]
    b = pd.DataFrame({"dataset": ["B"] * 4, "age": range(45, 49), "barcode": list(a.barcode[:4])}, te.columns)
    ref = run(tr, te, a, b)
    assert list(ref.matches.train_dataset) == ["A0", "A1", "A2", "A3"] and (ref.matches.delta_age == 5).all()
    x = run(tr, te.iloc[::-1], a.iloc[rng.permutation(12)], b.iloc[::-1])
    pd.testing.assert_frame_equal(ref.matches, x.matches)
    assert len(x.shared_barcodes) == 4 and x.matches.same_barcode.all()
    # same chip, other position: not the same array; same name in another dataset: not the same record
    c = b.assign(barcode=[v.replace("R01", "R02") for v in b.barcode])
    assert not run(tr, te, a, c).matches.same_barcode.any()
    names = te.rename(columns=lambda n: n.replace("te", "tr"))
    assert not run(tr, names, a, b.set_index(names.columns)).matches.same_record.any()
    with pytest.warns(UserWarning, match="one table only"):
        run(tr, te, a, b.drop(columns="barcode"))
    with pytest.warns(UserWarning, match="1 of 4 samples have no metadata"):
        run(tr, te, a, b.iloc[:3])


def test_the_age_curve_uses_the_age_difference():
    X, rng = profiles(30)
    ages = [pd.DataFrame({"age": np.arange(30) + d}, [f"{n}{i}" for i in range(30)]) for n, d in (("tr", 40), ("te", 40.2))]
    res = run(table(X, "tr"), table(noisy(X, rng), "te"), *ages)
    assert res.curve.n_with_age.sum() == 30 and res.curve.n_concordant.sum() == 30


def test_values_are_checked_in_every_block_of_samples():
    X = np.full((600, 600), 0.5)
    X[599, 3] = 1.5
    with pytest.raises(ValueError, match="beta values"):
        check_matrix(table(X, "s"), "matrix")


def test_records_that_cannot_be_screened_are_announced():
    tr, te, *_ = bad("")
    te[["te1", "te2"]] = np.nan
    with pytest.warns(UserWarning, match="2 of 4 test records share fewer than min_joint=500"):
        run(tr, te)


@pytest.mark.parametrize("option", ["age_col", "dataset_col", "barcode_col"])
def test_a_column_the_user_names_must_exist(option):
    tr, te, trm, tem = bad("")
    with pytest.raises(ValueError, match=f"{option}='chpi'"):
        run(tr, te, trm, tem, **{option: "chpi"})
    with pytest.raises(ValueError, match=f"{option}='chpi'"):
        run(tr, te, **{option: "chpi"})


def test_barcodes_that_cannot_be_read_warn():
    tr, te, trm, tem = bad("")
    tem["barcode"] = "4019585376_B"
    with pytest.warns(UserWarning, match="no barcode was compared"):
        run(tr, te, trm, tem)


def test_other_scales_need_consent_and_integer_identifiers_match_text():
    tr, te, trm, tem = bad("M-values")
    assert run(tr, np.log2((te + 0.01) / (1.01 - te)), value_scale="any").matches.is_mutual_nn.all()
    tr, te, trm, tem = bad("")
    te.columns = [str(i) for i in range(4)]
    tem.index = range(4)
    assert len(run(tr, te, trm, tem).shared_barcodes) == 4


def test_partial_feature_match_and_uneven_missingness_warn():
    tr, te, *_ = bad("")
    te2 = te.rename(index={f"cg{i}": f"cg{i}_TC11" for i in range(0, P, 2)})
    with pytest.warns(UserWarning, match="match by name"):
        run(tr, te2)
    te.iloc[:300] = np.nan
    with pytest.warns(UserWarning, match="cpg_call_rate"):
        run(tr, te)
    te.iloc[:300, 0] = 0.5  # one of four records observed: still mostly missing
    with pytest.warns(UserWarning, match="300 of 1500"):
        run(tr, te)


def test_csv_identifiers_stay_text(tmp_path):
    tr, te, *_ = bad("")
    te.columns = ["007", "7", "a", "b"]
    tr.to_csv(tmp_path / "tr.csv")
    te.to_csv(tmp_path / "te.csv")
    args = ["audit", "--train", str(tmp_path / "tr.csv"), "--test", str(tmp_path / "te.csv")]
    args += ["--min-joint", "500", "--out", str(tmp_path / "a")]
    main(args)
    assert list(pd.read_csv(tmp_path / "a/matches.csv", dtype=str).test_id) == ["007", "7", "a", "b"]
    q = pd.read_csv(tmp_path / "a/review_pairs.csv", dtype=str)
    q[q.sample_b == "007"].to_csv(tmp_path / "q.csv", index=False)
    main(["graph", "--records", str(tmp_path / "a/records.csv"), "--pairs", str(tmp_path / "q.csv"), "--out", str(tmp_path / "g")])
    g = pd.read_csv(tmp_path / "g/masks.csv", dtype=str).set_index("sample_id").candidate_group
    assert g["007"] == g["tr0"] and g["7"] != g["tr0"] and g["7"] != g["tr1"]
    with pytest.raises(FileExistsError):
        main(args)
    # numeric-looking metadata keys: 007 and 7 are different samples
    pd.DataFrame({"dataset": ["A", "B"]}, ["007", "7"]).to_csv(tmp_path / "tem.csv")
    main([*args[:-1], str(tmp_path / "m"), "--test-meta", str(tmp_path / "tem.csv")])
    m = pd.read_csv(tmp_path / "m/matches.csv", dtype=str).set_index("test_id").test_dataset
    assert m["007"] == "A" and m["7"] == "B"
    lines = (tmp_path / "tr.csv").read_text().split("\n", 1)
    (tmp_path / "te.csv").write_text(lines[0].lstrip(",") + "\n" + lines[1])  # as R write.table
    with pytest.raises(ValueError, match="one field fewer"):
        main([*args[:-1], str(tmp_path / "r")])
    te.columns = ["a", "a", "b", "c"]
    te.to_csv(tmp_path / "te.csv")
    with pytest.raises(ValueError, match="repeated column"):
        main([*args[:-1], str(tmp_path / "b")])


# ---- the threshold must not be set by the audited data
def test_threshold_is_fixed_unless_calibration_is_requested_and_supported():
    X, rng = profiles(150, sd=0.01)
    tr, te = table(X[:50], "tr"), table(X[50:], "te")
    zero = [pd.DataFrame({"age": 0.0}, t.columns) for t in (tr, te)]
    for k in (False, True):
        res = run(tr, te, *zero, calibrate=k)
        assert res.threshold == 0.9975 and not res.calibrated
    curve = pd.DataFrame(
        dict(bin_lo=[0.99, 0.995, 0.999], n_with_age=[50, 30, 5], frac_concordant=[0.2, 0.9, 1.0], chance_rate=[0.1] * 3)
    )
    assert calibrate_threshold(curve) == 0.995
    assert calibrate_threshold(curve, min_pairs=31) is None
    assert calibrate_threshold(curve.assign(chance_rate=0.5)) is None


def test_flag_boundaries():
    rng = np.random.default_rng(1)
    X = rng.random((3, 4000))
    tr = table(X, "tr")
    flag = lambda r, **k: run(tr, table(at(X, r, rng), "te"), value_scale="any", **k).matches  # noqa: E731
    assert flag(0.9977).is_copy.all() and not flag(0.9973).is_copy.any()
    for step, same in ((5e-7, True), (5e-5, False)):
        m = run(tr.astype("f8"), table(X * (1 - step), "te")).matches
        assert m.exact.all() == same and m.exact.any() == same
    m = run(tr, table(X, "te"), fallback_threshold=1.1).matches
    assert m.exact.all() and m.is_copy.all()


# ---- eligibility
def test_joint_coverage_limit_and_defaults():
    X, rng = profiles(6, p=1200)
    tr, te = table(X, "tr"), table(noisy(X, rng), "te")
    te.iloc[1000:, 0] = np.nan  # 1000 left
    te.iloc[999:, 1] = np.nan  # 999 left
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = audit(tr, te, cpg_call_rate=0).matches
    assert m.best_train_id["te0"] == "tr0" and pd.isna(m.best_train_id["te1"])
    r, i, n = best_matches(tr.to_numpy().T, te.to_numpy().T)
    assert n[0] == 1000 and i[1] == -1 and np.isnan(r[1])


@pytest.mark.parametrize("missing", [False, True])
def test_constant_profiles_never_match(missing):
    X, rng = profiles(8)
    X[2] = 0.7
    Y = noisy(X, rng)
    Y[1] = 0.7
    if missing:
        X[0, 0] = Y[2, 1] = np.nan
    m = run(table(X, "tr"), table(Y, "te"))
    assert pd.isna(m.matches.best_train_id["te1"]) and "tr2" not in set(m.neighbors.train_id)


def test_low_level_scores_exclude_constant_rows_on_both_sides():
    X, rng = profiles(6)
    Y = noisy(X, rng)
    X[2] = Y[1] = 0.7
    for gap in (False, True):
        if gap:
            X[0, 0] = np.nan
        for chunk in (None, 2):
            S = np.vstack([s for _, s, _ in _score_blocks(X, Y, 500, chunk)])
            assert np.isneginf(S[1]).all() and np.isneginf(S[:, 2]).all()
            assert np.isfinite(np.delete(np.delete(S, 1, 0), 2, 1)).all()


def test_equal_profiles_are_exported_as_exact():
    X, rng = profiles(8)
    p = candidate_pairs(run(table(X, "tr"), table(np.vstack([X[:2], noisy(X[2:4], rng)]), "te")))[1]
    assert p.set_index("sample_b").evidence.to_dict() == dict(
        te0="exact_profile", te1="exact_profile", te2="correlation_candidate", te3="correlation_candidate"
    )


def test_call_rate_filter_removes_the_advantage_of_missing_variable_cpgs():
    rng = np.random.default_rng(5)
    base = rng.beta(0.4, 0.4, 3000)
    sd = np.where(np.arange(3000) < 600, 0.2, 0.01)  # 600 variable CpGs
    draw = lambda n: np.clip(base + rng.normal(0, 1, (n, 3000)) * sd, 0, 1)  # noqa: E731
    X, Y = draw(60), draw(30)
    X[50:, :600] = np.nan
    tr, te = table(X, "tr"), table(Y, "te")
    meta = pd.DataFrame({"dataset": ["A"] * 50 + ["B"] * 10}, tr.columns)
    gappy = set(tr.columns[50:])
    with pytest.warns(UserWarning, match="cpg_call_rate"):
        off = run(tr, te, meta)
    on = run(tr, te, meta, cpg_call_rate=0.9)
    assert off.matches.best_train_id.isin(gappy).mean() > 0.9
    assert on.matches.best_train_id.isin(gappy).mean() < 0.5
    assert on.params["n_shared_cpgs"] == 2400 and on.params["n_cpgs_before_call_rate_filter"] == 3000
    te.iloc[600:1200] = np.nan  # every record keeps 2400 CpGs, but only 1800 are common
    with pytest.raises(ValueError, match="only 1800 CpGs reach call rate"):
        run(tr, te, meta, cpg_call_rate=0.9, min_joint=2000)


def test_call_rate_filter_is_on_by_default_and_keeps_the_boundary():
    X, rng = profiles(20, p=1100)
    Y = noisy(X[:10], rng)
    X[0, :10] = np.nan  # A: 9 of 10 records observed, kept
    X[10:12, 10:30] = np.nan  # B: 8 of 10, removed although 18 of 20 are observed overall
    meta = pd.DataFrame({"dataset": ["A"] * 10 + ["B"] * 10}, [f"tr{i}" for i in range(20)])
    res = audit(table(X, "tr"), table(Y, "te"), meta)
    assert res.params["n_shared_cpgs"] == 1080 and res.params["cpg_call_rate"] == 0.9
    assert audit(table(X, "tr"), table(Y, "te"), meta, cpg_call_rate=0).params["n_shared_cpgs"] == 1100
    Z = X.copy()
    Z[1:3, 30:50] = np.nan
    with pytest.raises(ValueError, match="only 1060 .*0 keeps every CpG"):
        audit(table(Z, "tr"), table(Y, "te"), meta, min_joint=1070)
    Y[3] = np.nan  # a failed array must not remove every CpG of its dataset
    m = audit(table(X, "tr"), table(Y, "te"), meta, min_joint=1000)
    assert m.params["n_shared_cpgs"] == 1080 and pd.isna(m.matches.best_train_id["te3"])
    Y[5, 1000:] = np.nan  # 7 of 9 left
    assert audit(table(X, "tr"), table(Y, "te"), meta, min_joint=900).params["n_shared_cpgs"] == 980
    for wrong in (-0.1, 90):
        with pytest.raises(ValueError, match="between 0 and 1"):
            run(table(X, "tr"), table(Y, "te"), cpg_call_rate=wrong)


def test_call_rate_filter_says_when_it_removes_a_lot_or_lacks_names():
    X, rng = profiles(24, p=3000)
    Y = noisy(X[:6], rng)
    X[:4][rng.random((4, 3000)) < 0.2] = np.nan  # dataset A: four records with scattered gaps
    ids = [f"tr{i}" for i in range(24)]
    meta = pd.DataFrame({"dataset": ["A"] * 4 + ["B"] * 20}, ids)
    tr, te = table(X, "tr"), table(Y, "te")
    with pytest.warns(UserWarning, match=r"of 3000 CpGs; dataset 'A' \(4 records\) alone removes"):
        res = audit(tr, te, meta)
    assert 1000 < res.params["n_shared_cpgs"] < 1500
    with pytest.warns(UserWarning, match="some records have no dataset name"):
        audit(tr, te)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        audit(table(noisy(profiles(9, p=3000)[0], rng), "tr"), te)  # nothing missing, nothing to say
    # one failed array of five, with more than min_joint values, does not count
    Z = noisy(X[10:15], rng)
    Z[0, 1200:] = np.nan
    assert audit(table(X[4:], "tr"), table(Z, "te")).params["n_shared_cpgs"] == 3000
    Z[1:, 1600:] = np.nan  # but a dataset that lacks CpGs throughout does
    Z[0, 1200:1600] = 0.5
    assert audit(table(X[4:], "tr"), table(Z, "te")).params["n_shared_cpgs"] == 1600
    Z[:, 1100:] = np.nan  # also when all its records hold under half of the CpGs
    assert audit(table(X[4:], "tr"), table(Z, "te")).params["n_shared_cpgs"] == 1100
    Y[0] = np.nan  # a dataset of one failed array
    names = pd.DataFrame({"dataset": list("FGGGGG")}, [f"te{i}" for i in range(6)])
    assert audit(table(X[4:], "tr"), table(Y, "te"), None, names).params["n_shared_cpgs"] == 3000


def test_correlations_are_rounded_double_precision():
    X, rng = profiles(12)
    Y = noisy(X[:6], rng)
    n = run(table(X, "tr"), table(Y, "te")).neighbors
    A, B = X.astype("f4").astype("f8"), Y.astype("f4").astype("f8")
    want = [np.corrcoef(B[int(t[2:])], A[int(q[2:])])[0, 1] for t, q in zip(n.test_id, n.train_id)]
    assert n.r.dtype == np.float64
    np.testing.assert_allclose(n.r, np.round(want, 9), rtol=0, atol=1.1e-9)


def test_joint_counts_when_one_side_only_has_gaps():
    X, rng = profiles(8)
    Y = noisy(X[:4], rng)
    Y[0, :100] = np.nan
    a = run(table(X, "tr"), table(Y, "te"))
    assert (a.neighbors[a.neighbors.test_id == "te0"].n_joint == P - 100).all()
    assert (a.neighbors[a.neighbors.test_id == "te1"].n_joint == P).all()
    b = a.reverse_neighbors
    assert (b.n_joint == np.where(b.test_id == "te0", P - 100, P)).all()


def test_one_different_value_is_not_an_equal_profile():
    X, _ = profiles(8)
    Y = X[:2].copy()
    Y[1, 7] = abs(Y[1, 7] - 0.0005)  # far below the tolerance on average, far above it here
    m = run(table(X, "tr"), table(Y, "te")).matches
    assert m.r["te1"] > 0.9999 and list(m.exact) == [True, False]


def test_a_shared_barcode_brings_companions_below_the_threshold():
    rng = np.random.default_rng(4)
    X = rng.random((5, 4000))
    X = np.vstack([X, at(X[[0] * 6], 0.99999, rng)])  # tr5-10 are further copies of tr0, too many for a clear gap
    tr, te = table(X, "tr"), table(at(X[:1], 0.95, rng), "te")
    ids = [pd.DataFrame({"barcode": ["5730504024_R01C01"]}, [i]) for i in ("tr0", "te0")]
    got = lambda *m: set(candidate_pairs(run(tr, te, *m, value_scale="any"))[1].sample_a)  # noqa: E731
    assert got(*ids) == {"tr0", *(f"tr{i}" for i in range(5, 11))} and len(got()) == 1


def test_reverse_lists_hold_across_small_blocks():
    X, rng = profiles(30)
    tr, te = table(X[:6], "tr"), table(X[6:], "te")
    a, b = (run(tr, te, chunk=c, top_k=8).reverse_neighbors for c in (3, None))
    pd.testing.assert_frame_equal(a, b)
    assert (a.groupby("train_id").size() == 8).all()


def test_approximate_imputation_uses_training_means():
    X, rng = profiles(20)
    Y = noisy(X[:5], rng)
    Y[:, :300] = np.nan
    res = run(table(X, "tr"), table(Y, "te"), approx_impute=True)
    filled = np.where(np.isnan(Y), X.astype("f4").mean(0), Y)
    assert res.matches.r["te0"] == pytest.approx(np.corrcoef(filled[0], X[0])[0, 1], abs=1e-6)


# ---- donor probes
def test_snp_probes_do_not_enter_the_correlation_and_cutoffs_hold():
    X, rng = profiles(20)
    tr, te = table(X, "tr"), table(noisy(X[:10], rng), "te")
    plain = run(tr, te)
    g = pd.DataFrame(rng.choice([0.05, 0.5, 0.95], (60, 30)), [f"rs{i}" for i in range(60)], [*tr.columns, *te.columns])
    both = run(pd.concat([tr, g[tr.columns]]), pd.concat([te, g[te.columns]]))
    pd.testing.assert_series_equal(plain.matches.r, both.matches.r)
    assert both.params["n_snp_probes"] == 60 and "snp_concordance" in both.matches

    def call(agree, n=100, a=0.05, b=0.95):
        x = pd.DataFrame({"a": np.full(n, a)}, [f"rs{i}" for i in range(n)])
        y = pd.DataFrame({"b": np.r_[np.full(agree, a), np.full(n - agree, b)]}, x.index)
        return snp_concordance(x, y, ["a"], ["b"]).donor_evidence[0]

    assert call(90) == "supports_same_donor" and call(89) == "indeterminate"
    assert call(70) == "supports_different_donor" and call(71) == "indeterminate"
    assert call(30, n=30) == "supports_same_donor" and call(29, n=29) == "insufficient"
    # probes that cannot be called count neither for nor against
    x = pd.DataFrame({"a": np.r_[np.full(40, 0.05), np.full(60, 0.25)]}, [f"rs{i}" for i in range(100)])
    z = snp_concordance(x, x.rename(columns={"a": "b"}), ["a"], ["b"]).iloc[0]
    assert z.snp_calls == 40 and z.snp_concordance == 1
    assert call(100, a=0.22) == call(100, a=0.78) == "insufficient"  # between the genotype bins


# ---- review states and graph
COLS = ["dataset_a", "sample_a", "dataset_b", "sample_b", "evidence", "disposition"]


def rec(*keys, **more):
    d = pd.DataFrame([k.split("/") for k in keys], columns=["dataset_id", "sample_id"])
    return d.assign(partition="bench", **more)


def prs(*rows):
    return pd.DataFrame([[*a.split("/"), *b.split("/"), e, d] for a, b, e, d in rows], columns=COLS)


ABCD = ("g1/a", "g1/b", "g2/c", "g2/d")


@pytest.mark.parametrize(
    "evidence, disposition, primary, candidate, reviewed",
    [
        ("same_array", "unreviewed", 1, 1, 0),
        ("exact_profile", "unreviewed", 1, 1, 0),
        ("correlation_candidate", "unreviewed", 0, 1, 0),
        ("unresolved", "unreviewed", 0, 0, 0),
        ("correlation_candidate", "confirmed", 1, 1, 1),
        ("same_array", "rejected", 0, 0, 0),
        ("exact_profile", "rejected", 0, 0, 0),
        ("exact_profile", "different_donor", 0, 0, 0),
        ("exact_profile", "same_donor_distinct", 0, 0, 0),
    ],
)
def test_which_pairs_join_records(evidence, disposition, primary, candidate, reviewed):
    p = prs(("g1/a", "g2/c", evidence, disposition))
    z = build_partitions(rec(*ABCD), p)
    assert (z.checks["primary"]["edges"], z.checks["candidate"]["edges"]) == (primary, candidate)
    assert z.checks["candidate"]["unreviewed_edges"] == int(candidate and disposition == "unreviewed")
    z = build_partitions(rec(*ABCD), p, reviewed_only=True)
    assert z.checks["candidate"]["edges"] == reviewed


def test_graph_refuses_contradictory_or_repeated_input():
    ok = ("g1/a", "g2/c", "same_array", "unreviewed")
    for p in (
        prs(("g1/a", "g2/c", "same_array", "different_donor")),
        prs(ok, ("g2/c", "g1/a", "exact_profile", "unreviewed")),
        prs(("g1/a", "g9/z", "same_array", "unreviewed")),
        prs(("g1/a", "g2/c", "same_array", "maybe")),
    ):
        with pytest.raises(ValueError):
            build_partitions(rec(*ABCD), p)
    with pytest.raises(ValueError, match="duplicate composite"):
        build_partitions(rec(*ABCD, "g1/a"), prs(ok))


def test_group_numbers_ignore_input_order():
    r = rec(*ABCD)
    p = prs(("g1/a", "g2/c", "same_array", "unreviewed"), ("g1/b", "g2/d", "correlation_candidate", "unreviewed"))
    ref = build_partitions(r, p).masks.set_index("sample_id").sort_index()
    x = build_partitions(r.iloc[[2, 0, 3, 1]], p.iloc[::-1]).masks.set_index("sample_id").sort_index()
    for c in ("primary_group", "candidate_group"):
        assert ref[c].tolist() == x[c].tolist()


def test_group_numbers_follow_the_sorted_group_keys():
    # String set order changes between Python processes, so numbering must not rely on it.
    r = rec(*[f"g{i % 3}/s{i:02d}" for i in range(24)])
    p = prs(("g0/s00", "g1/s01", "same_array", "unreviewed"))
    m = build_partitions(r, p).masks
    for policy in ("primary", "candidate"):
        first = m.drop_duplicates(policy + "_component").sort_values(policy + "_component")
        assert first[policy + "_group"].tolist() == list(range(23))
    z = relationship_groups(r, p)
    for c in ("array_group", "donor_group"):
        assert z[c].tolist() == m.primary_group.tolist()


def test_same_record_in_both_tables_is_reported():
    X, rng = profiles(10)
    tr, te = table(X, "s"), table(np.vstack([X[:2], profiles(3, seed=9)[0]]), "s")
    ds = [pd.DataFrame({"dataset": ["G"] * t.shape[1]}, t.columns) for t in (tr, te)]
    res = run(tr, te, *ds)
    assert res.matches.same_record.sum() == 5
    records, pairs = candidate_pairs(res)
    assert pairs.reason.eq("same_record").sum() == 5
    build_partitions(records, pairs)


def test_unreviewed_copies_in_different_folds_are_reported(tmp_path, capsys):
    # The README steps with no review: 20 reprocessed copies, no barcode, below the threshold.
    X, rng = profiles(50)
    te = np.vstack([noisy(X[:20], rng, 0.035), profiles(70)[0][50:]])  # and 20 other people
    table(X, "tr").to_csv(tmp_path / "tr.csv")
    table(te, "te").to_csv(tmp_path / "te.csv")
    P_ = lambda x: str(tmp_path / x)  # noqa: E731
    main(["audit", "--train", P_("tr.csv"), "--test", P_("te.csv"), "--out", P_("o"), "--min-joint", "500"])
    split = json.loads((tmp_path / "o/split.json").read_text())
    copies = {f"te{i}" for i in range(20)}
    assert copies <= set(split["test_keep"]) and copies <= set(split["test_keep_but_listed_for_review"])
    assert "threshold only" in split["basis"]
    kept = len(split["test_keep_but_listed_for_review"])
    assert f"**{kept} of the test samples it keeps are in review_pairs.csv.**" in (tmp_path / "o/report.md").read_text()
    main(["graph", "--records", P_("o/records.csv"), "--pairs", P_("o/review_pairs.csv"), "--out", P_("g")])
    capsys.readouterr()
    fold = ["folds", "--groups", P_("g/groups.csv"), "--k", "4", "--out"]
    assert main([*fold, P_("f.csv")]) == 3
    said = capsys.readouterr().out
    assert "0 documented donor_groups cross folds" in said and "NOT SAFE YET" in said
    f = pd.read_csv(tmp_path / "f.csv").set_index("sample_id")
    split_pairs = [i for i in range(20) if f.fold[f"tr{i}"] != f.fold[f"te{i}"]]
    r = json.loads((tmp_path / "f.json").read_text())
    crossing = set(r["unreviewed_crossing_groups"])
    assert split_pairs and all(f.donor_candidate_group[f"te{i}"] in crossing for i in split_pairs)
    assert r["records_in_unreviewed_crossing_groups"] == f.donor_candidate_group.isin(crossing).sum()
    assert main([*fold, P_("c.csv"), "--level", "donor_candidate"]) == 0
    f = pd.read_csv(tmp_path / "c.csv").set_index("sample_id")
    assert all(f.fold[f"tr{i}"] == f.fold[f"te{i}"] for i in range(20))


# ---- donor layer
def groups(r, *p, **k):
    return relationship_groups(r, prs(*p), **k).set_index("sample_id")


def test_distinct_arrays_of_one_donor_share_only_the_donor_group():
    z = groups(rec(*ABCD), ("g1/a", "g2/c", "correlation_candidate", "same_donor_distinct"))
    assert z.array_group["a"] != z.array_group["c"] and z.donor_group["a"] == z.donor_group["c"]
    assert z.donor_status.to_dict() == dict(a="linked", c="linked", b="unknown", d="unknown")


def test_layers_are_nested_and_identifiers_are_local():
    r = rec(*ABCD, donor_id=["1", None, "1", None], source_family=["F", None, None, "F"])
    z = groups(r, ("g1/b", "g2/c", "same_array", "unreviewed"))
    for lo, hi in (("array_group", "donor_group"), ("donor_group", "source_family_group")):
        assert z.groupby(lo)[hi].nunique().max() == 1
    assert z.donor_group["a"] != z.donor_group["c"]  # patient 1 of another study
    assert z.source_family_group["a"] == z.source_family_group["d"]
    z = groups(r.assign(donor_scope="study"))
    assert z.donor_group["a"] == z.donor_group["c"]
    assert z.donor_status.to_dict() == dict(a="recorded", c="recorded", b="unknown", d="unknown")


@pytest.mark.parametrize("blank", ["unknown", "Unknown ", "N/A", "not available", "-", "", None])
def test_placeholders_are_not_donors(blank):
    r = rec(*ABCD, donor_id=[blank] * 4, donor_scope="study", source_family=blank)
    z = groups(r, ("g1/a", "g2/c", "unresolved", "unresolved"))
    assert (z.donor_status == "unknown").all()
    assert z.donor_group.nunique() == z.source_family_group.nunique() == 4


def test_candidate_layer_holds_donors_and_every_unreviewed_pair():
    r = rec(*ABCD, donor_id=["1", "1", None, None])
    pair = lambda d: ("g1/b", "g2/c", "correlation_candidate", d)  # noqa: E731
    for d, joined in (("unreviewed", 3), ("unresolved", 3), ("rejected", 2), ("different_donor", 2)):
        for only in (False, True):
            z = groups(r, pair(d), reviewed_only=only)
            assert z.donor_candidate_group.value_counts().max() == joined
            assert z.donor_group.value_counts().max() == 2
    # evidence rated unresolved joins no documented group, but the pair still waits for review
    z = groups(r, ("g1/b", "g2/c", "unresolved", "unreviewed"))
    assert z.donor_candidate_group.value_counts().max() == 3
    assert z.donor_group.value_counts().max() == 2
    for level in ("array_group", "donor_group", "source_family_group"):
        out = check_folds(z, [0, 0, 1, 1], level, strict=False)
        assert out["crossing_groups"] == [] and len(out["unreviewed_crossing_groups"]) == 1
    assert len(check_folds(z, [0, 0, 1, 1], "donor_candidate_group", strict=False)["crossing_groups"]) == 1
    z = groups(r, pair("unreviewed"))
    with pytest.warns(UserWarning, match="join 1 further groups \\(3 records\\)"):
        out = check_folds(z, [0, 0, 1, 1])
    assert out["crossing_groups"] == [] and len(out["unreviewed_crossing_groups"]) == 1
    assert check_folds(z, [0, 0, 0, 1])["unreviewed_crossing_groups"] == []
    # at array level a possible copy between two records of one donor still counts
    z = groups(rec(*ABCD, donor_id=["1", None, "1", None], donor_scope="s"), ("g1/a", "g2/c", "correlation_candidate", "unreviewed"))
    out = check_folds(z, [0, 0, 1, 1], "array_group", strict=False)
    assert out["crossing_groups"] == [] and len(out["unreviewed_crossing_groups"]) == 1
    assert out["donor_groups_crossing"] == 1 and "1 documented donor_groups cross" in out["statement"]
    # ... and a donor link alone is stated, but is not a possible copy
    z = groups(rec(*ABCD, donor_id=["1", None, "1", None], donor_scope="s"))
    out = check_folds(z, [0, 0, 1, 1], "array_group", strict=False)
    assert out["unreviewed_crossing_groups"] == [] and out["donor_groups_crossing"] == 1
    assert out["records_per_fold"] == {"0": 2, "1": 2}
    # two known donors of one source family, joined by an unreviewed pair, cross nothing new there
    z = groups(rec(*ABCD, source_family="F"), ("g1/a", "g2/c", "correlation_candidate", "unreviewed"))
    out = check_folds(z, [0, 0, 1, 1], "source_family_group", strict=False)
    assert len(out["crossing_groups"]) == 1 and out["unreviewed_crossing_groups"] == []
    z = groups(r)
    # a documented crossing is not counted a second time as an unreviewed one
    z = groups(r)
    out = check_folds(z, [0, 1, 1, 1], strict=False)
    assert len(out["crossing_groups"]) == 1 and out["unreviewed_crossing_groups"] == []
    out = check_folds(z.drop(columns="donor_candidate_group"), [0, 0, 1, 1])
    assert out["unreviewed_crossing_groups"] is None and "not checked" in out["statement"]
    with pytest.raises(ValueError, match="every record needs a donor_group"):
        check_folds(z.assign(donor_group=[0, 0, None, 1]), [0, 0, 1, 1])


def test_a_source_family_holds_whole_donor_groups():
    r = rec(*ABCD, donor_id=["1", None, "1", None], donor_scope="s", source_family=[None, "F", None, "F"])
    z = groups(r, ("g1/a", "g1/b", "same_array", "unreviewed"))
    assert z.donor_group["a"] == z.donor_group["b"] == z.donor_group["c"] != z.donor_group["d"]
    assert z.source_family_group.nunique() == 1  # c and d are joined only through a and b


def test_folds_are_balanced_and_repeatable():
    keys = [f"g{i % 7}/s{i:03d}" for i in range(100)]
    r = rec(*keys, donor_id=[str(i // 4) if i < 60 else None for i in range(100)], donor_scope="s")
    z = relationship_groups(r, prs())
    f = assign_folds(z, 5)
    assert sorted(np.bincount(f)) == [20] * 5 and check_folds(z, f)["crossing_groups"] == []
    assert (assign_folds(z, 5) == f).all()
    r = rec(*[f"g/s{i:02d}" for i in range(12)], donor_id=[*"aaaaaabbbccc"])
    assert list(np.bincount(assign_folds(relationship_groups(r, prs()), 2))) == [6, 6]


def test_donor_conflicts():
    e = [("g1/a", "g2/c", "same_array", "unreviewed"), ("g2/c", "g2/d", "unresolved", "same_donor_distinct")]
    z = groups(rec(*ABCD), *e, ("g1/a", "g2/d", "unresolved", "different_donor"))
    assert (z.donor_status[["a", "c", "d"]] == "conflict").all() and z.donor_status["b"] == "unknown"
    r = rec(*ABCD, donor_id=["1", "2", None, None])
    z = groups(r, ("g1/a", "g2/c", "same_array", "unreviewed"), ("g1/b", "g2/c", "same_array", "unreviewed"))
    assert (z.donor_status[["a", "b", "c"]] == "conflict").all()
    z = groups(rec(*ABCD), e[0], ("g2/c", "g1/b", "same_array", "unreviewed"), ("g1/a", "g1/b", "unresolved", "same_donor_distinct"))
    assert (z.donor_status[["a", "b", "c"]] == "conflict").all()


def test_donor_groups_ignore_input_order():
    r = rec(*ABCD, donor_id=["1", None, None, "9"])
    e = [("g1/a", "g2/c", "same_array", "unreviewed"), ("g1/b", "g2/c", "exact_profile", "unreviewed"), ("g1/b", "g2/d", "unresolved", "unresolved")]
    ref = groups(r, *e).sort_index()
    for p, o in zip(itertools.permutations(e), itertools.permutations(range(4))):
        pd.testing.assert_frame_equal(ref, groups(r.iloc[list(o)], *p).sort_index())


def test_fold_check_reports_crossings_and_unknown_donors():
    z = groups(rec(*ABCD), ("g1/a", "g2/c", "unresolved", "same_donor_distinct"))
    with pytest.raises(ValueError, match="1 documented donor_groups cross"):
        check_folds(z, [0, 0, 1, 1])
    assert check_folds(z, [0, 0, 1, 1], "array_group")["crossing_groups"] == []
    out = check_folds(z, [0, 1, 0, 1])
    assert out["records_donor_unknown"] == 2 and "2 of 4 records is unknown" in out["statement"]
    f = assign_folds(z, 3)
    assert check_folds(z, f)["crossing_groups"] == [] and len(set(f)) == 3
    for wrong in ([0, 1, 0], [0, None, 0, 1]):
        with pytest.raises(ValueError):
            check_folds(z, wrong)


def test_folds_command(tmp_path):
    z = relationship_groups(rec(*ABCD), prs(("g1/a", "g2/c", "unresolved", "same_donor_distinct")))
    z.assign(mine=[0, 0, 1, 1]).to_csv(tmp_path / "g.csv", index=False)
    base = ["folds", "--groups", str(tmp_path / "g.csv"), "--out"]
    assert main([*base, str(tmp_path / "f.csv"), "--k", "2"]) == 0
    assert main([*base, str(tmp_path / "m.csv"), "--fold-col", "mine"]) == 1
    assert json.loads((tmp_path / "m.json").read_text())["records_donor_unknown"] == 2
    for extra, why in ((["x.json"], "must name a .csv"), (["y.csv", "--fold-col", "nope"], "no column 'nope'")):
        with pytest.raises(ValueError, match=why):
            main([*base, str(tmp_path / extra[0]), *extra[1:]])


def test_reviewed_only_reaches_the_graph(tmp_path):
    rec(*ABCD).to_csv(tmp_path / "r.csv", index=False)
    prs(("g1/a", "g2/c", "same_array", "unreviewed"), ("g1/b", "g2/d", "same_array", "confirmed")).to_csv(tmp_path / "p.csv", index=False)
    a = ["graph", "--records", str(tmp_path / "r.csv"), "--pairs", str(tmp_path / "p.csv"), "--out"]
    for name, extra, n in (("all", [], 2), ("only", ["--reviewed-only"], 3)):
        main([*a, str(tmp_path / name), *extra])
        for f, c in (("masks", "primary_group"), ("masks", "candidate_group"), ("groups", "array_group")):
            assert pd.read_csv(tmp_path / name / f"{f}.csv")[c].nunique() == n


def test_command_line_errors_are_one_line(capsys):
    assert main(["--version"]) == 0
    from methylaudit import __version__

    assert capsys.readouterr().out.strip() == f"methylaudit {__version__}"
    old = sys.argv
    try:
        sys.argv = ["methylaudit", "folds", "--groups", "none.csv", "--out", "x.txt"]
        assert console() == 2
    finally:
        sys.argv = old
    err = capsys.readouterr().err
    assert err.startswith("methylaudit: error: --out") and err.count("\n") == 1


# ---- record of the run
def test_run_record_is_strict_and_hashes_match(tmp_path):
    import hashlib

    X, rng = profiles(12)
    Y = np.vstack([noisy(X[:4], rng), np.full((1, P), np.nan)])
    src = tmp_path / "in.csv"
    src.write_text("x")
    other = tmp_path / "in2.csv"
    other.write_text("y")
    res = audit(table(X, "tr"), table(Y, "te"), pd.DataFrame({"dataset": "A"}, [f"tr{i}" for i in range(12)]),
                pd.DataFrame({"dataset": list("BBBBC")}, [f"te{i}" for i in range(5)]), min_joint=500, cpg_call_rate=0)
    res.params["cpg_call_rate"] = 0.9
    save(res, tmp_path / "o", {"train": src, "test": other})

    def refuse(x):
        raise AssertionError(x)

    r = json.loads((tmp_path / "o/run.json").read_text(), parse_constant=refuse)
    json.loads((tmp_path / "o/summary.json").read_text(), parse_constant=refuse)
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()  # noqa: E731
    assert r["inputs"]["train"]["sha256"] == sha(src) and r["inputs"]["test"]["sha256"] == sha(other)
    assert sha(src) != sha(other)
    assert {"matches.csv", "neighbors.csv", "review_pairs.csv"} <= set(r["outputs"])
    assert all(sha(tmp_path / "o" / k) == v for k, v in r["outputs"].items())
    q = r["review"]
    assert not any(b"\r" in f.read_bytes() for f in (tmp_path / "o").iterdir())
    assert {"reverse_neighbors.csv", "split.json"} <= set(r["outputs"])
    assert q["nearest_match_not_proposed"] == 0
    z = json.loads((tmp_path / "o/split.json").read_text())
    assert "te4" in z["test_keep"] and "te4" not in z["test_keep_but_listed_for_review"]
    assert q["queries"] == 5 and q["no_eligible_training_record"] == 1 and q["queries_without_proposal"] == 1
    assert q["review_rows_per_1000_queries"] == 1000 * q["review_rows"] / 5
    p = r["parameters"]
    assert (p["top_k"], p["companion_margin"], p["cpg_call_rate"], p["calibrate"]) == (10, 0.001, 0.9, False)
    assert (p["exact_tol"], p["fallback_threshold"], p["min_joint"]) == (1e-6, 0.9975, 500)
    with pytest.raises(FileExistsError):
        save(run(table(X, "tr"), table(X, "te")), tmp_path / "o")


def test_code_hash_ignores_line_endings_only(tmp_path):
    for name, text in (("lf", b"a\nb\n"), ("crlf", b"a\r\nb\r\n"), ("other", b"a\nc\n")):
        (tmp_path / name).mkdir()
        (tmp_path / name / "m.py").write_bytes(text)
    a, b, c = (code_hash(tmp_path / n) for n in ("lf", "crlf", "other"))
    assert a == b != c


def test_review_counts_separate_ineligible_queries():
    X, rng = profiles(12)
    Y = np.vstack([noisy(X[:2], rng), np.full((1, P), np.nan), X[:1]])
    ids = pd.DataFrame({"barcode": [f"5730504{i:03d}_R01C01" for i in range(12)]}, [f"tr{i}" for i in range(12)])
    te = pd.DataFrame({"barcode": ["1111111111_R01C01"] * 2 + ["5730504004_R01C01", None]}, [f"te{i}" for i in range(4)])
    res = run(table(X, "tr"), table(Y, "te"), ids, te)
    pairs = candidate_pairs(res)[1]
    assert set(pairs[pairs.sample_b == "te2"].reason) == {"shared_barcode"}
    q = review_burden(res, pairs)
    assert q["no_eligible_training_record"] == 0 and q["queries_without_proposal"] == 0


def test_command_line_columns_reach_the_audit(tmp_path):
    tr, te, trm, tem = bad("")
    for n, t in (("tr", tr), ("te", te)):
        t.to_csv(tmp_path / f"{n}.csv")
    for n, t in (("trm", trm), ("tem", tem)):
        t.assign(series="S" + n, years=50).rename(columns={"barcode": "chip"}).to_csv(tmp_path / f"{n}.csv")
    f = lambda n: str(tmp_path / f"{n}.csv")  # noqa: E731
    a = ["audit", "--train", f("tr"), "--test", f("te"), "--train-meta", f("trm"), "--test-meta", f("tem")]
    a += ["--dataset-col", "series", "--barcode-col", "chip", "--age-col", "years", "--min-joint", "500"]
    main([*a, "--out", str(tmp_path / "o")])
    m = pd.read_csv(tmp_path / "o/matches.csv")
    assert set(m.test_dataset) == {"Stem"} and set(m.train_dataset) == {"Strm"} and m.same_barcode.all()
    assert m.test_age.eq(50).all() and len(pd.read_csv(tmp_path / "o/shared_barcodes.csv")) == 4


def test_command_line_options_reach_the_audit(tmp_path):
    tr, te, *_ = bad("")
    te.iloc[:200, 0] = np.nan
    tr.to_csv(tmp_path / "tr.csv")
    te.to_csv(tmp_path / "te.csv")
    a = ["audit", "--train", str(tmp_path / "tr.csv"), "--test", str(tmp_path / "te.csv"), "--out", str(tmp_path / "o")]
    a += "--min-joint 400 --top-k 3 --companion-margin 0.002 --threshold 0.98 --approx-impute --calibrate --value-scale any --cpg-call-rate 0.5".split()
    main(a)
    p = json.loads((tmp_path / "o/run.json").read_text())["parameters"]
    main([*a[:6], str(tmp_path / "plain"), "--min-joint", "400"])
    plain = json.loads((tmp_path / "plain/run.json").read_text())["parameters"]
    want = dict(cpg_call_rate=0.9, top_k=10, companion_margin=0.001, fallback_threshold=0.9975, calibrate=False, approx_impute=False, value_scale="beta")
    assert {k: plain[k] for k in want} == want
    want = dict(min_joint=400, top_k=3, companion_margin=0.002, fallback_threshold=0.98, approx_impute=True, calibrate=True, value_scale="any", cpg_call_rate=0.5)
    assert {k: p[k] for k in want} == want


def test_folds_without_candidate_columns_are_not_called_safe(tmp_path, capsys):
    from methylaudit.cli import main

    z = groups(rec(*ABCD), ("g1/a", "g2/c", "correlation_candidate", "unreviewed"))
    z.assign(f=[0, 0, 1, 1]).drop(columns=["array_candidate_group", "donor_candidate_group"]).to_csv(tmp_path / "g.csv", index=False)
    code = main(["folds", "--groups", str(tmp_path / "g.csv"), "--fold-col", "f", "--out", str(tmp_path / "o.csv")])
    assert code == 3 and "NOT SAFE YET" in capsys.readouterr().out
