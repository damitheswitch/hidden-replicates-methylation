import json

import numpy as np
import pandas as pd
import pytest

from methylaudit import (
    audit,
    build_partitions,
    candidate_pairs,
    parse_sentrix,
    shared_barcodes,
    snp_concordance,
)
from methylaudit.cli import main


def family(nan_frac=0.0, n=40, p=1500, seed=4):
    """Training rows and reprocessed copies of the first 20, in shuffled order."""
    rng = np.random.default_rng(seed)
    mu = rng.beta(0.4, 0.4, p)
    tr = np.clip(mu + rng.normal(0, 0.03, (n, p)), 0, 1)
    copies = np.clip(0.9 * tr[:20] + 0.05 + rng.normal(0, 0.03, (20, p)), 0, 1)
    other = np.clip(mu + rng.normal(0, 0.03, (10, p)), 0, 1)
    te = np.vstack([copies, other])
    if nan_frac:
        tr[rng.random(tr.shape) < nan_frac] = np.nan
        te[rng.random(te.shape) < nan_frac] = np.nan
    cpg = [f"cg{i}" for i in range(p)]
    return (
        pd.DataFrame(tr.T, cpg, [f"tr{i}" for i in range(n)]),
        pd.DataFrame(te.T, cpg, [f"te{i}" for i in range(30)]),
    )


@pytest.mark.parametrize("nan_frac", [0.0, 0.05])
@pytest.mark.parametrize("chunk", [7, None])
def test_rank_columns_match_brute_force(nan_frac, chunk):
    tr, te = family(nan_frac)
    m = audit(tr, te, min_joint=500, chunk=chunk, cpg_call_rate=0).matches
    R = pd.concat([te, tr], axis=1).corr().loc[te.columns, tr.columns]
    for t in te.columns:
        s = R.loc[t].sort_values(ascending=False)
        assert m.best_train_id[t] == s.index[0]
        assert m.margin[t] == pytest.approx(s.iloc[0] - s.iloc[1], abs=2e-5)
        assert m.r_second[t] == pytest.approx(s.iloc[1], abs=2e-5)
        assert m.reverse_rank[t] == 1 + (R[s.index[0]] > s.iloc[0]).sum()
    assert (m.is_mutual_nn == (m.reverse_rank == 1)).all()


def test_ranking_finds_reprocessed_copies_the_threshold_misses():
    tr, te = family()
    m = audit(tr, te, min_joint=500).matches.iloc[:20]
    assert not m.is_copy.any()
    assert (m.best_train_id == [f"tr{i}" for i in range(20)]).all()
    assert m.is_mutual_nn.all()


def test_single_training_profile_has_no_margin():
    tr, te = family()
    m = audit(tr.iloc[:, :1], te, min_joint=500).matches
    assert m.margin.isna().all() and m.r_second.isna().all()
    assert m.is_mutual_nn.sum() == 1


def test_no_eligible_match_is_missing_not_ranked():
    tr, te = family()
    te["te0"] = np.nan
    m = audit(tr, te, min_joint=500).matches
    assert pd.isna(m.best_train_id["te0"])
    assert pd.isna(m.reverse_rank["te0"]) and not m.is_mutual_nn["te0"]
    assert pd.isna(m.margin["te0"])


def test_parse_sentrix():
    got = parse_sentrix(
        [
            "GSM1_5730504024_R01C01_Grn.idat.gz",
            "200134080009_r03c01",
            "no barcode",
            None,
            "5730504024_R01C01;5730504024_R02C01",
            "15730504024_R01C01",
        ]
    )
    assert got == ["5730504024_R01C01", "200134080009_R03C01", None, None, None, None]


def test_barcodes_in_audit_and_join():
    tr, te = family()
    trm = pd.DataFrame(
        {"barcode": [f"57305040{i:02d}_R01C01" for i in range(40)]}, tr.columns
    )
    tem = pd.DataFrame({"barcode": list(trm.barcode[:2]) + ["x"] * 28}, te.columns)
    tem.loc["te2", "barcode"] = "9999999999_R01C01"
    # te3 carries the barcode of a training array that is not its nearest profile
    tem.loc["te3", "barcode"] = trm.barcode["tr30"]
    res = audit(tr, te, trm, tem, min_joint=500)
    assert res.matches.same_barcode[:2].all()
    assert not res.matches.same_barcode["te2"] and pd.isna(
        res.matches.same_barcode["te4"]
    )
    pairs = set(zip(res.shared_barcodes.test_id, res.shared_barcodes.train_id))
    assert pairs == {("te0", "tr0"), ("te1", "tr1"), ("te3", "tr30")}
    assert len(shared_barcodes(trm, tem)) == 3


def test_snp_concordance_calls():
    rng = np.random.default_rng(0)
    g = rng.choice([0.05, 0.5, 0.95], (59, 2))
    idx = [f"rs{i}" for i in range(59)]
    tr = pd.DataFrame(g, idx, ["a", "b"])
    te = pd.DataFrame({"x": g[:, 0], "y": np.r_[g[:20, 0], np.full(39, 0.25)]}, idx)
    out = snp_concordance(tr, te, ["a", "b", "a", None, np.nan], ["x", "x", "y", "x", "x"])
    assert list(out.donor_evidence) == [
        "supports_same_donor",
        "supports_different_donor",
        "insufficient",
        "insufficient",
        "insufficient",
    ]
    assert out.snp_calls[2] == 20


def test_audit_to_grouped_folds():
    tr, te = family()
    res = audit(tr, te, min_joint=500)
    records, pairs = candidate_pairs(res)
    assert len(records) == 70 and (pairs.disposition == "unreviewed").all()
    masks = build_partitions(records, pairs).masks
    g = masks.set_index("sample_id").candidate_group
    assert all(g[f"te{i}"] == g[f"tr{i}"] for i in range(20))
    GroupKFold = pytest.importorskip("sklearn.model_selection").GroupKFold
    for a, b in GroupKFold(5).split(masks, groups=masks.candidate_group):
        assert not set(masks.candidate_group.iloc[a]) & set(
            masks.candidate_group.iloc[b]
        )


def test_cli_audit_then_graph(tmp_path):
    tr, te = family()
    te["te29"] = np.nan
    tr.to_csv(tmp_path / "tr.csv")
    te.to_csv(tmp_path / "te.csv")
    pd.DataFrame(
        {
            "dataset": ["Training"] * 3,
            "barcode": ["5730504024_R01C01", "5730504024_R01C01", "5730504024_R01C02"],
        },
        index=["tr0", "tr30", "tr31"],
    ).to_csv(tmp_path / "tr-meta.csv")
    pd.DataFrame(
        {
            "dataset": ["Evaluation", "Evaluation"],
            "barcode": ["5730504024_R01C01", "5730504024_R01C02"],
        },
        index=["te0", "te29"],
    ).to_csv(tmp_path / "te-meta.csv")
    args = ["--train", str(tmp_path / "tr.csv"), "--test", str(tmp_path / "te.csv")]
    args += [
        "--train-meta",
        str(tmp_path / "tr-meta.csv"),
        "--test-meta",
        str(tmp_path / "te-meta.csv"),
    ]
    args += ["--min-joint", "500", "--out"]
    assert main(["audit", *args, str(tmp_path / "a")]) == 0
    assert main([*args, str(tmp_path / "b")]) == 0
    one, two = (pd.read_csv(tmp_path / d / "matches.csv") for d in "ab")
    pd.testing.assert_frame_equal(one, two)
    assert (
        json.loads((tmp_path / "a" / "summary.json").read_text())["n_mutual_nn"] >= 20
    )
    matches = one.set_index("test_id")
    assert matches.at["te0", "best_train_id"] == "tr0"
    assert pd.isna(matches.at["te29", "best_train_id"])
    pairs = pd.read_csv(tmp_path / "a" / "review_pairs.csv")
    barcode_pairs = pairs[pairs.evidence.eq("same_array")].set_index(
        ["sample_a", "sample_b"]
    )
    assert barcode_pairs.index.is_unique
    assert set(barcode_pairs.index) == {("tr0", "te0"), ("tr30", "te0"), ("tr31", "te29")}
    assert barcode_pairs.disposition.eq("unreviewed").all()
    assert barcode_pairs.loc[("tr0", "te0"), "r"] > 0
    barcode_only = barcode_pairs.loc[[("tr30", "te0"), ("tr31", "te29")]]
    assert barcode_only[["margin", "reverse_rank"]].isna().all().all()
    assert barcode_only.reason.eq("shared_barcode").all()
    graph = ["graph", "--records", str(tmp_path / "a" / "records.csv")]
    graph += [
        "--pairs",
        str(tmp_path / "a" / "review_pairs.csv"),
        "--out",
        str(tmp_path / "g"),
    ]
    assert main(graph) == 0
    masks = pd.read_csv(tmp_path / "g" / "masks.csv").set_index("sample_id")
    for policy in ["primary_group", "candidate_group"]:
        assert masks.loc[["tr0", "tr30", "te0"], policy].nunique() == 1
        assert masks.loc[["tr31", "te29"], policy].nunique() == 1


def test_one_and_two_pass_audits_agree(monkeypatch):
    tr, te = family()
    te.iloc[::7, 3] = np.nan
    one = audit(tr, te, min_joint=500).matches
    monkeypatch.setattr("methylaudit.core.KEEP_SCORES_BYTES", 0)
    pd.testing.assert_frame_equal(one, audit(tr, te, min_joint=500).matches)
