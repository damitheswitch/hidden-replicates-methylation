import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from methylaudit import audit, best_matches
from methylaudit.cli import main

P, N_TR, N_EX, N_NOISY, N_UNREL = 3000, 300, 15, 25, 60


def make(nan_frac=0.0, seed=1):
    rng = np.random.default_rng(seed)
    cpgs = [f"cg{i:06d}" for i in range(P)]
    mu = rng.beta(0.4, 0.4, P)  # shared CpG profile -> unrelated r ~ 0.99

    def sample(n):
        return np.clip(mu[:, None] + rng.normal(0, 0.025, (P, n)), 0, 1)

    tr = sample(N_TR)
    tr_age = rng.uniform(20, 60, N_TR)
    pick = rng.choice(N_TR, N_EX + N_NOISY, replace=False)
    exact = tr[:, pick[:N_EX]].copy()
    noisy = np.clip(
        tr[:, pick[N_EX:]] * 0.97 + 0.012 + rng.normal(0, 0.004, (P, N_NOISY)), 0, 1
    )  # normalization-like shift
    unrel = sample(N_UNREL)
    unrel_age = rng.uniform(
        20, 60, N_UNREL
    )  # some agree with the nearest train age by chance
    te = np.hstack([exact, noisy, unrel]).astype(np.float32)
    tr = tr.astype(np.float32)
    if nan_frac:
        te[rng.random(te.shape) < nan_frac] = np.nan
        tr[rng.random(tr.shape) < nan_frac] = np.nan
    te_age = np.concatenate(
        [tr_age[pick] + rng.normal(0, 0.05, len(pick)) * 0, unrel_age]
    )
    te_ids = [f"te{i}" for i in range(te.shape[1])]
    tr_ids = [f"tr{i}" for i in range(N_TR)]
    truth = np.array([True] * (N_EX + N_NOISY) + [False] * N_UNREL)
    tr_meta = pd.DataFrame({"age": tr_age, "dataset": "GSE_A"}, index=tr_ids)
    te_meta = pd.DataFrame(
        {"age": te_age, "dataset": ["GSE_B"] * (N_EX + N_NOISY) + ["GSE_C"] * N_UNREL},
        index=te_ids,
    )
    return (
        pd.DataFrame(tr, cpgs, tr_ids),
        pd.DataFrame(te, cpgs, te_ids),
        tr_meta,
        te_meta,
        truth,
        pick,
        np.arange(len(pick)) < N_EX,
    )


@pytest.mark.parametrize("nan_frac", [0.0, 0.03])
def test_planted_copies(nan_frac):
    tr, te, trm, tem, truth, pick, is_exact = make(nan_frac)
    res = audit(tr, te, trm, tem, min_joint=500, calibrate=True)
    m = res.matches
    flagged = m.is_copy.to_numpy()
    recall = flagged[truth].mean()
    precision = truth[flagged].mean()
    assert recall >= 0.95 and precision >= 0.95
    # right partner found for planted copies
    assert (
        m.best_train_id.to_numpy()[truth] == np.array([f"tr{i}" for i in pick])
    ).mean() >= 0.95
    # threshold separates copies from unrelated: calibrated, between the two clouds
    assert res.calibrated and 0.99 <= res.threshold <= m.r[truth].min() + 1e-9
    assert res.threshold > m.r[~truth].max()
    if nan_frac == 0:  # exact flag only on bit-identical rows
        assert m.exact.to_numpy()[:N_EX].all() and not m.exact.to_numpy()[N_EX:].any()
    assert res.chance_rate < 0.2
    assert res.dataset_counts.loc["GSE_B", "n_copies"] >= 0.95 * (N_EX + N_NOISY)
    assert res.dataset_counts.loc["GSE_C", "n_copies"] <= 0.05 * N_UNREL
    assert set(res.split["test_drop"]) | set(res.split["test_keep"]) == set(te.columns)
    assert not set(res.split["test_drop"]) & set(res.split["test_keep"])


def test_pairwise_complete_matches_numpy():
    tr, te, *_ = make(0.05, seed=3)
    Xtr, Xte = tr.to_numpy().T, te.to_numpy().T
    r, idx, nj = best_matches(Xtr, Xte, min_joint=500, chunk=7)
    for i in (0, 20, 60):
        best = -2
        for j in range(len(Xtr)):
            ok = ~(np.isnan(Xte[i]) | np.isnan(Xtr[j]))
            best = max(best, np.corrcoef(Xte[i][ok], Xtr[j][ok])[0, 1])
        assert abs(best - r[i]) < 2e-4


def test_cli_roundtrip(tmp_path):
    tr, te, trm, tem, *_ = make()
    tr.to_parquet(tmp_path / "tr.parquet")
    te.to_parquet(tmp_path / "te.parquet")
    trm.to_csv(tmp_path / "trm.csv")
    tem.to_csv(tmp_path / "tem.csv")
    out = tmp_path / "rep"
    assert (
        main(
            [
                "--train",
                str(tmp_path / "tr.parquet"),
                "--test",
                str(tmp_path / "te.parquet"),
                "--train-meta",
                str(tmp_path / "trm.csv"),
                "--test-meta",
                str(tmp_path / "tem.csv"),
                "--out",
                str(out),
                "--min-joint",
                "500",
            ]
        )
        == 0
    )
    for f in (
        "matches.csv",
        "concordance_curve.csv",
        "summary.json",
        "split.json",
        "report.md",
    ):
        assert (out / f).exists()
    assert json.loads((out / "summary.json").read_text())["n_copies"] >= 38


# ---- regression against real project outputs (skipped when the large local files are absent)
V7B = Path(os.environ.get("MIP_V7B", Path(__file__).resolve().parents[3] / "v7b"))


@pytest.mark.slow
@pytest.mark.skipif(
    not (V7B / "npz_X.npy").exists(), reason="project v7b data not available"
)
def test_regression_gse87571_266_copies():
    """Recompute GSE87571 best-match r against the MAPLE training matrix with methylaudit's engine and
    compare with the stored v5 result (sim.npz): 266 samples at r >= 0.9975."""
    cm = V7B / "cohorts_mi"
    sim = np.load(cm / "GSE87571_sim.npz", allow_pickle=True)
    valid = sim["valid"].astype(bool)
    Xte = np.load(cm / "GSE87571_Xf.npy")[valid]
    Xtr = np.load(V7B / "npz_X.npy", mmap_mode="r")
    assert not np.isnan(Xte).any()
    r, idx, _ = best_matches(Xtr, Xte, min_joint=1000, chunk=64)
    assert int((sim["best_r"] >= 0.9975).sum()) == 266  # stored result
    assert int((r >= 0.9975).sum()) == 266
    assert np.abs(r - sim["best_r"]).max() < 5e-4
    assert (idx == sim["argmax_idx"]).mean() > 0.99
