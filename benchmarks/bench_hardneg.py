"""Hard-negative benchmark: methylaudit vs fixed cutoffs / hashing / doppelgangR-like on REAL hard negatives.

Follow-up to bench.py (whose synthetic negatives were capped at r<0.995). Usage (repo root):
  python benchmarks/bench_hardneg.py pilot          # GSE55763 + GSE210255, 3 seeds, prints GO / NO-GO
  python benchmarks/bench_hardneg.py all            # 5 MAPLE 450K cohorts + EPIC GSE210255 + CAB look-alike band
Outputs: results/hardneg_pilot.json, results/hardneg_all.json, results/hardneg_rows_*.csv

Design (per cohort = one "collection"; seeds 0-2)
  * cohort samples are split into reference R (~half) and queries Q (~half). Pairs of DIFFERENT individuals with
    r>=0.9975 and |age gap|>2 y are put on opposite sides (greedy, highest r first) so they become R-Q neighbours;
    everything else is split at random. Nothing is transformed: these are real samples.
  * natural Q sample, best match in R at (r, gap):
        hard negative  : r>=0.995 and gap>2      (distinct individuals by age, in the region where cutoffs disagree)
        easy negative  : r<0.995
        ambiguous      : r>=0.995 and gap<=2     (may be a real duplicate / twin): NOT labelled, but kept in the
                         query set and in the calibration curve, exactly as the tool would see it.
  * positives: planted copies of R samples (bench.py transforms: exact, qnorm, bmiq_like, noise 0.01/0.03/0.05;
    copy keeps the source age), k per type with 6k ~ number of hard negatives; plus (EPIC) real exact copies of
    MAPLE-pool rows (sim.npz best_r>=0.99999, same age), capped at 100.
  * methylaudit is calibrated on each collection's own concordance curve (all Q rows incl. ambiguous + positives).
    'methylaudit_platform' calibrates on the pooled curve of all 450K cohorts.
  * CAB: no betas available, so only r-based methods are scored. Rows of w11_cab_bestmatch.parquet
    (r_any = best cross-dataset match). Negatives: unordered pairs r in [0.9975,0.9995) and |dage|>2.
    Positives: unordered pairs r>=0.9999 and |dage|<0.5 (exact cross-accession copies), capped at 100.
Metrics: precision / recall / F1 with negatives = hard negatives only (headline) and hard+easy; FP on hard negatives.
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO))
from methylaudit import core

MIP = REPO.parent.parent
V7B = MIP / "v7b"
COH = V7B / "cohorts_mi"
POOL_X = V7B / "npz_X.npy"
OUT = HERE / "results"; OUT.mkdir(exist_ok=True)

COH450 = ["GSE55763", "GSE87571", "GSE210254", "GSE72680", "GSE40279"]
PLATFORM = {**{g: "450K" for g in COH450}, "GSE210255": "EPIC", "CAB": "CAB"}
COPY_TYPES = ["exact", "qnorm", "bmiq_like", "noise_0.01", "noise_0.03", "noise_0.05"]
CUTS = [0.995, 0.9975, 0.999, 0.9995]
HARD_R = 0.995; GAP = 2.0
SEEDS = [0, 1, 2]
TYP2 = np.random.default_rng(12345).random(70110) < 0.65     # same bmiq_like proxy as bench.py


# ------------------------------------------------------------------ data
def load_cohort(g):
    s = np.load(COH / f"{g}_sim.npz", allow_pickle=True); v = s["valid"].astype(bool)
    X = np.asarray(np.load(COH / f"{g}_Xf.npy", mmap_mode="r")[v], dtype=np.float32)
    age = np.load(COH / f"{g}_agesf.npy").astype(np.float64)[v]
    return X, age, s, v


def zs(X):
    Z = X - X.mean(1, keepdims=True)
    Z /= np.linalg.norm(Z, axis=1, keepdims=True) + 1e-9
    return Z


def split_cohort(X, age, rng):
    """R/Q split putting real distinct-individual high-r pairs on opposite sides."""
    n = len(X); Z = zs(X); S = Z @ Z.T
    iu = np.triu_indices(n, 1); rr = S[iu]; gp = np.abs(age[iu[0]] - age[iu[1]])
    m = np.where((rr >= 0.9975) & (gp > GAP))[0]
    m = m[np.argsort(-rr[m])]
    side = -np.ones(n, int); cap = n // 2; cnt = [0, 0]
    for k in m:
        i, j = iu[0][k], iu[1][k]
        if side[i] < 0 and side[j] < 0:
            a = int(rng.integers(2))
            if cnt[a] < cap and cnt[1 - a] < cap:
                side[i], side[j] = a, 1 - a; cnt[a] += 1; cnt[1 - a] += 1
        elif side[i] < 0 <= side[j]:
            a = 1 - side[j]
            if cnt[a] < cap: side[i] = a; cnt[a] += 1
        elif side[j] < 0 <= side[i]:
            a = 1 - side[i]
            if cnt[a] < cap: side[j] = a; cnt[a] += 1
    free = np.where(side < 0)[0]; rng.shuffle(free)
    for i in free:
        a = 0 if cnt[0] <= cnt[1] else 1
        side[i] = a; cnt[a] += 1
    return np.where(side == 0)[0], np.where(side == 1)[0]


def make_copies(B, t, rng, qref):
    """bench.py transforms."""
    B = B.copy()
    if t == "exact":
        return B
    if t == "qnorm":
        for i in range(len(B)):
            B[i] = qref[np.argsort(np.argsort(B[i], kind="stable"), kind="stable")]
    elif t == "bmiq_like":
        eps = 1e-4; Bc = np.clip(B, eps, 1 - eps); M = np.log2(Bc / (1 - Bc))
        M[:, TYP2] = 0.85 * M[:, TYP2] + 0.35
        B = (2 ** M) / (1 + 2 ** M); B = B + rng.normal(0, 0.005, B.shape)
    else:
        B = B + rng.normal(0, float(t.split("_")[1]), B.shape)
    return np.clip(B, 0, 1).astype(np.float32)


def dgr_cutoff(XR, XQ, seed=0):
    """doppelgangR-like r cutoff (as bench.py m_dgr): robust Fisher-z outlier cutoff, one-sided Bonferroni at 0.5."""
    from scipy.stats import norm
    rng = np.random.default_rng(seed); Z = zs(XR); n_te, n_tr = len(XQ), len(XR)
    chunk = int(max(16, min(512, 2e7 // n_tr))); cols = rng.choice(n_tr, min(n_tr, 500), replace=False); samp = []
    for i in range(0, n_te, chunk):
        S = zs(XQ[i:i + chunk]) @ Z.T
        samp.append(np.arctanh(np.clip(S, -1 + 1e-7, 1 - 1e-7))[:, cols].ravel())
    samp = np.concatenate(samp); med = np.median(samp); mad = 1.4826 * np.median(np.abs(samp - med))
    return float(np.tanh(med + norm.isf(0.5 / (n_te * n_tr)) * mad))


def band(r):
    return np.select([r < 0.995, r < 0.9975, r < 0.999, r < 0.9995], ["<0.995", "0.995-0.9975", "0.9975-0.999", "0.999-0.9995"], ">=0.9995")


# ------------------------------------------------------------------ one cohort, one seed
def build_rows(g, seed, data=None):
    X, age, sim, valid = data or load_cohort(g)
    rng = np.random.default_rng(1000 * seed + 7)
    iR, iQ = split_cohort(X, age, rng)
    XR, XQ, aR, aQ = X[iR], X[iQ], age[iR], age[iQ]
    r0, j0, _ = core.best_matches(XR, XQ)
    gap0 = np.abs(aQ - aR[j0])
    kind0 = np.where((r0 >= HARD_R) & (gap0 > GAP), "neg_hard", np.where(r0 < HARD_R, "neg_easy", "ambiguous"))
    n_hard = int((kind0 == "neg_hard").sum())
    k = int(min(max(5, int(np.ceil(n_hard / 6))), len(iR) // 6))
    src = rng.choice(len(iR), 6 * k, replace=False)
    qref = np.sort(XR[rng.choice(len(iR), min(200, len(iR)), replace=False)], axis=1).mean(0).astype(np.float32)
    XP = np.concatenate([make_copies(XR[src[i * k:(i + 1) * k]], t, rng, qref) for i, t in enumerate(COPY_TYPES)])
    ptype = np.repeat(COPY_TYPES, k); aP = aR[src]
    XA = np.concatenate([XQ, XP]); aA = np.concatenate([aQ, aP])
    kind = np.concatenate([kind0, np.where(np.ones(len(XP), bool), "pos_planted", "")])
    sub = np.concatenate([np.array([""] * len(XQ)), ptype])
    r, j, _ = core.best_matches(XR, XA)
    ref = XR[j]
    rows = pd.DataFrame(dict(collection=g, platform=PLATFORM[g], seed=seed, kind=kind, sub=sub, r=r.astype(float),
                             a_te=aA, a_mt=aR[j], exact=(XA == ref).all(1), exact3=(np.round(XA, 3) == np.round(ref, 3)).all(1)))
    rows["dage"] = (rows.a_te - rows.a_mt).abs()
    if g == "GSE210255":      # real exact copies of MAPLE-pool rows (sim.npz): cap 100
        rb, ia, am = sim["best_r"][valid], sim["argmax_idx"][valid], sim["argmax_age"][valid].astype(float)
        sel = np.where((rb >= 0.99999) & (np.abs(am - age) < 1e-3))[0]
        sel = np.sort(rng.choice(sel, min(100, len(sel)), replace=False))
        P = np.load(POOL_X, mmap_mode="r"); Pm = np.asarray(P[ia[sel]], dtype=np.float32)
        add = pd.DataFrame(dict(collection=g, platform="EPIC", seed=seed, kind="pos_real_exact", sub="real_exact_pool",
                                r=rb[sel].astype(float), a_te=age[sel], a_mt=am[sel], exact=(X[sel] == Pm).all(1),
                                exact3=(np.round(X[sel], 3) == np.round(Pm, 3)).all(1)))
        add["dage"] = (add.a_te - add.a_mt).abs()
        rows = pd.concat([rows, add], ignore_index=True)
    rows["dgr_cut"] = dgr_cutoff(XR, XA, seed)
    rows["n_R"], rows["n_Q"] = len(iR), len(iQ)
    return rows


def build_cab():
    d = pd.read_parquet(V7B / "kernel_out_w11_v3" / "w11_cab_bestmatch.parquet")
    d = d.assign(r=d.r_any.astype(float), a_te=d.Age, a_mt=d.match_any_age)
    d["dage"] = (d.a_te - d.a_mt).abs()
    d["pair"] = [tuple(sorted(p)) for p in zip(d.SampleID, d.match_any_id)]
    d["kind"] = "ambiguous"; d["sub"] = ""
    d.loc[d.r < 0.9975, "kind"] = "bulk"
    neg = (d.r >= 0.9975) & (d.r < 0.9995) & (d.dage > GAP)
    pos = (d.r >= 0.9999) & (d.dage < 0.5)
    d.loc[neg, "kind"] = "neg_hard"
    d.loc[pos, "kind"] = "pos_real_exact"
    d.loc[pos & (d.DatasetID.isin(["GSE111629", "GSE72773"])) & (d.match_any_ds.isin(["GSE111629", "GSE72773"])), "sub"] = "GSE111629<->GSE72773"
    d.loc[pos & (d.sub == ""), "sub"] = "other_accessions"
    # dedupe unordered pairs among labelled rows (keep first occurrence), cap positives
    lab = d[d.kind.isin(["neg_hard", "pos_real_exact"])]
    drop = lab.index[lab.duplicated("pair")]
    d.loc[drop, "kind"] = "dup_direction"
    posi = d.index[d.kind == "pos_real_exact"]
    keep = set(np.random.default_rng(0).choice(posi, min(100, len(posi)), replace=False))
    d.loc[[i for i in posi if i not in keep], "kind"] = "pos_not_sampled"
    out = d[["r", "a_te", "a_mt", "dage", "kind", "sub"]].copy()
    out["collection"] = "CAB"; out["platform"] = "CAB"; out["seed"] = 0; out["exact"] = np.nan; out["exact3"] = np.nan; out["dgr_cut"] = np.nan
    return out.reset_index(drop=True)


# ------------------------------------------------------------------ methods -> flags
def ma_threshold(rows):
    curve = core.concordance_curve(rows.r.values, rows.dage.values, core.DEFAULT_EDGES, 0.5, 200, 0,
                                   rows.a_mt.values, rows.a_te.values)
    t = core.calibrate_threshold(curve, 0.9)
    return (0.9975, False) if t is None else (t, True)


def add_flags(rows, group_cols):
    """rows must contain all rows (incl. unlabelled) of the groups: calibration uses every row."""
    rows = rows.copy()
    for c in CUTS:
        rows[f"fixed_{c}"] = rows.r >= c
    rows["hash_exact"] = rows.exact.astype(float)      # NaN stays NaN for CAB (no betas)
    rows["hash_round3"] = rows.exact3.astype(float)
    rows["doppelgangR_like"] = np.where(rows.dgr_cut.isna(), np.nan, (rows.r > rows.dgr_cut).astype(float))
    rows["ma_thr"] = np.nan; rows["methylaudit"] = False; rows["methylaudit_platform"] = False
    for _, idx in rows.groupby(group_cols).groups.items():       # per-collection (and per seed) calibration
        sub = rows.loc[idx]; t, ok = ma_threshold(sub)
        ex = sub.exact.fillna(0).astype(bool)
        rows.loc[idx, "ma_thr"] = t; rows.loc[idx, "methylaudit"] = ((sub.r >= t) | ex).values
    for _, idx in rows.groupby(["platform", "seed"]).groups.items():   # per-platform calibration
        sub = rows.loc[idx]; t, ok = ma_threshold(sub)
        ex = sub.exact.fillna(0).astype(bool)
        rows.loc[idx, "ma_thr_platform"] = t; rows.loc[idx, "methylaudit_platform"] = ((sub.r >= t) | ex).values
    return rows


METHODS = [f"fixed_{c}" for c in CUTS] + ["hash_exact", "hash_round3", "doppelgangR_like", "methylaudit", "methylaudit_platform"]


def prf(tp, fn, fp):
    p = tp / (tp + fp) if tp + fp else np.nan; r = tp / (tp + fn) if tp + fn else np.nan
    return p, r, (2 * p * r / (p + r) if (p == p and r == r and p + r > 0) else (0.0 if tp + fn else np.nan))


def metrics(rows, by):
    """Per `by` group and seed: counts; then mean over seeds. Negatives for F1_hard = hard only; F1_all = hard+easy."""
    recs = []
    for key, g in rows.groupby(by + ["seed"]):
        key = key if isinstance(key, tuple) else (key,)
        pos = g.kind.str.startswith("pos_") & (g.kind != "pos_not_sampled"); nh = g.kind == "neg_hard"; ne = g.kind == "neg_easy"
        for m in METHODS:
            f = g[m]
            if f.isna().any() and f[pos | nh | ne].isna().any():
                continue
            f = f.fillna(0).astype(bool)
            tp = int((f & pos).sum()); fn = int((~f & pos).sum()); fph = int((f & nh).sum()); fpe = int((f & ne).sum())
            ph, rh, f1h = prf(tp, fn, fph); pa, ra, f1a = prf(tp, fn, fph + fpe)
            core_ = pos & ~g["sub"].isin(["bmiq_like", "noise_0.03", "noise_0.05"])     # copies with r well above the negatives
            tpc = int((f & core_).sum()); _, rc, f1c = prf(tpc, int(core_.sum()) - tpc, fph)
            recs.append(dict(zip(by + ["seed"], key), method=m, n_pos=int(pos.sum()), n_neg_hard=int(nh.sum()), n_neg_easy=int(ne.sum()),
                             tp=tp, fn=fn, fp_hard=fph, fp_easy=fpe, precision_hard=ph, recall=rh, f1_hard=f1h,
                             precision_all=pa, f1_all=f1a, recall_core=rc, f1_hard_core=f1c))
    df = pd.DataFrame(recs)
    return df.groupby(by + ["method"], sort=False).mean(numeric_only=True).drop(columns="seed").reset_index()


def recall_by_sub(rows, by):
    recs = []
    for key, g in rows[rows.kind.isin(["pos_planted", "pos_real_exact"])].groupby(by + ["sub", "seed"]):
        for m in METHODS:
            if g[m].isna().any(): continue
            recs.append(dict(zip(by + ["sub", "seed"], key), method=m, recall=float(g[m].astype(bool).mean()), n=len(g)))
    d = pd.DataFrame(recs)
    return d.groupby(by + ["sub", "method"], sort=False).mean(numeric_only=True).drop(columns="seed").reset_index()


def hardness(rows):
    h = rows[rows.kind == "neg_hard"]
    return {c: {b: float(n) / len(rows.seed.unique()) for b, n in h[h.collection == c].groupby(band(h[h.collection == c].r.values)).size().items()}
            for c in h.collection.unique()}


def run(colls, tag):
    allrows = []
    for g in colls:
        if g == "CAB":
            allrows.append(build_cab()); continue
        data = load_cohort(g)
        for s in SEEDS:
            r = build_rows(g, s, data); allrows.append(r)
            print(f"{g} seed {s}: Q={r.n_Q.iloc[0]} R={r.n_R.iloc[0]} hard_neg={(r.kind=='neg_hard').sum()} easy={(r.kind=='neg_easy').sum()} "
                  f"amb={(r.kind=='ambiguous').sum()} pos={r.kind.str.startswith('pos_').sum()}", flush=True)
    cab = [a for a in allrows if a.platform.iloc[0] == "CAB"]
    beta = pd.concat([a for a in allrows if a.platform.iloc[0] != "CAB"], ignore_index=True)
    parts = []
    if len(beta):
        parts.append(add_flags(beta, ["collection", "seed"]))
    if cab:
        parts.append(add_flags(cab[0], ["collection", "seed"]))
    R = pd.concat(parts, ignore_index=True)
    if "ma_thr_platform" not in R: R["ma_thr_platform"] = np.nan
    res = dict(tag=tag, collections=colls)
    res["hardness_neg_hard_by_r_band_mean_per_seed"] = hardness(R)
    res["per_collection"] = metrics(R, ["collection"]).to_dict("records")
    res["per_platform"] = metrics(R, ["platform"]).to_dict("records")
    B = R[R.platform != "CAB"].copy(); B["pooled"] = "all_beta_collections"
    if len(B): res["pooled_beta_collections"] = metrics(B, ["pooled"]).to_dict("records")
    if cab and len(B):
        R2 = R.copy(); R2["pooled"] = "all_incl_CAB(r_based_methods_only)"
        res["pooled_incl_CAB"] = metrics(R2, ["pooled"]).to_dict("records")
    res["recall_by_positive_type"] = recall_by_sub(R[R.platform != "CAB"], ["collection"]).to_dict("records") if len(B) else []
    res["methylaudit_thresholds"] = R.groupby(["collection", "seed"])[["ma_thr", "ma_thr_platform"]].first().reset_index().to_dict("records")
    json.dump(res, open(OUT / f"hardneg_{tag}.json", "w"), indent=1, default=float)
    R.drop(columns=["a_te", "a_mt"]).to_csv(OUT / f"hardneg_rows_{tag}.csv", index=False)
    return res, R


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["pilot", "all"]); a = ap.parse_args()
    if a.cmd == "pilot":
        res, R = run(["GSE55763", "GSE210255"], "pilot")
        s0 = R[R.seed == 0]; go = True
        for c in ["GSE55763", "GSE210255"]:
            g = s0[s0.collection == c]; npos = int(g.kind.str.startswith("pos_").sum()); nneg = int((g.kind == "neg_hard").sum())
            print(f"PILOT {c}: positives={npos} hard negatives={nneg}"); go &= npos >= 30 and nneg >= 30
        print("GO" if go else "NO-GO")
    else:
        run(COH450 + ["GSE210255", "CAB"], "all")


if __name__ == "__main__":
    main()
