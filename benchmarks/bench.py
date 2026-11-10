"""Benchmark methylaudit against baseline copy detectors on planted + real copies.

Usage (from repo root):
  python benchmarks/bench.py synth --N 1000 --seed 0     # build + run all methods on a planted-copy set
  python benchmarks/bench.py real                         # GSE87571 vs MAPLE pool (circular labels)
  python benchmarks/bench.py summarize                    # merge results -> results/*.csv

N = n_train + n_test (balanced halves). Each method runs in its own subprocess so that
runtime (method only, data loading excluded) and peak working set (whole process) are measured.
Methods: fixed_r{0.99,0.995,0.999}, hash_exact, hash_round3, doppelgangR_like, methylaudit,
methylaudit_noage (same code, no age metadata -> falls back to r>=0.9975 + exact).
"""
import argparse, hashlib, json, os, subprocess, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO))
MIP = REPO.parent.parent
POOL_X = MIP / "v7b" / "npz_X.npy"
POOL_Y = MIP / "v7b" / "npz_y.npy"
COH = MIP / "v7b" / "cohorts_mi"
WORK = Path(os.environ.get("BENCH_WORK", HERE / "_work"))   # big intermediates (gitignored *.npy)
OUT = HERE / "results"
OUT.mkdir(exist_ok=True); WORK.mkdir(exist_ok=True)

COPY_TYPES = ["exact", "qnorm", "bmiq_like", "noise_0.01", "noise_0.03", "noise_0.05"]
CUTS = [0.99, 0.995, 0.999]
METHODS = ["noop", "fixed", "hash", "doppelgangR_like", "methylaudit", "methylaudit_noage"]
NEG_R_CEIL = 0.995       # negatives must have max r to the reference below this (see BENCHMARK.md)


# ------------------------------------------------------------------ dataset construction
def build_synth(N, seed):
    from methylaudit.core import best_matches
    d = WORK / f"synth_N{N}_s{seed}"
    if (d / "meta.json").exists():
        return d
    d.mkdir(exist_ok=True)
    rng = np.random.default_rng(seed)
    X = np.load(POOL_X, mmap_mode="r"); y = np.load(POOL_Y).astype(np.float32)
    n_tr = n_te = N // 2
    k = int(round(0.05 * n_te))                    # copies per type  -> 30% prevalence
    n_copy = k * len(COPY_TYPES); n_neg = n_te - n_copy
    perm = rng.permutation(len(y))
    tr_idx = np.sort(perm[:n_tr]); cand = perm[n_tr:]
    Xtr = np.asarray(X[tr_idx])                    # float32
    src = rng.choice(n_tr, n_copy, replace=False)  # training rows that get copied
    # reference distribution for quantile normalisation: mean of sorted profiles of 200 pool samples
    ref_idx = np.sort(rng.choice(len(y), 200, replace=False))
    qref = np.sort(np.asarray(X[ref_idx]), axis=1).mean(0).astype(np.float32)
    # type-II proxy for BMIQ-like shift: random 65% of probes (no 450K manifest available)
    typ2 = np.random.default_rng(12345).random(X.shape[1]) < 0.65
    # candidate negatives: max r to the reference
    Xc = np.asarray(X[np.sort(cand)]); cand = np.sort(cand)
    rc, jc, _ = best_matches(Xtr, Xc)
    elig = np.where(rc < NEG_R_CEIL)[0]
    n_neg_eff = min(n_neg, len(elig))
    order = elig[np.argsort(-rc[elig])]
    n_hard = n_neg_eff // 2
    hard = order[:n_hard]                          # highest max-r among eligible = same-study look-alikes
    rest = order[n_hard:]
    rand = rng.choice(rest, n_neg_eff - n_hard, replace=False)
    neg = np.concatenate([hard, rand]); neg_kind = np.array(["neg_hard"] * len(hard) + ["neg_random"] * len(rand))
    # build test matrix
    Xte = np.empty((n_copy + n_neg_eff, X.shape[1]), np.float32)
    ttype = []; tsrc = []
    row = 0
    for ti, t in enumerate(COPY_TYPES):
        s = src[ti * k:(ti + 1) * k]; B = Xtr[s].copy()
        if t == "exact":
            pass
        elif t == "qnorm":
            for i in range(len(B)):
                B[i] = qref[np.argsort(np.argsort(B[i], kind="stable"), kind="stable")]
        elif t == "bmiq_like":
            eps = 1e-4; Bc = np.clip(B, eps, 1 - eps); M = np.log2(Bc / (1 - Bc))
            M[:, typ2] = 0.85 * M[:, typ2] + 0.35          # compress + shift type-II proxy in M space
            B = (2 ** M) / (1 + 2 ** M)
            B = B + rng.normal(0, 0.005, B.shape)
        else:
            sd = float(t.split("_")[1]); B = B + rng.normal(0, sd, B.shape)
        if t != "exact":
            B = np.clip(B, 0, 1)
        Xte[row:row + k] = B.astype(np.float32); ttype += [t] * k; tsrc += list(s); row += k
    Xte[row:] = Xc[neg]; ttype += list(neg_kind); tsrc += [-1] * len(neg);
    age_te = np.concatenate([y[tr_idx][src], y[cand[neg]]]).astype(np.float32)
    perm_te = rng.permutation(len(Xte))             # shuffle so order carries no information
    Xte = Xte[perm_te]; ttype = np.array(ttype)[perm_te]; tsrc = np.array(tsrc)[perm_te]; age_te = age_te[perm_te]
    np.save(d / "tr_X.npy", Xtr); np.save(d / "te_X.npy", Xte)
    np.save(d / "tr_age.npy", y[tr_idx]); np.save(d / "te_age.npy", age_te)
    np.save(d / "te_type.npy", ttype); np.save(d / "te_src.npy", tsrc)
    meta = dict(N=N, seed=seed, n_train=n_tr, n_test=len(Xte), k_per_copy_type=k, n_neg=len(neg),
                n_neg_requested=n_neg, n_eligible_neg=int(len(elig)), neg_r_ceiling=NEG_R_CEIL,
                hard_neg_r_range=[float(rc[hard].min()), float(rc[hard].max())] if len(hard) else None,
                random_neg_r_median=float(np.median(rc[rand])) if len(rand) else None)
    json.dump(meta, open(d / "meta.json", "w"), indent=1)
    return d


def build_real():
    d = WORK / "real_GSE87571"
    if (d / "meta.json").exists():
        return d
    d.mkdir(exist_ok=True)
    s = np.load(COH / "GSE87571_sim.npz", allow_pickle=True)
    valid = s["valid"].astype(bool); r = s["best_r"]; am = s["argmax_age"]
    ages = np.load(COH / "GSE87571_agesf.npy")[valid]
    Xf = np.load(COH / "GSE87571_Xf.npy", mmap_mode="r")
    pos = (r >= 0.9975) & (np.abs(am - ages) < 0.5)
    neg = r < NEG_R_CEIL                                   # clear negatives; 0.995-0.9975 + age-mismatch grey zone dropped
    keep = pos | neg
    np.save(d / "te_X.npy", np.asarray(Xf[np.where(valid)[0][keep]]))
    np.save(d / "te_age.npy", ages[keep].astype(np.float32))
    np.save(d / "te_type.npy", np.where(pos[keep], "real_copy", "real_clean"))
    json.dump(dict(n_pos=int(pos.sum()), n_neg=int(neg.sum()), n_grey_dropped=int((~keep).sum()),
                   n_test=int(keep.sum()), n_train=int(len(np.load(POOL_Y))),
                   label_rule="positive: audit best_r>=0.9975 & |age diff|<0.5; negative: audit best_r<0.995"),
              open(d / "meta.json", "w"), indent=1)
    return d


# ------------------------------------------------------------------ methods (run in child)
def _zs(X):
    Z = X - X.mean(1, keepdims=True)
    Z /= np.linalg.norm(Z, axis=1, keepdims=True) + 1e-9
    return Z


def m_fixed(Xtr, Xte, **_):
    from methylaudit.core import best_matches
    r, idx, _ = best_matches(Xtr, Xte)
    return {f"fixed_r{c}": r > c for c in CUTS}, dict(r=r)


def m_hash(Xtr, Xte, **_):
    h = lambda row: hashlib.blake2b(row.tobytes(), digest_size=16).digest()
    S = {h(r) for r in Xtr}
    f1 = np.array([h(r) in S for r in Xte])
    S3 = {h(np.round(r, 3)) for r in Xtr}
    f2 = np.array([h(np.round(r, 3)) in S3 for r in Xte])
    return {"hash_exact": f1, "hash_round3": f2}, {}


def m_dgr(Xtr, Xte, seed=0, **_):
    """doppelgangR-like: Fisher-z of the test x train correlation matrix; a sample is a doppelganger
    if any of its pair z-scores exceeds a robust (median/MAD) one-sided Bonferroni cutoff
    (bonf.prob=0.5, as in doppelgangR's outlierFinder default). Python re-implementation (no R available)."""
    from scipy.stats import norm
    rng = np.random.default_rng(seed)
    Z = np.empty_like(Xtr)
    for i in range(0, len(Xtr), 2048):
        Z[i:i + 2048] = _zs(Xtr[i:i + 2048])
    n_te, n_tr = len(Xte), len(Xtr)
    chunk = int(max(16, min(512, 2e7 // n_tr)))
    zmax = np.empty(n_te, np.float64); samp = []
    cols = rng.choice(n_tr, min(n_tr, 500), replace=False)
    for i in range(0, n_te, chunk):
        S = _zs(Xte[i:i + chunk]) @ Z.T
        z = np.arctanh(np.clip(S, -1 + 1e-7, 1 - 1e-7))
        zmax[i:i + chunk] = z.max(1); samp.append(z[:, cols].ravel())
    samp = np.concatenate(samp); med = np.median(samp); mad = 1.4826 * np.median(np.abs(samp - med))
    k = norm.isf(0.5 / (n_te * n_tr))
    thr = med + k * mad
    return {"doppelgangR_like": zmax > thr}, dict(z_median=float(med), z_mad=float(mad), k=float(k),
                                                 r_cutoff=float(np.tanh(thr)))


def m_ma(Xtr, Xte, age_tr, age_te, use_age=True, **_):
    """methylaudit.audit() pipeline without the DataFrame wrapper (same calls, same order)."""
    from methylaudit import core
    r, idx, nj = core.best_matches(Xtr, Xte, 1000)
    ok = idx >= 0; j = np.where(ok, idx, 0)
    a_te = age_te if use_age else np.full(len(Xte), np.nan, np.float32)
    a_tr = np.where(ok, (age_tr if use_age else np.full(len(Xtr), np.nan, np.float32))[j], np.nan)
    exact = np.zeros(len(Xte), bool)
    for i in np.where(ok)[0]:
        exact[i] = np.abs(Xte[i].astype(np.float64) - Xtr[j[i]]).max() < 1e-6
    curve = core.concordance_curve(r, np.abs(a_te - a_tr), core.DEFAULT_EDGES, 0.5, 200, 0, a_tr, a_te)
    thr = core.calibrate_threshold(curve, 0.9); cal = thr is not None
    if not cal:
        thr = 0.9975
    name = "methylaudit" if use_age else "methylaudit_noage"
    return {name: (r >= thr) | exact}, {f"{name}_threshold": float(thr), f"{name}_calibrated": bool(cal)}


def child(dataset, method):
    import psutil
    d = Path(dataset); meta = json.load(open(d / "meta.json"))
    real = d.name.startswith("real")
    Xtr = np.load(POOL_X) if real else np.load(d / "tr_X.npy")
    age_tr = np.load(POOL_Y).astype(np.float32) if real else np.load(d / "tr_age.npy")
    Xte = np.load(d / "te_X.npy"); age_te = np.load(d / "te_age.npy")
    t0 = time.perf_counter()
    if method == "noop":
        flags, extra = {}, {}
    elif method == "fixed": flags, extra = m_fixed(Xtr, Xte)
    elif method == "hash": flags, extra = m_hash(Xtr, Xte)
    elif method == "doppelgangR_like": flags, extra = m_dgr(Xtr, Xte)
    elif method == "methylaudit": flags, extra = m_ma(Xtr, Xte, age_tr, age_te, True)
    elif method == "methylaudit_noage": flags, extra = m_ma(Xtr, Xte, age_tr, age_te, False)
    dt = time.perf_counter() - t0
    for k, v in flags.items():
        np.save(d / f"flag_{k}.npy", np.asarray(v, bool))
    if "r" in extra:
        np.save(d / "best_r.npy", extra.pop("r"))
    pk = psutil.Process().memory_info().peak_wset / 2**30
    json.dump(dict(method=method, seconds=dt, peak_gb=pk, extra=extra), open(d / f"run_{method}.json", "w"))


def run_child(d, method):
    import psutil
    t0 = time.perf_counter()
    p = subprocess.Popen([sys.executable, str(HERE / "bench.py"), "child", "--dataset", str(d), "--method", method])
    p.wait()
    if p.returncode != 0:
        raise RuntimeError(f"{method} failed on {d}")
    return time.perf_counter() - t0


# ------------------------------------------------------------------ metrics
def prf(tp, fn, fp):
    p = tp / (tp + fp) if tp + fp else float("nan"); r = tp / (tp + fn) if tp + fn else float("nan")
    f = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
    return p, r, f


def evaluate(d, N, seed, case):
    d = Path(d); ttype = np.load(d / "te_type.npy")
    real = case == "real"
    pos_types = ["real_copy"] if real else COPY_TYPES
    neg_types = ["real_clean"] if real else ["neg_random", "neg_hard"]
    isneg = np.isin(ttype, neg_types)
    runs = {m: json.load(open(d / f"run_{m}.json")) for m in METHODS if (d / f"run_{m}.json").exists()}
    base_gb = runs.get("noop", {}).get("peak_gb", 0.0)
    rows, perf = [], []
    flagfiles = sorted(d.glob("flag_*.npy"))
    owner = {"hash_exact": "hash", "hash_round3": "hash", "doppelgangR_like": "doppelgangR_like",
             "methylaudit": "methylaudit", "methylaudit_noage": "methylaudit_noage"}
    for f in flagfiles:
        name = f.stem[5:]; fl = np.load(f); own = owner.get(name, "fixed")
        fp = int((fl & isneg).sum())
        for t in pos_types + ["ALL_COPIES"]:
            sel = np.isin(ttype, pos_types) if t == "ALL_COPIES" else ttype == t
            tp = int((fl & sel).sum()); fn = int(sel.sum() - tp)
            p, r, f1 = prf(tp, fn, fp)
            rows.append(dict(case=case, N=N, seed=seed, method=name, copy_type=t, n_pos=int(sel.sum()), tp=tp, fn=fn,
                             fp=fp, n_neg=int(isneg.sum()), precision=p, recall=r, f1=f1))
        for nt in neg_types:
            sel = ttype == nt
            rows.append(dict(case=case, N=N, seed=seed, method=name, copy_type="FPR_" + nt, n_pos=0, tp=0, fn=0,
                             fp=int((fl & sel).sum()), n_neg=int(sel.sum()), precision=np.nan, recall=np.nan,
                             f1=float((fl & sel).sum() / max(sel.sum(), 1))))
        perf.append(dict(case=case, N=N, seed=seed, method=name, seconds=runs[own]["seconds"],
                         peak_gb=runs[own]["peak_gb"], peak_gb_above_load_baseline=runs[own]["peak_gb"] - base_gb,
                         shared_run=own, **{k: v for k, v in runs[own]["extra"].items() if name in k or name.startswith("doppel") or name.startswith("fixed")}))
    return rows, perf


def append_json(path, rec):
    cur = json.load(open(path)) if path.exists() else []
    cur.append(rec); json.dump(cur, open(path, "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["synth", "real", "child", "summarize"])
    ap.add_argument("--N", type=int, default=1000); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dataset"); ap.add_argument("--method")
    ap.add_argument("--methods", default=",".join(METHODS))
    a = ap.parse_args()
    if a.cmd == "child":
        return child(a.dataset, a.method)
    if a.cmd == "summarize":
        import pandas as pd
        R, P = [], []
        for f in sorted(OUT.glob("run_*.json")):
            j = json.load(open(f)); R += j["rows"]; P += j["perf"]
        pd.DataFrame(R).to_csv(OUT / "metrics_long.csv", index=False); pd.DataFrame(P).to_csv(OUT / "perf.csv", index=False)
        return
    d = build_synth(a.N, a.seed) if a.cmd == "synth" else build_real()
    meta = json.load(open(d / "meta.json")); print(meta, flush=True)
    for f in list(d.glob("flag_*.npy")) + list(d.glob("run_*.json")):
        f.unlink()
    for m in a.methods.split(","):
        t = run_child(d, m); print(f"  {m}: wall {t:.1f}s", flush=True)
    case = "synth" if a.cmd == "synth" else "real"
    rows, perf = evaluate(d, a.N if case == "synth" else meta["n_test"] + meta["n_train"], a.seed, case)
    tag = f"{case}_N{a.N}_s{a.seed}" if case == "synth" else "real"
    json.dump(dict(meta=meta, rows=rows, perf=perf), open(OUT / f"run_{tag}.json", "w"), indent=1, default=float)
    print("done", tag)


if __name__ == "__main__":
    main()
