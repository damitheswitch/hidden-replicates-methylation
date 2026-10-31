"""Overlap step function: per cohort, fraction of samples whose nearest training row has the
identical age, by best_r bin.  Read-only; no training.

Inputs (v7b/cohorts_mi/):  <GSE>_sim.npz (best_r, argmax_age, valid), <GSE>_agesf.npy,
                           <GSE>_preds.npz (key 'ages', used only as an alignment check).
Alignment: cohort ages = agesf[valid]  (GSE87571: agesf has 732 rows, valid mask keeps 729).
Identical age:  |argmax_age - age| < 0.5   (primary);  < 1e-6 reported alongside.
Bins are half-open [lo, hi):  <0.99 | 0.99-0.995 | 0.995-0.9975 | 0.9975-0.999 | 0.999-0.99999 | >=0.99999
Output: step_function.json (beside this script).
"""
import json
from pathlib import Path
import numpy as np

import os
REPO = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get('DATA_DIR', REPO / 'data'))
V7B = DATA_DIR / 'v7b'          # inputs and the output JSON live here
CM = V7B / "cohorts_mi"
GSES = ["GSE55763", "GSE87571", "GSE210254", "GSE72680", "GSE40279", "GSE210255"]
EDGES = [-np.inf, 0.99, 0.995, 0.9975, 0.999, 0.99999, np.inf]
LABELS = ["<0.99", "0.99-0.995", "0.995-0.9975", "0.9975-0.999", "0.999-0.99999", ">=0.99999"]
TOL_PRIMARY = 0.5
TOL_EXACT = 1e-6

out = {"definition": {"bins": LABELS, "bin_rule": "lo <= best_r < hi",
                      "identical_age": f"|argmax_age - age| < {TOL_PRIMARY}",
                      "identical_age_exact": f"|argmax_age - age| < {TOL_EXACT}",
                      "ages": "<GSE>_agesf.npy[valid]",
                      "source": "v7b/cohorts_mi/<GSE>_sim.npz keys best_r, argmax_age, valid"},
       "cohorts": {}}
for g in GSES:
    sim = np.load(CM / f"{g}_sim.npz", allow_pickle=True)
    valid = sim["valid"].astype(bool)
    agesf = np.load(CM / f"{g}_agesf.npy")
    assert len(agesf) == len(valid), (g, len(agesf), len(valid))
    ages = agesf[valid].astype(np.float64)
    r = sim["best_r"].astype(np.float64)
    am = sim["argmax_age"].astype(np.float64)
    assert len(r) == len(ages) == int(valid.sum()), (g, len(r), len(ages))
    pa = np.load(CM / f"{g}_preds.npz", allow_pickle=True)["ages"].astype(np.float64)
    assert np.allclose(pa, ages), f"{g}: agesf[valid] != preds ages"
    d = np.abs(am - ages)
    same, same_exact = d < TOL_PRIMARY, d < TOL_EXACT
    bins = []
    for lab, lo, hi in zip(LABELS, EDGES[:-1], EDGES[1:]):
        m = (r >= lo) & (r < hi)
        n = int(m.sum())
        bins.append({"bin": lab, "n": n,
                     "n_same_age": int(same[m].sum()),
                     "frac_same_age": (float(same[m].mean()) if n else None),
                     "n_same_age_exact": int(same_exact[m].sum()),
                     "frac_same_age_exact": (float(same_exact[m].mean()) if n else None)})
    assert sum(b["n"] for b in bins) == len(r)
    out["cohorts"][g] = {"n_total": int(len(r)), "n_raw_agesf": int(len(agesf)),
                         "n_same_age_total": int(same.sum()), "bins": bins}

(V7B / "step_function.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
for g, c in out["cohorts"].items():
    print(g, c["n_total"])
    for b in c["bins"]:
        f = "  n/a" if b["frac_same_age"] is None else f"{b['frac_same_age']:.3f}"
        print(f"   {b['bin']:>14}  n={b['n']:5d}  same={b['n_same_age']:5d}  frac={f}")
