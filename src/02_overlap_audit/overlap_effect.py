"""Released-model MAE on overlapping vs non-overlapping cohort samples.  Read-only; no training.

Split: overlapping = best_r > 0.995 (sim.npz 'best_r'); non-overlapping = best_r <= 0.995 (the 'current' rule).
Prediction key: preds.npz['released'] (released MAPLE checkpoint); truth: preds.npz['ages'].
GSE210255 has no model predictions in cohorts_mi (preds.npz holds only cols, ages) and is skipped.
Cross-check: non-overlap MAE and n must equal v7b/ext_rules_metrics_mi.json[gse]['arms']['current:released'].
Output: DATA_DIR/v7b/overlap_effect.json.
"""
import json
from pathlib import Path
import numpy as np

import os
REPO = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get('DATA_DIR', REPO / 'data'))
V7B = DATA_DIR / 'v7b'          # inputs and the output JSON live here
CM = V7B / "cohorts_mi"
EXT = json.load(open(V7B / "ext_rules_metrics_mi.json"))
GSES = ["GSE55763", "GSE87571", "GSE210254", "GSE72680", "GSE40279"]
THR = 0.995


def stats(err_signed):
    a = np.abs(err_signed)
    return {"n": int(len(a)), "mae": float(a.mean()), "medae": float(np.median(a)),
            "mean_signed_err": float(err_signed.mean())}


out = {"definition": {"overlap": f"best_r > {THR}", "non_overlap": f"best_r <= {THR}",
                      "pred_key": "released", "error": "pred - age",
                      "source": "v7b/cohorts_mi/<GSE>_preds.npz + <GSE>_sim.npz"},
       "cohorts": {}}
for g in GSES:
    sim = np.load(CM / f"{g}_sim.npz", allow_pickle=True)
    p = np.load(CM / f"{g}_preds.npz", allow_pickle=True)
    r = sim["best_r"].astype(np.float64)
    pred = p["released"].astype(np.float64)
    age = p["ages"].astype(np.float64)
    assert len(r) == len(pred) == len(age), g
    ov = r > THR
    e = pred - age
    s_ov, s_non, s_all = stats(e[ov]), stats(e[~ov]), stats(e)
    ref = EXT[g]["arms"]["current:released"]
    assert s_non["n"] == ref["n"] and abs(s_non["mae"] - ref["mae"]) < 5e-4, (g, s_non, ref)
    out["cohorts"][g] = {
        "overlap": s_ov, "non_overlap": s_non, "all": s_all,
        "mae_diff_overlap_minus_non": s_ov["mae"] - s_non["mae"],
        "check_ext_rules_metrics_mi_current_released": {"n": ref["n"], "mae": ref["mae"]}}

(V7B / "overlap_effect.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
print(f"{'cohort':10s} {'n_ov':>5s} {'MAE_ov':>7s} {'n_non':>6s} {'MAE_non':>8s} {'diff':>7s}")
for g, c in out["cohorts"].items():
    print(f"{g:10s} {c['overlap']['n']:5d} {c['overlap']['mae']:7.3f} {c['non_overlap']['n']:6d} "
          f"{c['non_overlap']['mae']:8.3f} {c['mae_diff_overlap_minus_non']:7.3f}")
