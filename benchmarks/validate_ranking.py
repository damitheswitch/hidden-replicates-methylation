"""Check the audit() ranking columns against the saved retrieval tables of the paper.

Needs the project's local data; not part of the test suite.
Usage: python benchmarks/validate_ranking.py <paper working folder>
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from methylaudit import audit

R3 = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(R3 / "rev10_scripts"))
from rev10_F_common import TAB, family_inputs, load_panel  # noqa: E402

P, rows, cpgs = load_panel()
f1, f2, _ = family_inputs(rows, P, cpgs)
saved = pd.read_csv(TAB / "rev10_F_partner_ranks.csv").set_index("query")
out = []
for f in (f1, f2):
    if f["own_series"]:
        keep = (rows.DatasetID != f["own_series"]).to_numpy()
        ids, X = rows.key[keep].tolist(), P[keep]
    else:
        rid, RB = f["extra_ref"]
        ids, X = rows.key.tolist() + rid, np.vstack([P, RB])
    m = audit(
        pd.DataFrame(X.T, cpgs, ids),
        pd.DataFrame(np.asarray(f["Q"]).T, cpgs, f["q_ids"]),
    ).matches
    d = m.loc[list(f["partner"])]
    s = saved.loc[d.index]
    out.append(
        {
            "family": f["name"],
            "queries": len(m),
            "references": len(ids),
            "documented": len(d),
            "partner_first": int((d.best_train_id == pd.Series(f["partner"])).sum()),
            "flagged_by_threshold": int(d.is_copy.sum()),
            "mutual_nn": int(d.is_mutual_nn.sum()),
            "max_abs_r_difference": float((d.r - s.partner_r).abs().max()),
            "max_abs_margin_difference": float(
                (d.margin - s.margin_partner_minus_best_other).abs().max()
            ),
            "min_margin": float(d.margin.min()),
            "margin_at_least_0.001": int((d.margin >= 0.001).sum()),
            "undocumented_mutual_nn": int(m.drop(index=d.index).is_mutual_nn.sum()),
        }
    )
res = pd.DataFrame(out)
print(res.T.to_string())
assert (res.partner_first == res.documented).all()
assert (res.max_abs_r_difference < 1e-4).all() and (
    res.max_abs_margin_difference < 1e-4
).all()
