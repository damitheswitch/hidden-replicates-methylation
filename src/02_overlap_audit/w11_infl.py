"""W11 Q3: age-matched overlap inflation on MAPLE benchmark cohorts. CPU, local."""
import numpy as np, pandas as pd, json, os
DATA_DIR = os.environ.get('DATA_DIR', os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'data'))
V = os.path.join(DATA_DIR, 'v7b')   # working directory: pipeline inputs and outputs (see data/README.md)
COH = ['GSE55763', 'GSE87571', 'GSE210254', 'GSE72680', 'GSE40279']
HI, LO, NB, SEED = 0.9975, 0.995, 10000, 0
def stat(ae, bins, grp):   # grp: 0 low, 1 high
    h, l = grp == 1, grp == 0
    if h.sum() == 0 or l.sum() == 0: return np.nan, np.nan
    raw = ae[h].mean() - ae[l].mean()
    nh = np.bincount(bins[h], minlength=25).astype(float); nl = np.bincount(bins[l], minlength=25).astype(float)
    com = (nh > 0) & (nl > 0)
    if not com.any(): return raw, np.nan
    w = np.where(com, nh / np.maximum(nl, 1), 0)[bins] * l
    hm = h & com[bins]
    return raw, ae[hm].sum() / hm.sum() - (ae * w).sum() / w.sum()
rows, info = [], {}
for g in COH:
    s = np.load(f'{V}/cohorts_mi/{g}_sim.npz'); p = np.load(f'{V}/cohorts_mi/{g}_preds.npz'); w5 = np.load(f'{V}/w5_cohort_preds_{g}.npz')
    af = np.load(f'{V}/cohorts_mi/{g}_agesf.npy'); v = s['valid']
    ages = p['ages'].astype(float); r = s['best_r']
    info[g] = {'n_sim': len(r), 'n_valid_mask': int(v.sum()), 'n_agesf': len(af), 'n_preds': len(ages),
               'agesf_valid_eq_preds_ages': bool(np.allclose(af[v], ages)), 'w5_ages_eq_preds_ages': bool(np.allclose(w5['ages'], ages)), 'n_nan_age_dropped': int(len(af) - v.sum())}
    assert len(r) == len(ages) == len(w5['ages'])
    models = {'released': p['released'], 'A1': p['A1'], 'A2': p['A2'], 'B': p['B'], 'cp300_ens5': w5['cp300_ens5'], 'dp300_ens5': w5['dp300_ens5']}
    grp = np.where(r > HI, 1, np.where(r <= LO, 0, 2)); info[g]['n_high'] = int((grp == 1).sum()); info[g]['n_low'] = int((grp == 0).sum()); info[g]['n_mid'] = int((grp == 2).sum())
    bins = np.minimum((ages // 5).astype(int), 24)
    rng = np.random.default_rng(SEED); BI = rng.integers(0, len(r), (NB, len(r)))
    for m, pr in models.items():
        err = pr.astype(float) - ages; ae = np.abs(err)
        gg = np.where(grp == 1, 1, np.where(grp == 0, 0, -1)); raw, am = stat(ae, bins, gg)
        gg = np.where(grp == 1, 1, np.where(grp == 0, 0, -1))
        bs = np.array([stat(ae[b], bins[b], gg[b]) for b in BI])
        ci = lambda x: [float(np.nanpercentile(x, 2.5)), float(np.nanpercentile(x, 97.5))]
        rows.append({'cohort': g, 'model': m, 'n_high': info[g]['n_high'], 'n_low': info[g]['n_low'], 'n_mid': info[g]['n_mid'],
                     'MAE_high': ae[grp == 1].mean(), 'MAE_low': ae[grp == 0].mean(), 'MAE_mid': ae[grp == 2].mean() if (grp == 2).any() else np.nan,
                     'signed_high': err[grp == 1].mean(), 'signed_low': err[grp == 0].mean(), 'signed_mid': err[grp == 2].mean() if (grp == 2).any() else np.nan,
                     'raw_diff_high_minus_low': raw, 'raw_lo95': ci(bs[:, 0])[0], 'raw_hi95': ci(bs[:, 0])[1],
                     'agematched_diff_high_minus_low': am, 'am_lo95': ci(bs[:, 1])[0], 'am_hi95': ci(bs[:, 1])[1]})
    nh = np.bincount(bins[grp == 1], minlength=25); nl = np.bincount(bins[grp == 0], minlength=25)
    info[g]['high_samples_in_bins_without_low'] = int(nh[nl == 0].sum()); info[g]['age_bins_5y'] = {'n_high': nh.tolist(), 'n_low': nl.tolist()}
    info[g]['mean_age'] = {'high': float(ages[grp == 1].mean()), 'low': float(ages[grp == 0].mean()), 'mid': float(ages[grp == 2].mean()) if (grp == 2).any() else None}
    print(g, 'done', flush=True)
df = pd.DataFrame(rows); df.to_csv(f'{V}/w11_overlap_inflation.csv', index=False)
json.dump({'thresholds': {'high': '>0.9975', 'low': '<=0.995'}, 'bootstrap': NB, 'seed': SEED, 'cohort_info': info, 'rows': rows}, open(f'{V}/w11_overlap_inflation.json', 'w'), indent=1, default=float)
pd.set_option('display.width', 250); print(df.round(3).to_string())
