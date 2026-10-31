"""W12: bootstrap CIs for copy disagreement on benchmark val twins (pilot numbers in w12_found_replicates_pilot.json).

Twins: cohort sample with 0.9975 < best_r < 0.99999 whose pool twin is a val row (neither copy trained on).
Per twin: |pred(cohort copy) - pred(pool copy)|, averaged over 5 seeds for cp300 / dp300; A1 ridge |w.d|.
Cluster bootstrap over pool rows (one pool row can twin several cohort samples), 10,000 reps, seed 0,
95% percentile intervals; per cohort and pooled; paired difference dp300 - cp300.
Usage: python src/06_replicates/w12_cd_bootstrap.py -> w12_cd_bootstrap.json
"""
import os
DATA_DIR = os.environ.get('DATA_DIR', os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'data'))
os.chdir(os.path.join(DATA_DIR, 'v7b'))   # this script uses paths relative to the v7b working directory
import json
import numpy as np

X = np.load('npz_X.npy', mmap_mode='r')
A1 = np.load('coef_clean_A1.npz'); w1 = A1['w']
val = np.load('w5_val_preds.npz')
pos = {k: i for i, k in enumerate(json.load(open('splits.json'))['val'])}
rng = np.random.default_rng(0); B = 10000

def boot(clu, vals):
    """vals: dict name -> per-twin array; clu: cluster id per twin. Returns mean and 95% CI per name."""
    u, inv = np.unique(clu, return_inverse=True)
    S = {k: np.bincount(inv, v, len(u)) for k, v in vals.items()}; N = np.bincount(inv, minlength=len(u))
    draws = rng.integers(0, len(u), (B, len(u)))
    out = {}
    for k in vals:
        bm = S[k][draws].sum(1) / N[draws].sum(1)
        out[k] = {'mean': float(vals[k].mean()), 'lo': float(np.percentile(bm, 2.5)), 'hi': float(np.percentile(bm, 97.5))}
    return out

res, pooled = {}, {k: [] for k in ['cp300', 'dp300', 'A1', 'dp_minus_cp', 'clu']}
for g in ['GSE55763', 'GSE87571', 'GSE210254', 'GSE72680', 'GSE40279']:
    s = np.load(f'cohorts_mi/{g}_sim.npz', allow_pickle=True)
    Xc = np.load(f'cohorts_mi/{g}_Xf.npy', mmap_mode='r')[s['valid']]
    r, idx, key = s['best_r'], s['argmax_idx'], s['argmax_key'].astype(str)
    hv = np.array([i for i in np.where((r > 0.9975) & (r < 0.99999))[0] if key[i] in pos], int)
    if not len(hv):
        res[g] = {'n_val_twins': 0}; continue
    j = np.array([pos[key[i]] for i in hv])
    w = np.load(f'w5_cohort_preds_{g}.npz')
    v = {m: np.mean([np.abs(w[f'{m}_{k}'][hv] - val[f'{m}_{k}'][j]) for k in range(5)], 0) for m in ['cp300', 'dp300']}
    v['A1'] = np.abs((np.asarray(Xc[hv], np.float64) - np.asarray(X[idx[hv]], np.float64)) @ w1)
    v['dp_minus_cp'] = v['dp300'] - v['cp300']
    res[g] = {'n_val_twins': int(len(hv)), 'n_pool_clusters': int(len(np.unique(idx[hv]))), **boot(idx[hv], v)}
    for k in v: pooled[k].append(v[k])
    pooled['clu'].append(idx[hv])
    print(g, {k: (round(x['mean'], 3), round(x['lo'], 3), round(x['hi'], 3)) for k, x in res[g].items() if isinstance(x, dict)}, flush=True)

clu = np.concatenate(pooled.pop('clu'))
res['pooled'] = {'n_val_twins': int(len(clu)), **boot(clu, {k: np.concatenate(x) for k, x in pooled.items()})}
print('pooled', {k: (round(x['mean'], 3), round(x['lo'], 3), round(x['hi'], 3)) for k, x in res['pooled'].items() if isinstance(x, dict)})
json.dump(res, open('w12_cd_bootstrap.json', 'w'), indent=1)
