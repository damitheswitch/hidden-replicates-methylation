"""W10 P7c: label-offset scale in the real training pool. dp300 residuals (pred-true) per KMeans(100) cluster
(w7_pseudobatch.csv). Estimator (method of moments, est() L30-L45, tau2 at L36): tau2 = Var_c(mean_c) - mean_c(s2_c/n_c),
Var over clusters with ddof=1, s2_c within-cluster residual variance (ddof=1), n_c cluster size, clusters with n_c>=2;
tau = sqrt(max(tau2,0)). Also precision-weighted DerSimonian-Laird estimate. Train rows = splits['train'] (n=8764, in-sample
for dp300 inner-train rows); held-out val rows = splits['val'] (n=2549) reported alongside."""
import os, sys, json
import numpy as np, pandas as pd
DATA_DIR = os.environ.get('DATA_DIR', os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'data'))
V7B = os.path.join(DATA_DIR, 'v7b')   # working directory: pipeline inputs and outputs (see data/README.md)
MIP = os.path.dirname(V7B)
sys.path.insert(0, os.path.join(MIP, 'MAPLE')); sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), _d) for _d in ('03_models', '05_preprocessing_variants')]
import maple_arms as M, w6_eval as W
keys = json.load(open(os.path.join(V7B, 'npz_keys.json'))); ki = {k: i for i, k in enumerate(keys)}
y = np.load(os.path.join(V7B, 'npz_y.npy')).astype(np.float64)
pb = pd.read_csv(os.path.join(V7B, 'w7_pseudobatch.csv')).set_index('key').cluster
cl = np.array([pb[k] for k in keys])
sp = json.load(open(os.path.join(V7B, 'splits.json')))
tr = np.array(sorted(ki[k] for k in sp['train'])); va = np.array(sorted(ki[k] for k in sp['val']))
Xall = np.load(os.path.join(V7B, 'npz_X.npy'), mmap_mode='r')
ck = W.load_models()
cache = os.path.join(V7B, 'w10_dp300_allrows_preds.npy')
if os.path.exists(cache): P = np.load(cache)
else:
    P = np.zeros((5, len(keys)))
    for s in range(5):
        for i in range(0, len(keys), 1500):
            sl = slice(i, min(i + 1500, len(keys)))
            P[s, sl] = M.load_predict(ck[f'dp300_{s}'], np.asarray(Xall[sl]), 'cpu')
        print('seed', s, 'done', flush=True)
    np.save(cache, P)

def est(res, c):
    ids = np.unique(c); m = []; v = []; n = []
    for g in ids:
        r = res[c == g]
        if len(r) >= 2: m.append(r.mean()); v.append(r.var(ddof=1)); n.append(len(r))
    m, v, n = map(np.array, (m, v, n))
    naive = m.var(ddof=1); noise = np.mean(v / n); tau2 = naive - noise
    w = 1 / (v / n); mw = (w * m).sum() / w.sum(); Q = (w * (m - mw) ** 2).sum()
    dl = max(0.0, (Q - (len(m) - 1)) / (w.sum() - (w ** 2).sum() / w.sum()))
    return {'n_clusters': int(len(m)), 'sd_of_cluster_means': float(np.sqrt(naive)), 'mean_noise_var': float(noise),
            'tau2_mom': float(tau2), 'tau_mom': float(np.sqrt(max(tau2, 0))), 'tau_dl': float(np.sqrt(dl)),
            'overall_mean_resid': float(res.mean()), 'median_cluster_n': float(np.median(n))}
out = {'script': 'scripts/w10_offset_scale.py', 'estimator': 'method of moments: tau2 = var(cluster means) - mean(s2_c/n_c); DL as secondary'}
for name, rows in [('train', tr), ('val_heldout', va)]:
    out[name] = {}
    res_e = P.mean(0)[rows] - y[rows]
    out[name]['ens5'] = est(res_e, cl[rows])
    out[name]['per_seed'] = {f'dp300_{s}': est(P[s][rows] - y[rows], cl[rows]) for s in range(5)}
    out[name]['mae_ens5'] = float(np.abs(res_e).mean())
    # permutation null: shuffled cluster labels
    rng = np.random.default_rng(0)
    out[name]['perm_null_tau_mom'] = [est(res_e, rng.permutation(cl[rows]))['tau_mom'] for _ in range(20)]
f = json.load(open(os.path.join(V7B, 'w10_frontier.json'))); f['offset_scale_estimate'] = out
json.dump(f, open(os.path.join(V7B, 'w10_frontier.json'), 'w'), indent=1)
print(json.dumps({k: {kk: (vv if kk != 'per_seed' else {s: x['tau_mom'] for s, x in vv.items()}) for kk, vv in v.items()} for k, v in out.items() if isinstance(v, dict)}, indent=1))
