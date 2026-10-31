"""W12 R2 (CPU go/no-go): elastic net with found-replicate rows vs plain elastic net.

Replicate penalty lam * mean_pairs (beta.d)^2 is added by appending rows sqrt(lam*n/m)*d with
target 0 to the (centred) design matrix; no intercept on those rows (X, y centred, fit_intercept=False).
  - training rows: splits.json train_clean; test rows: val (group-disjoint by v7/dup_groups.csv is CHECKED, not assumed)
  - features: top-N CpGs by |corr(age)| on train_clean (default 20,000)
  - replicate pairs: within-train_clean dup groups of size <= --max-group (no chaining),
    0.9975 <= r(70110 CpGs) < 0.99999 (non-exact), |age diff| <= 1
  - alpha: GroupKFold ElasticNetCV at lam=0 (or --alpha), then held fixed; alpha x {1/4, 4} at lam=0 is
    the shrinkage control (does plain stronger regularisation buy the same robustness?)
Metrics per fit:
  val MAE; clean-cohort MAE (valid & best_r <= 0.995) for 5 cohorts;
  copy disagreement |beta.(x_cohort - x_pool)| on benchmark twins (0.9975 < best_r < 0.99999) whose pool
  row is in val (neither copy trained on) and on all twins; W6 spread = mean per-sample SD across
  raw/SWAN/BMIQ/GMQN (GSE87571, GSE210254; never trained on).
Kill rule (pre-registered in the project notes of 2026-10-31, before the run): GO iff some lam > 0 cuts pooled val-twin copy
disagreement by >= 20% vs lam=0 while mean clean-cohort MAE rises <= 0.1 y.
Usage: python src/06_replicates/w12_r2_replicate_enet.py [--n-feat 20000] [--alpha A] -> w12_r2_replicate_enet.json
"""
import os
DATA_DIR = os.environ.get('DATA_DIR', os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'data'))
os.chdir(os.path.join(DATA_DIR, 'v7b'))   # this script uses paths relative to the v7b working directory
import argparse, csv, json, time
import numpy as np
from sklearn.linear_model import ElasticNet, ElasticNetCV
from sklearn.model_selection import GroupKFold

ap = argparse.ArgumentParser()
ap.add_argument('--n-feat', type=int, default=20000)
ap.add_argument('--alpha', type=float, default=None)
ap.add_argument('--l1-ratio', type=float, default=0.5)
ap.add_argument('--lams', default='0,0.1,1,10,100')
ap.add_argument('--max-group', type=int, default=4)
ap.add_argument('--out', default='w12_r2_replicate_enet.json')
a = ap.parse_args()
t0 = time.time()
log = lambda *s: print('[%5.0fs]' % (time.time() - t0), *s, flush=True)
COHORTS = ['GSE55763', 'GSE87571', 'GSE210254', 'GSE72680', 'GSE40279']

X = np.load('npz_X.npy', mmap_mode='r')
y = np.load('npz_y.npy').astype(np.float64)
keys = json.load(open('npz_keys.json')); ki = {k: i for i, k in enumerate(keys)}
sp = json.load(open('splits.json'))
tr = np.array([ki[k] for k in sp['train_clean']]); va = np.array([ki[k] for k in sp['val']])
grp = {r['key']: int(r['group_id']) for r in csv.DictReader(open('../v7/dup_groups.csv'))}
gid = np.array([grp.get(k, -1 - i) for i, k in enumerate(keys)])  # singletons get unique negative ids
span = len(set(gid[tr]) & set(gid[va]))
log('train_clean', len(tr), 'val', len(va), 'dup groups spanning train_clean/val:', span)

# ---- features: top-N |corr(age)| on train_clean (chunked, X is 11313 x 70110)
Xtr_full = np.asarray(X[tr], np.float32)
ytr = y[tr]; yc = ytr - ytr.mean()
xm = Xtr_full.mean(0)
cor = np.empty(X.shape[1])
for s in range(0, X.shape[1], 5000):
    B = Xtr_full[:, s:s + 5000].astype(np.float64) - xm[s:s + 5000]
    cor[s:s + 5000] = (B.T @ yc) / (np.sqrt((B ** 2).sum(0)) * np.sqrt((yc ** 2).sum()) + 1e-12)
F = np.sort(np.argsort(-np.abs(cor))[:a.n_feat])
mu = xm[F].astype(np.float64)
Xtr = Xtr_full[:, F].astype(np.float64) - mu
del Xtr_full
log('features', len(F))

# ---- strict within-train_clean replicate pairs
trset = set(tr.tolist()); groups = {}
for i in tr:
    if gid[i] >= 0: groups.setdefault(gid[i], []).append(i)
pairs, rej = [], {'big_group': 0, 'exact': 0, 'low_r': 0, 'age': 0}
for g, rows in groups.items():
    if len(rows) < 2: continue
    if len(rows) > a.max_group: rej['big_group'] += len(rows) * (len(rows) - 1) // 2; continue
    for p in range(len(rows)):
        for q in range(p + 1, len(rows)):
            i, j = rows[p], rows[q]
            r = np.corrcoef(np.asarray(X[i], np.float64), np.asarray(X[j], np.float64))[0, 1]
            if r >= 0.99999: rej['exact'] += 1
            elif r < 0.9975: rej['low_r'] += 1
            elif abs(y[i] - y[j]) > 1: rej['age'] += 1
            else: pairs.append((i, j))
pairs = np.array(pairs, int).reshape(-1, 2)
D = np.asarray(X[pairs[:, 0]], np.float64)[:, F] - np.asarray(X[pairs[:, 1]], np.float64)[:, F]
m = len(pairs); n = len(tr)
log('replicate pairs kept', m, 'rejected', rej)
if m == 0: raise SystemExit('no replicate pairs passed the filter; stop')

# ---- evaluation sets
def load_cohort(g):
    s = np.load(f'cohorts_mi/{g}_sim.npz', allow_pickle=True)
    v = s['valid']; Xc = np.load(f'cohorts_mi/{g}_Xf.npy', mmap_mode='r')[v]
    ages = np.load(f'cohorts_mi/{g}_agesf.npy').astype(np.float64)
    if len(ages) == len(v): ages = ages[v]
    assert len(ages) == len(Xc), (g, len(ages), len(Xc))
    r, idx = s['best_r'], s['argmax_idx']
    clean = np.where(r <= 0.995)[0]
    tw = np.where((r > 0.9975) & (r < 0.99999))[0]
    vset = set(va.tolist())
    tw_val = np.array([t for t in tw if idx[t] in vset], int)
    Xclean = np.asarray(Xc[clean], np.float64)[:, F]
    dtw = lambda t: np.asarray(Xc[t], np.float64)[:, F] - np.asarray(X[idx[t]], np.float64)[:, F]
    return dict(Xclean=Xclean, yclean=ages[clean], Dtw=dtw(tw), Dtw_val=dtw(tw_val) if len(tw_val) else np.zeros((0, len(F))))
coh = {g: load_cohort(g) for g in COHORTS}
Xva = np.asarray(X[va], np.float64)[:, F]
gsm_ok = {g: json.load(open(f'w6_{g}_gsm_eval.json')) for g in ['GSE87571', 'GSE210254']}
w6 = {g: [np.asarray(np.load(f'w6_{g}_{v}_X.npy', mmap_mode='r'), np.float64)[:, F] for v in ['raw', 'swan', 'bmiq', 'gmqn']]
      for g in gsm_ok}
for g in w6: assert all(len(V) == len(gsm_ok[g]) for V in w6[g]), g
log('eval sets', {g: (len(c['yclean']), len(c['Dtw']), len(c['Dtw_val'])) for g, c in coh.items()})

def evaluate(w):
    b = ytr.mean() - mu @ w
    o = {'n_nonzero': int((w != 0).sum()), 'val_mae': float(np.abs(Xva @ w + b - y[va]).mean())}
    for g, c in coh.items():
        o[f'{g}_clean_mae'] = float(np.abs(c['Xclean'] @ w + b - c['yclean']).mean())
        o[f'{g}_cd_all'] = float(np.abs(c['Dtw'] @ w).mean()) if len(c['Dtw']) else None
        o[f'{g}_cd_val'] = float(np.abs(c['Dtw_val'] @ w).mean()) if len(c['Dtw_val']) else None
    o['clean_mae_mean'] = float(np.mean([o[f'{g}_clean_mae'] for g in coh]))
    num = sum(np.abs(c['Dtw_val'] @ w).sum() for c in coh.values()); den = sum(len(c['Dtw_val']) for c in coh.values())
    o['cd_val_pooled'] = float(num / den)
    o['train_rep_cd'] = float(np.abs(D @ w).mean())
    for g, Vs in w6.items():
        o[f'{g}_w6_spread'] = float(np.stack([V @ w + b for V in Vs]).std(0).mean())
    return o

# ---- alpha at lam=0
if a.alpha is None:
    cv = ElasticNetCV(l1_ratio=a.l1_ratio, alphas=12, cv=list(GroupKFold(3).split(Xtr, yc, gid[tr])), fit_intercept=False,
                      max_iter=5000, tol=1e-3, n_jobs=1)  # parallel folds would copy the 1.3 GB matrix
    cv.fit(Xtr, yc)
    alpha = float(cv.alpha_); log('CV alpha', alpha)
else:
    alpha = a.alpha

def fit(lam, al):
    if lam > 0:
        Z = np.vstack([Xtr, np.sqrt(lam * n / m) * D]); t = np.concatenate([yc, np.zeros(m)])
        al_eff = al * n / len(t)  # keep the penalty's weight relative to the data loss fixed
    else:
        Z, t, al_eff = Xtr, yc, al
    e = ElasticNet(alpha=al_eff, l1_ratio=a.l1_ratio, fit_intercept=False, max_iter=10000, tol=1e-4, selection='random', random_state=0)
    e.fit(Z, t)
    return e.coef_

runs = []
for tag, lam, al in ([('lam', float(l), alpha) for l in a.lams.split(',')]
                     + [('shrink', 0.0, alpha / 4), ('shrink', 0.0, alpha * 4)]):
    w = fit(lam, al); o = {'kind': tag, 'lam': lam, 'alpha': al, **evaluate(w)}
    runs.append(o)
    log(tag, 'lam', lam, 'alpha %.4g' % al, {k: round(v, 3) for k, v in o.items() if k in
        ('val_mae', 'clean_mae_mean', 'cd_val_pooled', 'train_rep_cd', 'GSE87571_w6_spread', 'GSE210254_w6_spread')})
    json.dump({'args': vars(a), 'alpha': alpha, 'n_pairs': m, 'pair_rejects': rej, 'groups_spanning_split': span,
               'runs': runs}, open(a.out, 'w'), indent=1)  # checkpoint after each fit

base = next(r for r in runs if r['kind'] == 'lam' and r['lam'] == 0)
dec = []
for r in runs:
    if r['kind'] != 'lam' or r['lam'] == 0: continue
    red = 1 - r['cd_val_pooled'] / base['cd_val_pooled']; dmae = r['clean_mae_mean'] - base['clean_mae_mean']
    dec.append({'lam': r['lam'], 'cd_reduction': red, 'clean_mae_delta': dmae, 'pass': bool(red >= 0.20 and dmae <= 0.10)})
verdict = 'GO' if any(d['pass'] for d in dec) else 'NO-GO'
json.dump({'args': vars(a), 'alpha': alpha, 'n_pairs': m, 'pair_rejects': rej, 'groups_spanning_split': span,
           'runs': runs, 'decision': dec, 'verdict': verdict}, open(a.out, 'w'), indent=1)
log('decision', dec); log('VERDICT', verdict)
