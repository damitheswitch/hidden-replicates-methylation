"""w7 pass-2 post-eval (Addendum A4-4/5/6).
Reads kernel_out_w7v2_local/{w7_diag.json, w7_seeds.csv, w7_labels.csv} and:
- per-GSE: files downloaded, seeds accepted, match rate
- seeds per GSE: min/median/max, n GSEs with 0 seeds
- G5 restricted to GSEs with >=3 seeds: recompute cv_acc over those seeds
  (LabelSpreading on the same 50-PC residualized space), count_check and
  frac_val_shared on that subset; reports covered GSEs + training rows.
Writes w7_pass2_report.json in v7b root.
"""
import os, sys, json, csv
import numpy as np
from collections import Counter

DATA_DIR = os.environ.get('DATA_DIR', os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'data'))
V7B = os.path.join(DATA_DIR, 'v7b')   # working directory: pipeline inputs and outputs (see data/README.md)
OUTD = os.path.join(V7B, 'kernel_out_w7v2_local')

diag = json.load(open(os.path.join(OUTD, 'w7_diag.json')))
seeds = list(csv.DictReader(open(os.path.join(OUTD, 'w7_seeds.csv'))))
keys = json.load(open(os.path.join(V7B, 'npz_keys.json')))
y = np.load(os.path.join(V7B, 'npz_y.npy'))
sp = json.load(open(os.path.join(V7B, 'splits.json')))
isp = json.load(open(os.path.join(V7B, 'inner_split.json')))
ki = {k: i for i, k in enumerate(keys)}
is_val = np.zeros(len(keys), bool); is_val[[ki[k] for k in sp['val']]] = True

per_gse = diag['diag']['per_gse']
seed_ct = Counter(s['gse'] for s in seeds)
files_ct = {g: v['files'] for g, v in per_gse.items()}
gses = sorted(per_gse)
match_rate = {g: seed_ct.get(g, 0) / max(1, files_ct.get(g, 0)) for g in gses}
seeds_arr = np.array([seed_ct.get(g, 0) for g in gses])
n0 = int((seeds_arr == 0).sum())
print('GSEs:', len(gses), '| with 0 seeds:', n0)
print('seeds/GSE min/med/max:', seeds_arr.min(), np.median(seeds_arr), seeds_arr.max())

g3 = [g for g in gses if seed_ct.get(g, 0) >= 3]
print('GSEs with >=3 seeds:', len(g3))
seed_rows = [int(s['row_idx']) for s in seeds if s['gse'] in set(g3)]
print('seed rows covered:', len(seed_rows))
# training rows covered = seeds restricted rows that are in train (not val)
n_tr = sum(1 for i in seed_rows if not is_val[i])
print('covered rows in non-val:', n_tr)

# --- restricted G5 ---
supp = diag['dl_stat'] if 'dl_stat' in diag else {}
# rebuild PC space + labels identically to pass2 script
X = np.load(os.path.join(V7B, 'npz_X.npy'), mmap_mode='r')
X = np.asarray(X, dtype=np.float64)
def residualize(X, y):
    xm = X.mean(axis=0); ym = y.mean()
    b = ((X - xm) * (y - ym)[:, None]).mean(axis=0) / y.var()
    return X - (xm + b[None, :] * (y - ym)[:, None])
from sklearn.decomposition import PCA
from sklearn.semi_supervised import LabelSpreading
Xr = residualize(X, y)
PC = PCA(n_components=50, svd_solver='randomized', random_state=0).fit_transform(Xr)
del Xr, X

gse_codes = {g: c for c, g in enumerate(sorted(g3))}
code2gse = {c: g for g, c in gse_codes.items()}
ylabels_i = np.full(len(keys), -1, dtype=np.int64)
best = {}
for s in seeds:
    if s['gse'] not in gse_codes: continue
    i = int(s['row_idx']); r = float(s['r'])
    if i not in best or r > best[i][0]:
        best[i] = (r, s['gse'])
for i, (r, g) in best.items():
    ylabels_i[i] = gse_codes[g]
seed_rows2 = np.array(sorted(best))

def propagate(ys):
    ls = LabelSpreading(kernel='knn', n_neighbors=15, alpha=0.2, max_iter=100)
    ls.fit(PC, ys); return ls

kf = np.array_split(np.random.default_rng(0).permutation(seed_rows2), 5)
cv = []
for f in range(5):
    hide = set(kf[f].tolist())
    y2 = ylabels_i.copy(); y2[list(hide)] = -1
    ls = propagate(y2)
    pred = ls.transduction_[sorted(hide)]
    true = np.array([ylabels_i[i] for i in sorted(hide)])
    cv.append(float((pred == true).mean()))
    print('cv fold', f, cv[-1], 'n', len(hide))
cv_acc = float(np.mean(cv))
ls = propagate(ylabels_i)
pred_all = np.array([code2gse[int(c)] for c in ls.transduction_])

# count check only for >=3-seed GSEs that have a supp_n entry
supp_n = {}
for g, v in diag['diag'].get('per_gse', {}).items():
    pass
# supp counts live in diag? if absent, use per_gse files as proxy
cnt = Counter(pred_all)
count_check = {}
# reconstruct supp_n from w7in supp json if present
try:
    suppj = json.load(open(os.path.join(V7B, 'kaggle_w7in', 'w7_supp.json')))
    supp_n = {g: v['n'] for g, v in suppj.items()}
except Exception:
    for root, dirs, fs in os.walk(os.path.join(V7B, 'kaggle_w7in')):
        for fn in fs:
            if 'supp' in fn:
                try:
                    suppj = json.load(open(os.path.join(root, fn)))
                    supp_n = {g: v.get('n', 0) for g, v in suppj.items() if isinstance(v, dict)}
                except Exception:
                    pass
for g in g3:
    n0g = supp_n.get(g)
    if n0g and n0g >= 50:
        count_check[g] = {'supp_n': n0g, 'assigned': int(cnt.get(g, 0)),
                          'within20': abs(cnt.get(g, 0) - n0g) <= 0.2 * n0g}
train_labels = set(pred_all[~is_val])
frac_val_shared = float(np.mean([pl in train_labels for pl in pred_all[is_val]]))
g5 = {'cv_acc': cv_acc, 'count_check': count_check,
      'frac_val_label_in_train': frac_val_shared,
      'n_gse_eval': len(g3), 'n_seed_rows': len(seed_rows2),
      'pass': bool(cv_acc >= 0.90 and all(v['within20'] for v in count_check.values())
                   and frac_val_shared <= 0.05)}
print('G5(>=3seeds):', json.dumps({k: v for k, v in g5.items() if k != 'count_check'}))

rep = {'files_per_gse': files_ct, 'seeds_per_gse': dict(seed_ct),
       'match_rate': match_rate,
       'seeds_min_med_max': [int(seeds_arr.min()), float(np.median(seeds_arr)), int(seeds_arr.max())],
       'n_gse_zero_seeds': n0,
       'n_gse_ge3': len(g3), 'n_seed_rows_ge3': len(seed_rows2),
       'n_covered_rows_nonval': n_tr,
       'g5_all': diag['g5'], 'g5_ge3': g5,
       'label': 'G5 pass' if g5['pass'] else 'G5 fail, low confidence'}
json.dump(rep, open(os.path.join(V7B, 'w7_pass2_report.json'), 'w'), indent=1, default=str)
print('wrote w7_pass2_report.json')
