"""Wave-7 pseudo-batch fallback (Addendum A4-9). Pre-authorized when pass-2 fails G5.
- residualize each CpG on cubic(age) + linear(sex)
- top 50 PCs -> KMeans(100, n_init=10, random_state=0)
- w7_pseudobatch.csv (key, cluster) + cluster-size stats + ARI vs pass-2 labels
- re-run 7.2 pair-stats + 7.3 emb-var with cluster labels (low-confidence tag)
Outputs: v7b/w7_pseudobatch.csv, w7_pseudobatch_stats.json
"""
import os, sys, json, csv
import numpy as np

DATA_DIR = os.environ.get('DATA_DIR', os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'data'))
V7B = os.path.join(DATA_DIR, 'v7b')   # working directory: pipeline inputs and outputs (see data/README.md)
OUTD = os.path.join(V7B, 'kernel_out_w7v2_local')

keys = json.load(open(os.path.join(V7B, 'npz_keys.json')))
y = np.load(os.path.join(V7B, 'npz_y.npy')).astype(np.float64)
sex = np.load(os.path.join(V7B, 'npz_sex.npy'), allow_pickle=True)
# sex may be str codes -> numeric
if sex.dtype.kind in 'OUS':
    sv = np.array([{'f': 0.0, 'm': 1.0, 'female': 0.0, 'male': 1.0}.get(str(s).strip().lower(), np.nan) for s in sex])
else:
    sv = sex.astype(np.float64)
X = np.asarray(np.load(os.path.join(V7B, 'npz_X.npy'), mmap_mode='r'), dtype=np.float64)  # N x 70110

# design: [1, a, a^2, a^3, sex]
A = np.stack([np.ones_like(y), y, y ** 2, y ** 3, np.nan_to_num(sv)], axis=1)
beta, *_ = np.linalg.lstsq(A, X, rcond=None)          # (5, 70110)
Xr = X - A @ beta
del X, A, beta
print('residualized', Xr.shape, flush=True)

from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
PC = PCA(n_components=50, svd_solver='randomized', random_state=0).fit_transform(Xr)
del Xr
km = KMeans(n_clusters=100, n_init=10, random_state=0).fit(PC)
cl = km.labels_
sizes = np.bincount(cl)
print('clusters', len(sizes), 'min/med/max', sizes.min(), int(np.median(sizes)), sizes.max())

# ARI vs pass-2 propagated labels (all rows; label strings -> codes)
labels = list(csv.DictReader(open(os.path.join(OUTD, 'w7_labels.csv'))))
pl = np.array([r['gse_label'] for r in labels])
is_seed = np.array([r['is_seed'] == 'True' for r in labels])
ari_all = adjusted_rand_score(pl, cl)
ari_seed = adjusted_rand_score(pl[is_seed], cl[is_seed])
print('ARI all', round(ari_all, 4), 'ARI seeds', round(ari_seed, 4), 'n_seed', int(is_seed.sum()))

with open(os.path.join(V7B, 'w7_pseudobatch.csv'), 'w', newline='') as fo:
    w = csv.writer(fo); w.writerow(['key', 'cluster'])
    for k, c in zip(keys, cl):
        w.writerow([k, int(c)])
json.dump({'n_clusters': len(sizes), 'size_min': int(sizes.min()),
           'size_med': float(np.median(sizes)), 'size_max': int(sizes.max()),
           'sizes': sizes.tolist(),
           'ari_vs_pass2_all': ari_all, 'ari_vs_pass2_seeds': ari_seed,
           'n_seed_rows': int(is_seed.sum()),
           'note': 'clusters are pseudo-batches; NOT projects/GSEs'},
          open(os.path.join(V7B, 'w7_pseudobatch_stats.json'), 'w'), indent=1)
print('wrote w7_pseudobatch.csv + stats')
