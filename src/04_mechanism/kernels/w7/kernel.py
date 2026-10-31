# maple-v7b-w7: wave-7.1 label recovery on Kaggle CPU.
# a) download <=12 EWAS-db per-sample files per Supp-Table-1 train GSE (single stream)
# b) exact-match each file to npz rows (r>=0.9975, margin>=0.001, |dAge|<=1) -> seeds
# c) propagate GSE labels to all 11,313 rows (top-50 PCs of age-residualised X,
#    LabelSpreading knn k=15 alpha=0.2) -> w7_labels.csv
# d) EPIC block: empirically test for constant 450k-only CpGs (report only)
# G5 gate: 5-fold seed CV >=0.90; count check vs SuppTable n; split check <=0.05.
# On G5 fail: second pass with up to 40 files/GSE, then stop.
import os, sys, json, time, csv, zlib, urllib.request, subprocess
import numpy as np

WORK = '/kaggle/working'; K0 = time.time()
def log(*a):
    print(f'[w7 {time.strftime("%H:%M:%S")} +{time.time()-K0:.0f}s]', *a, flush=True)

def find(name):
    for root, dirs, fs in os.walk('/kaggle/input'):
        if name in fs:
            return os.path.join(root, name)
    raise FileNotFoundError(name)

try:
    CFG = json.load(open(find('cfg_w7.json')))
except FileNotFoundError:
    CFG = {}
MAX_PER_GSE = int(CFG.get('files_per_gse', 12))
PASS = int(CFG.get('pass', 1))
if PASS == 2:
    MAX_PER_GSE = int(CFG.get('files_per_gse', 40))
BASE = 'https://download.cncb.ac.cn/ewas/datahub/EWAS_db/'
NB = 900000

# ---------- inputs ----------
inv = json.load(open(find('ewas_db_inventory.json')))
import csv as _csv
supp_rows = list(_csv.reader(open(find('MOESM4_ESM.csv'), encoding='utf-8-sig')))
hi = [i for i, r in enumerate(supp_rows) if r and r[0].strip().lower() == 'split'][0]
supp = {r[1].strip(): {'n': int(float(r[2])), 'tissue': r[3] if len(r) > 3 else ''}
        for r in supp_rows[hi + 1:] if len(r) >= 3 and r[0].strip().lower() == 'train' and r[1].startswith('GSE')}
log('supp train GSEs', len(supp))

meta = {}
for r in _csv.DictReader(open(find('meta_all_450k_reconstructed.tsv'), encoding='utf-8', errors='replace'), delimiter='\t'):
    sid = r.get('sample_id') or r.get('\ufeffsample_id') or ''
    if sid:
        try: meta[sid] = {'age': float(r['age']), 'gse': r.get('project_id', '')}
        except (TypeError, ValueError): meta[sid] = {'age': None, 'gse': r.get('project_id', '')}
log('meta rows', len(meta))

try:
    import gdown
except ImportError:
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'gdown']); import gdown
NPZ = os.path.join(WORK, 'epiAge_traindata.npz')
if not os.path.exists(NPZ) or os.path.getsize(NPZ) < 1e9:
    t = time.time(); subprocess.run(['gdown', '-q', '1krIh0JC8ejN8gnQpJIHrkqnmINdc9Iyg', '-O', NPZ], check=True)
    log('npz_dl_s', round(time.time() - t, 1))
data = np.load(NPZ, allow_pickle=True); d = data['data'].item()
cpgs = np.asarray(data['cpgs']).astype(str)
keys = json.load(open(find('npz_keys.json')))
N = len(keys)
X = np.zeros((N, 70110), dtype=np.float32); y = np.zeros(N, dtype=np.float32)
for i, k in enumerate(keys):
    X[i] = d[k]['feature']; y[i] = float(np.ravel(d[k]['target'])[0])
del d, data
import gc; gc.collect()
REF = {c: i for i, c in enumerate(cpgs)}
log('npz loaded', N)

sp = json.load(open(find('splits.json')))
ki = {k: i for i, k in enumerate(keys)}
val_idx = np.array([ki[k] for k in sp['val']])
is_val = np.zeros(N, bool); is_val[val_idx] = True

# ---------- a) downloads (single stream, sequential) ----------
def fetch_one(gse, gsm):
    for a in range(4):
        try:
            req = urllib.request.Request(BASE + gse + '/' + gsm + '.txt',
                headers={'Range': f'bytes=0-{NB}', 'User-Agent': 'Mozilla/5.0'})
            dtxt = urllib.request.urlopen(req, timeout=90).read().decode('utf-8', 'replace')
            pos, val_ = [], []
            for line in dtxt.split('\n')[:-1]:
                t = line.find('\t')
                if t < 0: continue
                c = line[:t]; x = line[t + 1:].strip()
                if c in REF and x not in ('NA', ''):
                    try:
                        pos.append(REF[c]); val_.append(float(x))
                    except ValueError:
                        pass
            return np.array(pos, dtype=np.int32), np.array(val_, dtype=np.float64)
        except Exception as e:
            time.sleep(1.5 * (a + 1)); last = repr(e)
    return None, None

gses_todo = [g for g in supp if inv.get(g)]
log('GSEs to download', len(gses_todo), 'files/GSE <=', MAX_PER_GSE)
os.makedirs(os.path.join(WORK, 'prefix'), exist_ok=True)
dl_stat = {'files': 0, 'fails': 0}
t0 = time.time()
for gse in gses_todo:
    out = os.path.join(WORK, 'prefix', f'{gse}_prefix.npz')
    if os.path.exists(out):
        continue
    gsms = inv[gse][:MAX_PER_GSE]
    res = {}
    for gsm in gsms:
        pos, val_ = fetch_one(gse, gsm)
        if pos is not None and len(pos) > 500:
            res[gsm] = (pos, val_); dl_stat['files'] += 1
        else:
            dl_stat['fails'] += 1
    if res:
        all_g = sorted(res)
        P = np.empty(len(all_g), object); V = np.empty(len(all_g), object)
        for i, g in enumerate(all_g): P[i], V[i] = res[g]
        np.savez(out, gsm=np.array(all_g), pos=P, val=V)
    rate = dl_stat['files'] / max(1, time.time() - t0) * 60
    log('gse', gse, 'ok', len(res), '/', len(gsms), f'rate={rate:.1f}/min')
log('downloads done', dl_stat)

# ---------- b) exact matching ----------
zcache = {}
def zrows(pos):
    key = pos.tobytes()
    if key not in zcache:
        if len(zcache) >= 3:
            zcache.pop(next(iter(zcache)))
        sub = X[:, pos].astype(np.float64)
        mu = sub.mean(axis=1); sd = sub.std(axis=1); sd[sd == 0] = 1
        zcache[key] = (sub - mu[:, None]) / sd[:, None]
    return zcache[key]

seeds = []      # (row_idx, gse, gsm, r, margin)
diag = {'per_gse': {}, 'rejects': {'r': 0, 'margin': 0, 'age': 0, 'noage': 0}}
for gse in gses_todo:
    out = os.path.join(WORK, 'prefix', f'{gse}_prefix.npz')
    if not os.path.exists(out): continue
    zf = np.load(out, allow_pickle=True)
    nacc = 0
    for gsm, pos, val_ in zip(zf['gsm'], zf['pos'], zf['val']):
        gv = np.asarray(val_, dtype=np.float64)
        gm = gv.mean(); gsd = gv.std()
        if gsd == 0: diag['rejects']['r'] += 1; continue
        gz = (gv - gm) / gsd
        Z = zrows(pos)
        r = (Z @ gz) / len(pos)
        i1 = int(r.argmax()); r1 = float(r[i1])
        r2 = float(np.partition(r, -2)[-2]) if len(r) > 1 else -1
        if r1 < 0.9975:
            diag['rejects']['r'] += 1; continue
        if r1 - r2 < 0.001:
            diag['rejects']['margin'] += 1; continue
        age = meta.get(gsm, {}).get('age')
        if age is None:
            diag['rejects']['noage'] += 1; continue
        if abs(age - y[i1]) > 1:
            diag['rejects']['age'] += 1; continue
        seeds.append((i1, gse, gsm, r1, r1 - r2)); nacc += 1
    diag['per_gse'][gse] = {'files': int(len(zf['gsm'])), 'accepted': nacc}
    log('match', gse, 'accepted', nacc)
# best seed per row
seed_by_row = {}
for i, gse, gsm, r1, mgn in seeds:
    if i not in seed_by_row or r1 > seed_by_row[i][1]:
        seed_by_row[i] = (gse, r1, gsm)
log('seeds', len(seeds), 'rows labelled', len(seed_by_row))

# ---------- d) EPIC block probe (report only) ----------
epic_probe = {}
rng = np.random.default_rng(0)
cols = rng.choice(X.shape[1], 15000, replace=False)
sub = np.asarray(X[:, cols])
mc = np.array([np.unique(sub[:, j], return_counts=True)[1].max() for j in range(sub.shape[1])])
epic_probe['max_col_mode_count'] = float(mc.max())
epic_probe['cols_mode_gt1500'] = int((mc > 1500).sum())
epic_probe['note'] = ('ref CpGs are the 450k/850k overlap (blood_test_data.py); '
                      'no EPIC-absent CpGs in ref -> constant-fill block not identifiable')
log('epic probe', epic_probe)

# ---------- c) propagation ----------
def residualize(X, y):
    xm = X.mean(axis=0); ym = y.mean()
    b = ((X - xm) * (y - ym)[:, None]).mean(axis=0) / y.var()
    return X - (xm + b[None, :] * (y - ym)[:, None])

from sklearn.decomposition import PCA
from sklearn.semi_supervised import LabelSpreading
Xr = residualize(X, y)
del X
gc.collect()
pca = PCA(n_components=50, svd_solver='randomized', random_state=0)
PC = pca.fit_transform(Xr)
del Xr; gc.collect()
log('pca done evr50', float(pca.explained_variance_ratio_.sum()))

gse_codes = {g: c for c, g in enumerate(sorted(supp))}
code2gse = {c: g for g, c in gse_codes.items()}
ylabels_i = np.full(N, -1, dtype=np.int64)
for i, (gse, r1, gsm) in seed_by_row.items():
    ylabels_i[i] = gse_codes[gse]

def propagate(y_seeded):
    ls = LabelSpreading(kernel='knn', n_neighbors=15, alpha=0.2, max_iter=100)
    ls.fit(PC, y_seeded)
    return ls

# G5 held-out seed CV (5-fold over seeds)
seed_rows = np.array(sorted(seed_by_row))
kf = np.array_split(np.random.default_rng(0).permutation(seed_rows), 5)
cv = []
for f in range(5):
    hide = set(kf[f].tolist())
    y2 = ylabels_i.copy(); y2[list(hide)] = -1
    ls = propagate(y2)
    pred = ls.transduction_[sorted(hide)]
    true = np.array([gse_codes[seed_by_row[i][0]] for i in sorted(hide)])
    cv.append(float((pred == true).mean()))
    log('cv fold', f, 'acc', cv[-1], 'n', len(hide))
cv_acc = float(np.mean(cv))
ls = propagate(ylabels_i)
pred_all_i = ls.transduction_
pred_all = np.array([code2gse[int(c)] for c in pred_all_i])
conf = ls.label_distributions_.max(axis=1)

# count check
from collections import Counter
cnt = Counter(pred_all)
count_check = {g: {'supp_n': supp[g]['n'], 'assigned': int(cnt.get(g, 0)),
                   'within20': abs(cnt.get(g, 0) - supp[g]['n']) <= 0.2 * supp[g]['n']}
               for g in supp if supp[g]['n'] >= 50}
# split check
train_labels = set(pred_all[~is_val])
frac_val_shared = float(np.mean([pl in train_labels for pl in pred_all[is_val]]))
g5 = {'cv_acc': cv_acc, 'count_check': count_check,
      'frac_val_label_in_train': frac_val_shared,
      'pass': bool(cv_acc >= 0.90 and all(v['within20'] for v in count_check.values())
                   and frac_val_shared <= 0.05)}
log('G5', json.dumps({k: v for k, v in g5.items() if k != 'count_check'}))
log('count_check_fails', [g for g, v in count_check.items() if not v['within20']])

with open(os.path.join(WORK, 'w7_labels.csv'), 'w', newline='') as fo:
    w = csv.writer(fo); w.writerow(['key', 'gse_label', 'confidence', 'is_seed'])
    for i, k in enumerate(keys):
        w.writerow([k, pred_all[i], float(conf[i]), i in seed_by_row])
json.dump({'g5': g5, 'cv': cv, 'seeds': len(seeds), 'seed_rows': len(seed_by_row),
           'epic_probe': epic_probe, 'dl_stat': dl_stat, 'diag': diag,
           'pass': PASS, 'files_per_gse': MAX_PER_GSE},
          open(os.path.join(WORK, 'w7_diag.json'), 'w'), indent=1, default=str)
with open(os.path.join(WORK, 'w7_seeds.csv'), 'w', newline='') as fo:
    w = csv.writer(fo); w.writerow(['row_idx', 'key', 'gse', 'gsm', 'r', 'margin'])
    for i, gse, gsm, r1, mgn in seeds:
        w.writerow([i, keys[i], gse, gsm, r1, mgn])
log('DONE pass', PASS, 'g5', g5['pass'])
