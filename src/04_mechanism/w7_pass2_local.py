"""Wave-7.1 pass-2 (files_per_gse=40) LOCAL run — faithful port of
kaggle_w7/kernel.py. The Kaggle retry (pass 2) was killed at the 12h CPU cap
mid-download (~90/167 GSEs); this script completes the SAME single retry where
the download bottleneck is the only difference.
Differences vs kernel (all recorded as deviations):
  - runs locally, not on Kaggle CPU
  - reuses pass-1 prefix npzs (files 1..12 already fetched/parsed) and only
    downloads files 13..40 per GSE (files are deterministic: inv[gse][:40])
  - downloads via a small thread pool (8 workers) instead of strictly serial
Everything else (fetch_one range/parse, r>=0.9975, margin>=0.001, |dAge|<=1,
LabelSpreading knn k=15 alpha=0.2, G5 rules, EPIC probe) identical.
"""
import os, sys, json, time, csv, urllib.request
import numpy as np
from concurrent.futures import ThreadPoolExecutor

DATA_DIR = os.environ.get('DATA_DIR', os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'data'))
V7B = os.path.join(DATA_DIR, 'v7b')   # working directory: pipeline inputs and outputs (see data/README.md)
WIN = os.path.join(V7B, 'kaggle_w7in')
WORK = os.path.join(V7B, 'kernel_out_w7')          # reuse pass-1 outputs/prefix
PREF = os.path.join(WORK, 'prefix')
OUTD = os.path.join(V7B, 'kernel_out_w7v2_local')
os.makedirs(OUTD, exist_ok=True)
MAX_PER_GSE = 40
BASE = 'https://download.cncb.ac.cn/ewas/datahub/EWAS_db/'
NB = 900000
K0 = time.time()
def log(*a): print(f'[w7L {time.strftime("%H:%M:%S")} +{time.time()-K0:.0f}s]', *a, flush=True)

# ---------- inputs ----------
inv = json.load(open(os.path.join(WIN, 'ewas_db_inventory.json')))
import csv as _csv
supp_rows = list(_csv.reader(open(os.path.join(WIN, 'MOESM4_ESM.csv'), encoding='utf-8-sig')))
hi = [i for i, r in enumerate(supp_rows) if r and r[0].strip().lower() == 'split'][0]
supp = {r[1].strip(): {'n': int(float(r[2])), 'tissue': r[3] if len(r) > 3 else ''}
        for r in supp_rows[hi + 1:] if len(r) >= 3 and r[0].strip().lower() == 'train' and r[1].startswith('GSE')}
log('supp train GSEs', len(supp))

meta = {}
for r in _csv.DictReader(open(os.path.join(WIN, 'meta_all_450k_reconstructed.tsv'), encoding='utf-8', errors='replace'), delimiter='\t'):
    sid = r.get('sample_id') or r.get('\ufeffsample_id') or ''
    if sid:
        try: meta[sid] = {'age': float(r['age']), 'gse': r.get('project_id', '')}
        except (TypeError, ValueError): meta[sid] = {'age': None, 'gse': r.get('project_id', '')}
log('meta rows', len(meta))

cpgs = np.load(os.path.join(V7B, 'npz_cpgs.npy'), allow_pickle=True).astype(str)
keys = json.load(open(os.path.join(V7B, 'npz_keys.json')))
N = len(keys)
X = np.load(os.path.join(V7B, 'npz_X.npy'), mmap_mode='r')
y = np.load(os.path.join(V7B, 'npz_y.npy')).astype(np.float64)
REF = {c: i for i, c in enumerate(cpgs)}
log('npz loaded', N)

sp = json.load(open(os.path.join(WIN, 'splits.json')))
ki = {k: i for i, k in enumerate(keys)}
val_idx = np.array([ki[k] for k in sp['val']])
is_val = np.zeros(N, bool); is_val[val_idx] = True

# ---------- a) downloads (thread pool; only files beyond pass-1 set) ----------
import subprocess
def fetch_one(gse, gsm):
    # curl, not urllib: CNCB TLS handshake fails under Python's OpenSSL locally
    for a in range(4):
        try:
            p = subprocess.run(['curl', '-sS', '--max-time', '90', '-r', f'0-{NB}',
                                '-A', 'Mozilla/5.0', BASE + gse + '/' + gsm + '.txt'],
                               capture_output=True, text=True)
            if p.returncode != 0:
                raise RuntimeError('curl rc=%s %s' % (p.returncode, p.stderr[:120]))
            dtxt = p.stdout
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
dl_stat = {'files': 0, 'fails': 0, 'reused': 0}
t0 = time.time()

def load_existing(gse):
    """pass-1 prefix -> {gsm:(pos,val)} or {}"""
    out = os.path.join(PREF, f'{gse}_prefix.npz')
    if not os.path.exists(out):
        return {}
    zf = np.load(out, allow_pickle=True)
    return {g_: (zf['pos'][i], zf['val'][i]) for i, g_ in enumerate(zf['gsm'])}

def do_gse(gse):
    have = load_existing(gse)                     # pass-1 files (first <=12)
    want = inv[gse][:MAX_PER_GSE]                 # spec list, in inventory order
    need = [g_ for g_ in want if g_ not in have]  # only the tail (13..40) plus any pass-1 failures
    res = dict(have)
    fetched = failed = 0
    if need:
        with ThreadPoolExecutor(max_workers=8) as ex:
            for gsm, (pos, val_) in zip(need, ex.map(lambda g_: fetch_one(gse, g_), need)):
                if pos is not None and len(pos) > 500:
                    res[gsm] = (pos, val_); fetched += 1
                else:
                    failed += 1
    if res:
        all_g = sorted(res)
        P = np.empty(len(all_g), object); V = np.empty(len(all_g), object)
        for i, g_ in enumerate(all_g): P[i], V[i] = res[g_]
        np.savez(os.path.join(OUTD, f'{gse}_prefix.npz'), gsm=np.array(all_g), pos=P, val=V)
    return gse, len(have), len(need), fetched, failed, len(res)

for gse in gses_todo:
    g_, nhav, nneed, nok, nfail, nres = do_gse(gse)
    dl_stat['files'] += nok; dl_stat['fails'] += nfail; dl_stat['reused'] += nhav
    rate = dl_stat['files'] / max(1, time.time() - t0) * 60
    log('gse', g_, 'have', nhav, 'new_ok', nok, '/', nneed, 'tot', nres, f'rate={rate:.1f}/min')
log('downloads done', dl_stat)

# ---------- b) exact matching (identical) ----------
X = np.asarray(X)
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

seeds = []
diag = {'per_gse': {}, 'rejects': {'r': 0, 'margin': 0, 'age': 0, 'noage': 0}}
for gse in gses_todo:
    out = os.path.join(OUTD, f'{gse}_prefix.npz')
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
seed_by_row = {}
for i, gse, gsm, r1, mgn in seeds:
    if i not in seed_by_row or r1 > seed_by_row[i][1]:
        seed_by_row[i] = (gse, r1, gsm)
log('seeds', len(seeds), 'rows labelled', len(seed_by_row))

# ---------- d) EPIC block probe (identical) ----------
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

# ---------- c) propagation (identical) ----------
def residualize(X, y):
    xm = X.mean(axis=0); ym = y.mean()
    b = ((X - xm) * (y - ym)[:, None]).mean(axis=0) / y.var()
    return X - (xm + b[None, :] * (y - ym)[:, None])

from sklearn.decomposition import PCA
from sklearn.semi_supervised import LabelSpreading
Xr = residualize(np.asarray(X, dtype=np.float64), y)
pca = PCA(n_components=50, svd_solver='randomized', random_state=0)
PC = pca.fit_transform(Xr)
del Xr
import gc; gc.collect()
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

from collections import Counter
cnt = Counter(pred_all)
count_check = {g: {'supp_n': supp[g]['n'], 'assigned': int(cnt.get(g, 0)),
                   'within20': abs(cnt.get(g, 0) - supp[g]['n']) <= 0.2 * supp[g]['n']}
               for g in supp if supp[g]['n'] >= 50}
train_labels = set(pred_all[~is_val])
frac_val_shared = float(np.mean([pl in train_labels for pl in pred_all[is_val]]))
g5 = {'cv_acc': cv_acc, 'count_check': count_check,
      'frac_val_label_in_train': frac_val_shared,
      'pass': bool(cv_acc >= 0.90 and all(v['within20'] for v in count_check.values())
                   and frac_val_shared <= 0.05)}
log('G5', json.dumps({k: v for k, v in g5.items() if k != 'count_check'}))
log('count_check_fails', [g for g, v in count_check.items() if not v['within20']])

with open(os.path.join(OUTD, 'w7_labels.csv'), 'w', newline='') as fo:
    w = csv.writer(fo); w.writerow(['key', 'gse_label', 'confidence', 'is_seed'])
    for i, k in enumerate(keys):
        w.writerow([k, pred_all[i], float(conf[i]), i in seed_by_row])
json.dump({'g5': g5, 'cv': cv, 'seeds': len(seeds), 'seed_rows': len(seed_by_row),
           'epic_probe': epic_probe, 'dl_stat': dl_stat, 'diag': diag,
           'pass': 2, 'files_per_gse': MAX_PER_GSE,
           'deviations': ['local run (Kaggle pass-2 killed at 12h cap mid-download)',
                          'reused pass-1 prefix npzs for files 1..12',
                          'ThreadPool(8) downloads instead of serial']},
          open(os.path.join(OUTD, 'w7_diag.json'), 'w'), indent=1, default=str)
with open(os.path.join(OUTD, 'w7_seeds.csv'), 'w', newline='') as fo:
    w = csv.writer(fo); w.writerow(['row_idx', 'key', 'gse', 'gsm', 'r', 'margin'])
    for i, gse, gsm, r1, mgn in seeds:
        w.writerow([i, keys[i], gse, gsm, r1, mgn])
log('DONE pass 2 g5', g5['pass'])
