"""W13: checks requested by the v1 manuscript review (CPU, existing files only).

1. exposure split: age-matched MAE(copies) - MAE(clean) per cohort, with copies split by whether the
   pool twin is in train_clean (seen by cp300/dp300/A1) or not (unseen). cp300/dp300 = 5-seed mean preds.
2. residual-signature controls: shared-shift energy, top-5 PC share and type-II-minus-type-I sign
   consistency for (a) positive control: IDAT variant pairs of the same samples (GSE87571, GSE210254;
   raw-vs-{swan,bmiq,gmqn}), (b) negative control: clean cohort samples (r <= 0.995) minus their nearest
   pool record (different records).
3. span: fraction of benchmark copy-residual energy inside the span of the training replicate residuals
   used by R2 (groups <= 4, 0.9975 <= r < 0.99999, |dage| <= 1, train_clean), on all 70,110 CpGs;
   reference = dimension ratio of a random subspace.
4. per-cohort copy disagreement reduction for R2 / R2b at each lambda (from their JSON).
Usage: python src/06_replicates/w13_review_checks.py -> w13_review_checks.json
"""
import os
DATA_DIR = os.environ.get('DATA_DIR', os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'data'))
os.chdir(os.path.join(DATA_DIR, 'v7b'))   # this script uses paths relative to the v7b working directory
import csv, json
import numpy as np
import pandas as pd

rng = np.random.default_rng(0)
COH = ['GSE55763', 'GSE87571', 'GSE210254', 'GSE72680', 'GSE40279']
X = np.load('npz_X.npy', mmap_mode='r')
y = np.load('npz_y.npy').astype(np.float64)
keys = json.load(open('npz_keys.json')); ki = {k: i for i, k in enumerate(keys)}
sp = json.load(open('splits.json')); trc = set(sp['train_clean'])
cpgs = np.load('npz_cpgs.npy', allow_pickle=True).astype(str)
ann = pd.read_csv('w11_scratch/ann/GPL13534_full.txt', sep='\t', skiprows=39,
                  usecols=['ID', 'Infinium_Design_Type'], low_memory=False)
dt = dict(zip(ann.ID, ann.Infinium_Design_Type)); typ2 = np.array([dt.get(c) == 'II' for c in cpgs])
A1 = np.load('coef_clean_A1.npz'); w1, b1 = A1['w'], float(A1['b'])
out = {}

def amatch_diff(err_h, age_h, err_l, age_l, B=2000):
    """MAE(high) - MAE(low reweighted to high's 5-y age bins); percentile bootstrap over samples."""
    def stat(eh, ah, el, al):
        bh, bl = np.floor(ah / 5), np.floor(al / 5)
        ok = np.isin(bh, bl); eh, bh = eh[ok], bh[ok]
        u, c = np.unique(bh, return_counts=True); wt = dict(zip(u, c / c.sum()))
        lm = sum(wt[b] * el[bl == b].mean() for b in u)
        return eh.mean() - lm
    if len(err_h) < 5: return None
    s = stat(err_h, age_h, err_l, age_l); bs = []
    for _ in range(B):
        i = rng.integers(0, len(err_h), len(err_h)); j = rng.integers(0, len(err_l), len(err_l))
        bs.append(stat(err_h[i], age_h[i], err_l[j], age_l[j]))
    return {'n': int(len(err_h)), 'diff': float(s), 'lo': float(np.percentile(bs, 2.5)), 'hi': float(np.percentile(bs, 97.5))}

def resid_stats(D):
    sv = np.linalg.svd(D - D.mean(0), compute_uv=False) ** 2
    sh = D[:, typ2].mean(1) - D[:, ~typ2].mean(1)
    return {'n': int(len(D)), 'shared_shift': float((D.mean(0) ** 2).sum() * len(D) / (D ** 2).sum()),
            'top5': float(sv[:5].sum() / sv.sum()),
            'sign_consistency': float(max(np.mean(sh > 0), np.mean(sh < 0))), 'sign_majority': '+' if np.mean(sh > 0) >= 0.5 else '-'}

# ---- 1 + 2b + benchmark residuals for 3
expo, negc, Dbench = {}, {}, []
for g in COH:
    s = np.load(f'cohorts_mi/{g}_sim.npz', allow_pickle=True); v = s['valid']
    Xc = np.load(f'cohorts_mi/{g}_Xf.npy', mmap_mode='r')[v]
    age = np.load(f'cohorts_mi/{g}_agesf.npy').astype(np.float64)[v]
    r, idx, key = s['best_r'], s['argmax_idx'], s['argmax_key'].astype(str)
    w = np.load(f'w5_cohort_preds_{g}.npz')
    pred = {m: np.mean([w[f'{m}_{k}'] for k in range(5)], 0) for m in ['cp300', 'dp300']}
    pred['A1'] = np.asarray(Xc, np.float64) @ w1 + b1
    hi = (r > 0.9975) & (r < 0.99999); lo = r <= 0.995
    seen = np.array([k in trc for k in key])
    expo[g] = {'n_copies': int(hi.sum()), 'n_seen': int((hi & seen).sum()), 'n_unseen': int((hi & ~seen).sum())}
    for m, p in pred.items():
        e = np.abs(p - age)
        for tag, msk in [('all', hi), ('seen', hi & seen), ('unseen', hi & ~seen)]:
            expo[g][f'{m}_{tag}'] = amatch_diff(e[msk], age[msk], e[lo], age[lo])
    li = np.where(lo)[0]
    negc[g] = resid_stats(np.asarray(Xc[li], np.float64) - np.asarray(X[idx[li]], np.float64))
    hv = np.where(hi)[0]
    Dbench.append((g, np.asarray(Xc[hv], np.float32) - np.asarray(X[idx[hv]], np.float32), np.array([k.startswith('val_') for k in key[hv]])))
    print(g, 'exposure', {k: v for k, v in expo[g].items() if isinstance(v, int)}, flush=True)
out['exposure_split'] = expo; out['negative_control_nonreplicate_neighbours'] = negc

# ---- 2a positive control: IDAT variants of the same samples
pos = {}
for g in ['GSE87571', 'GSE210254']:
    V = {t: np.load(f'w6_{g}_{t}_X.npy', mmap_mode='r') for t in ['raw', 'swan', 'bmiq', 'gmqn']}
    for t in ['swan', 'bmiq', 'gmqn']:
        pos[f'{g}_raw_minus_{t}'] = resid_stats(np.asarray(V['raw'], np.float64) - np.asarray(V[t], np.float64))
    pos[f'{g}_bmiq_minus_swan'] = resid_stats(np.asarray(V['bmiq'], np.float64) - np.asarray(V['swan'], np.float64))
out['positive_control_idat_variants'] = pos
print('positive control', {k: {kk: round(vv, 3) if isinstance(vv, float) else vv for kk, vv in v.items()} for k, v in pos.items()}, flush=True)

# ---- 3 span of training replicate residuals (R2 pair rule)
grp = {r_['key']: int(r_['group_id']) for r_ in csv.DictReader(open('../v7/dup_groups.csv'))}
groups = {}
for k in sp['train_clean']:
    if k in grp: groups.setdefault(grp[k], []).append(ki[k])
pairs = []
for rows in groups.values():
    if not 2 <= len(rows) <= 4: continue
    for a in range(len(rows)):
        for b in range(a + 1, len(rows)):
            i, j = rows[a], rows[b]
            rr = np.corrcoef(np.asarray(X[i], np.float64), np.asarray(X[j], np.float64))[0, 1]
            if 0.9975 <= rr < 0.99999 and abs(y[i] - y[j]) <= 1: pairs.append((i, j))
pairs = np.array(pairs)
Dtr = np.asarray(X[pairs[:, 0]], np.float32) - np.asarray(X[pairs[:, 1]], np.float32)
_, svals, Vt = np.linalg.svd(Dtr, full_matrices=False)
Vt = Vt[svals > svals[0] * 1e-6]
span = {'n_train_pairs': int(len(pairs)), 'rank': int(len(Vt)), 'random_subspace_ratio': float(len(Vt) / X.shape[1])}
for g, Db, isval in Dbench:
    for tag, msk in [('all', np.ones(len(Db), bool)), ('val_twins', isval)]:
        if msk.sum() == 0: continue
        D = Db[msk].astype(np.float64)
        span[f'{g}_{tag}'] = {'n': int(msk.sum()), 'energy_in_span': float(((D @ Vt.T) ** 2).sum() / (D ** 2).sum()),
                              'A1_pred_diff_in_span': float(np.abs((D @ Vt.T) @ (Vt @ w1)).mean() / np.abs(D @ w1).mean())}
out['train_replicate_span'] = span
print('span', {k: v for k, v in span.items()}, flush=True)

# ---- 4 per-cohort R2/R2b reductions
pc = {}
for name, f in [('R2', 'w12_r2_replicate_enet.json'), ('R2b', 'w12_r2b_replicate_enet.json')]:
    runs = json.load(open(f))['runs']; base = next(r_ for r_ in runs if r_['kind'] == 'lam' and r_['lam'] == 0)
    pc[name] = {f"{r_['kind']}_lam{r_['lam']:g}_alpha{r_['alpha']:.4g}":
                {g: (None if base[f'{g}_cd_val'] is None else round(1 - r_[f'{g}_cd_val'] / base[f'{g}_cd_val'], 4)) for g in COH}
                for r_ in runs}
out['per_cohort_cd_reduction'] = pc
json.dump(out, open('w13_review_checks.json', 'w'), indent=1)
print('done')
