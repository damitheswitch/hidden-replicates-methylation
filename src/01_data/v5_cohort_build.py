"""v5 CPU-2 prep: rebuild FULL (unfiltered) cohort matrices + similarity vs npz.
For each cohort writes cohorts_full/<GSE>_Xf.npy, _agesf.npy, _colsf.json, _sim.npz
(best_r, argmax npz idx over valid-age rows, n matches >0.995, any-same-age flag).
GSE72680: TRUE mapping via SOFT !Sample_description sentrix->GSM + GSM->age
(also reports how often the old positional assumption was wrong).
"""
import os, sys, json, re, gzip, time
import numpy as np
DATA_DIR = os.environ.get('DATA_DIR', os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'data'))
V7B = os.path.join(DATA_DIR, 'v7b')   # working directory: pipeline inputs and outputs (see data/README.md)
MIP = os.path.dirname(V7B)
sys.path.insert(0, os.path.join(MIP, 'MAPLE')); sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), _d) for _d in ('01_data',)]
import geo_parse as G
from prep_cohort import sm_meta, read_beta

OUT = os.path.join(V7B, 'cohorts_full'); os.makedirs(OUT, exist_ok=True)

def load_npz_ref():
    X = np.asarray(np.load(os.path.join(V7B, 'npz_X.npy'), mmap_mode='r'), dtype=np.float32)
    y = np.load(os.path.join(V7B, 'npz_y.npy')).astype(np.float32)
    keys = json.load(open(os.path.join(V7B, 'npz_keys.json')))
    Xn = X - X.mean(1, keepdims=True)
    Xn /= (np.linalg.norm(Xn, axis=1, keepdims=True) + 1e-9)
    return Xn, y, keys

def sims(Xe, Xn, ye, y_npz):
    """per cohort-row: max centered-cosine r, argmax idx, #npz rows>0.995, any same-age flag."""
    Xe2 = Xe - Xe.mean(1, keepdims=True)
    Xe2 /= (np.linalg.norm(Xe2, axis=1, keepdims=True) + 1e-9)
    best = np.full(len(Xe2), -1.0); arg = np.zeros(len(Xe2), np.int64)
    n995 = np.zeros(len(Xe2), np.int32); same = np.zeros(len(Xe2), bool)
    for i in range(0, len(Xe2), 256):
        S = Xe2[i:i+256] @ Xn.T
        j = S.argmax(1)
        best[i:i+256] = S[np.arange(len(j)), j]
        arg[i:i+256] = j
        m = S > 0.995
        n995[i:i+256] = m.sum(1)
        for r_, c in enumerate(range(i, min(i+256, len(Xe2)))):
            if m[r_].any():
                same[c] = bool(np.any(np.abs(y_npz[m[r_]] - ye[c]) < 1e-6))
    return best, arg, n995, same

def save(gse, X, ages, cols, sim):
    np.save(os.path.join(OUT, f'{gse}_Xf.npy'), X.astype(np.float32))
    np.save(os.path.join(OUT, f'{gse}_agesf.npy'), np.asarray(ages, np.float32))
    json.dump(list(map(str, cols)), open(os.path.join(OUT, f'{gse}_colsf.json'), 'w'))
    np.savez(os.path.join(OUT, f'{gse}_sim.npz'), **sim)
    print(f'SAVED {gse}: X{X.shape} valid={int(np.isfinite(ages).sum())}', flush=True)

def build(gse, ref):
    Xn, y_npz, keys = ref
    t = time.time()
    if gse == 'GSE55763':
        SM = os.path.join(MIP, 'geo', 'GSE55763_series_matrix.txt.gz')
        f = G.open_gz(SM); title = gsm = None; chars = []
        for line in f:
            if line.startswith('!Sample_title'):
                title = [x.strip().strip('"') for x in line.rstrip('\n').split('\t')[1:]]
            elif line.startswith('!Sample_geo_accession'):
                gsm = [x.strip().strip('"') for x in line.rstrip('\n').split('\t')[1:]]
            elif line.startswith('!Sample_characteristics_ch1'):
                chars.append(line)
            elif line.startswith('!series_matrix_table_begin'):
                break
        f.close()
        ages_sm = G.parse_ages_from_char(chars, len(gsm))
        sx2 = {}
        for tt, a_ in zip(title, ages_sm):
            m = re.search(r'(\d{10}_R\d{2}C\d{2})', tt or '')
            if m: sx2[m.group(1)] = a_
        ids, keep, rows, names, tr = read_beta(os.path.join(V7B, 'GSE55763_normalized_betas.txt.gz'),
                                               lambda c: 'Pval' not in c and 'pval' not in c)
        refc, _ = G.ref_cpgs(V7B)
        X, cov = G._rows_to_X(ids, keep, rows, refc, len(names))
        ages = np.array([sx2.get(nm, np.nan) for nm in names], np.float32)
        cols = names
    elif gse == 'GSE87571':
        title, gsm, ages_sm, supp = sm_meta(os.path.join(V7B, 'GSE87571_sm.gz'))
        Xs = []; names_all = []
        refc, _ = G.ref_cpgs(V7B)
        for m_ in ['GSE87571_m1.gz', 'GSE87571_m2.gz']:
            ids, keep, rows, names, tr = read_beta(os.path.join(V7B, m_), lambda c: not c.endswith('.1'))
            X, cov = G._rows_to_X(ids, keep, rows, refc, len(names))
            Xs.append(X); names_all += names
        X = np.vstack(Xs); cols = names_all
        tpos = {}
        for i, tt in enumerate(title):
            mm = re.match(r'X(\d+)', tt or '')
            if mm: tpos[f'X{mm.group(1)}'] = i
        ages = np.array([ages_sm[tpos[c]] if c in tpos else np.nan for c in cols], np.float32)
    elif gse == 'GSE210254':
        title, gsm, ages_sm, supp = sm_meta(os.path.join(V7B, 'GSE210254_sm.gz'))
        ids, keep, rows, names, tr = read_beta(os.path.join(V7B, 'GSE210254_beta.gz'),
                                               lambda c: c.startswith('Methylation'))
        refc, _ = G.ref_cpgs(V7B)
        X, cov = G._rows_to_X(ids, keep, rows, refc, len(names))
        idx = [int(re.search(r'(\d+)$', nm).group(1)) - 1 for nm in names]
        ages = np.array([ages_sm[i] if 0 <= i < len(ages_sm) else np.nan for i in idx], np.float32)
        cols = [gsm[i] if 0 <= i < len(gsm) else nm for i, nm in zip(idx, names)]
    elif gse == 'GSE72680':
        ids, keep, rows, names, tr = read_beta(os.path.join(V7B, 'GSE72680_beta.gz'),
                                               lambda c: 'PVal' not in c and 'Pval' not in c)
        refc, _ = G.ref_cpgs(V7B)
        X, cov = G._rows_to_X(ids, keep, rows, refc, len(names))
        sx2g = json.load(open(os.path.join(V7B, 'GSE72680_sx2gsm.json')))
        g2a = json.load(open(os.path.join(V7B, 'GSE72680_gsm2age.json')))
        _, gsm_sm, ages_sm, _ = sm_meta(os.path.join(V7B, 'GSE72680_sm.gz'))
        sm_g2a = {g_: a_ for g_, a_ in zip(gsm_sm, ages_sm)}
        ages = np.array([sm_g2a.get(sx2g.get(nm, ''), np.nan) for nm in names], np.float32)
        cols = [sx2g.get(nm, nm) for nm in names]
        # positional-assumption check
        pos_ages = ages_sm if len(names) == len(ages_sm) else None
        if pos_ages is not None:
            diff = np.abs(ages - pos_ages)
            order_match = [sx2g.get(nm) == gsm_sm[i] for i, nm in enumerate(names)]
            print(f'GSE72680 positional check: cols==sm-order {sum(order_match)}/{len(order_match)}; '
                  f'age mismatches={int((diff>0).sum())}, max|diff|={float(np.nanmax(diff))}', flush=True)
    elif gse == 'GSE40279':
        z = np.load(os.path.join(V7B, 'GSE40279_cohort.npz'), allow_pickle=True)
        X = z['X']; ages = z['ages']; cols = list(z['gsm']); cov = -1
    else:
        raise ValueError(gse)
    valid = np.isfinite(ages) & (ages >= 0)
    Xe = X[valid]; ye = ages[valid]
    best, arg, n995, same = sims(Xe, Xn, ye, y_npz)
    sim = {'best_r': best, 'argmax_idx': arg, 'argmax_key': np.array(keys)[arg],
           'argmax_age': y_npz[arg], 'n_over_0995': n995, 'any_same_age': same,
           'valid': valid}
    save(gse, X, ages, cols, sim)
    # verify current-rule reproduction vs saved filtered files
    cur = os.path.join(V7B, f'{gse}_X.npy')
    if os.path.exists(cur):
        keepm = best <= 0.995
        Xs = np.load(cur); print(f'{gse}: repro check n_eval={int(keepm.sum())} saved={Xs.shape[0]} '
                                 f'match={Xs.shape[0]==int(keepm.sum()) and np.allclose(Xs, Xe[keepm])}',
                                 flush=True)
    print(f'{gse} build {time.time()-t:.0f}s', flush=True)

if __name__ == '__main__':
    gses = sys.argv[1:] or ['GSE55763', 'GSE87571', 'GSE210254', 'GSE72680', 'GSE40279']
    ref = load_npz_ref()
    for g in gses:
        build(g, ref)
