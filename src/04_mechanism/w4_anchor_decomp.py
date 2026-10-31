"""Wave 4 (local CPU): anchor-inference decomposition + nearest-neighbour anchors.
Model: cp300dec (out_W3DEC). D(x,a) = 100*decoder([l_x,l_a,l_x-l_a]) in years.
Sets: 5 cohorts (cohorts_mi, current rule best_r<=0.995) + held-out
(rows=2549 val keys; anchor pool=2000 train_clean drawn default_rng(0)).
Outputs: w4_M_<set>.npy, w4_heldout_anchor_idx.npy, w4_decomp.csv,
w4_anchor_estimators.csv, w4_knn.csv, w4_summary.md, figs/w4_decomp.png.
GATE G1: E_dec/E_off mae_mean must match wave3_decoder_mi.json k{k}_decoder/offset
within 0.001 for every cohort and k.
Held-out anchors are drawn from the fixed 2000-pool with the wave-3 'val|k{k}'
seed string (wave-3 drew from all 8163 train_clean rows; pool restricted per
wave-4 spec). E_alpha on held-out uses alpha(a) from an auxiliary pool x pool
decoder matrix (w4_M_heldout_pool.npy) since pool rows have no row-effect in the
rectangular 2549x2000 matrix.
"""
import os, sys, json, zlib, platform
import numpy as np
DATA_DIR = os.environ.get('DATA_DIR', os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'data'))
V7B = os.path.join(DATA_DIR, 'v7b')   # working directory: pipeline inputs and outputs (see data/README.md)
MIP = os.path.dirname(V7B)
sys.path.insert(0, os.path.join(MIP, 'MAPLE')); sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), _d) for _d in ('04_mechanism',)]
import torch
import w3_decoder_eval as W

OUT = os.path.join(V7B, 'cohorts_mi')
FIGS = os.path.join(V7B, 'figs')
GSES = ['GSE55763', 'GSE87571', 'GSE210254', 'GSE72680', 'GSE40279']
FLAGS = {'GSE72680': 'not comparable (unnormalised betas)',
         'GSE40279': 'training-GSE overlap risk'}
KS = [5, 10, 20, 50]
NREP = 200
CKPT = os.path.join(V7B, 'out_W3DEC', 'run', 'cp300dec', 'seed0', 'best_cp300dec_seed0.pt')
EXPECTED_KEPT = {'GSE55763': 1271, 'GSE87571': 300, 'GSE210254': 263,
                 'GSE72680': 248, 'GSE40279': 517}

import random
random.seed(0); np.random.seed(0); torch.manual_seed(0)


def metr_mae(yt, yp):
    return float(np.abs(np.asarray(yt, float) - np.asarray(yp, float)).mean())


def pctl(rows):
    rows = np.asarray(rows, float)
    return float(rows.mean()), float(np.percentile(rows, 2.5)), float(np.percentile(rows, 97.5))


@torch.no_grad()
def dec_matrix(decoder, Lr, Lc, chunk_rows=64):
    """M[i,j] = 100*D(l_i, l_j); rows i over Lr, cols j over Lc. float32."""
    n, m = len(Lr), len(Lc)
    Mm = np.empty((n, m), dtype=np.float32)
    e2 = torch.from_numpy(np.ascontiguousarray(Lc, dtype=np.float32))
    for i0 in range(0, n, chunk_rows):
        b = Lr[i0:i0 + chunk_rows].astype(np.float32)
        e1 = torch.from_numpy(np.repeat(b, m, axis=0))
        e2t = e2.repeat(len(b), 1)
        out = decoder(torch.concat([e1, e2t, e1 - e2t], dim=1)).numpy().ravel()
        Mm[i0:i0 + chunk_rows] = out.reshape(len(b), m) * 100.0
    return Mm


def load_set(encoder, predictor, gse):
    """returns dict(L, f, y, keptpos_in_valid) for kept rows of a cohort."""
    z = dict(np.load(os.path.join(OUT, f'{gse}_preds.npz'), allow_pickle=True))
    sim = np.load(os.path.join(OUT, f'{gse}_sim.npz'), allow_pickle=True)
    kept = np.where(sim['best_r'] <= 0.995)[0]
    assert len(kept) == EXPECTED_KEPT[gse], (gse, len(kept))
    y = z['ages'].astype(np.float64)[kept]
    Xf = np.load(os.path.join(OUT, f'{gse}_Xf.npy'), mmap_mode='r')[sim['valid']]
    Xc = np.ascontiguousarray(Xf[kept].astype(np.float32))
    L = W.encode(encoder, Xc)
    f = W.predict(predictor, L)
    return {'L': L, 'f': f, 'y': y}


def load_heldout(encoder, predictor):
    keys = json.load(open(os.path.join(V7B, 'npz_keys.json')))
    ki = {k: i for i, k in enumerate(keys)}
    sp = json.load(open(os.path.join(V7B, 'splits.json')))
    y = np.load(os.path.join(V7B, 'npz_y.npy')).astype(np.float64)
    Xall = np.load(os.path.join(V7B, 'npz_X.npy'), mmap_mode='r')
    vidx = np.array([ki[k] for k in sp['val']])
    tcidx = np.array([ki[k] for k in sp['train_clean']])
    pos = np.random.default_rng(0).choice(len(tcidx), 2000, replace=False)
    aidx = tcidx[pos]                       # absolute npz-row indices of pool
    np.save(os.path.join(V7B, 'w4_heldout_anchor_idx.npy'), aidx)
    Xv = np.ascontiguousarray(Xall[vidx].astype(np.float32)); yv = y[vidx]
    Xp = np.ascontiguousarray(Xall[aidx].astype(np.float32)); yp = y[aidx]
    Lv = W.encode(encoder, Xv); Lp = W.encode(encoder, Xp)
    fv = W.predict(predictor, Lv); fp = W.predict(predictor, Lp)
    return {'L': Lv, 'f': fv, 'y': yv, 'Lp': Lp, 'fp': fp, 'yp': yp, 'aidx': aidx}


def decomp(Mm):
    """double centring; returns m, alpha(rows), beta(cols), R, shares."""
    m = float(Mm.mean())
    alpha = Mm.mean(axis=1) - m
    beta = Mm.mean(axis=0) - m
    R = Mm - m - alpha[:, None] - beta[None, :]
    vM = float(Mm.var()); va, vb, vr = float(alpha.var()), float(beta.var()), float(R.var())
    return {'m': m, 'alpha': alpha, 'beta': beta, 'R': R, 'var_M': vM,
            'share_row': va / vM, 'share_col': vb / vM, 'share_int': vr / vM}


def corr(a, b):
    if np.std(a) == 0 or np.std(b) == 0:
        return float('nan')
    return float(np.corrcoef(a, b)[0, 1])


def anchor_estimators(name, Mm, d, y, f, seed_tag,
                      y_cols=None, f_cols=None, alpha_anchor=None):
    """4.3/4.4: draws k anchors from the ANCHOR side (cols), eval on rows.
    Cohorts: rows=cols=kept -> targets = rows minus anchors (positions);
      y/f are kept-aligned and serve both sides.
    Held-out: rows=val, cols=pool -> all rows are targets; anchors take
      y_cols/f_cols (pool-aligned). alpha_anchor = pool row-effects from the
      auxiliary pool x pool matrix."""
    if y_cols is None: y_cols = y
    if f_cols is None: f_cols = f
    nR, nC = Mm.shape
    rng_seed = lambda k: np.random.default_rng(zlib.crc32(f'{seed_tag}|k{k}'.encode()) & 0x7fffffff)
    rows = []
    Ms = (Mm - Mm.T) / 2.0 if nR == nC else None        # 4.4 cohorts only
    for k in KS:
        rng = rng_seed(k)
        est = {e: [] for e in ('E_dec', 'E_add', 'E_alpha', 'E_off', 'E_dec_antisym')}
        eint_all, eint_abs = [], []
        for rep in range(NREP):
            a = rng.choice(nC, size=k, replace=False)
            if nR == nC:
                tidx = np.setdiff1d(np.arange(nR), a, assume_unique=False)
            else:
                tidx = np.arange(nR)
            ya = y_cols[a]
            E_dec = (Mm[np.ix_(tidx, a)] + ya[None, :]).mean(axis=1)
            E_add = d['alpha'][tidx] + d['m'] + (ya + d['beta'][a][None, :]).mean(axis=1)
            E_int = E_dec - E_add                       # = mean_a R[x,a]
            aa = d['alpha'] if nR == nC else alpha_anchor
            E_alpha = d['alpha'][tidx] + (ya - aa[a][None, :]).mean(axis=1)
            E_off = f[tidx] + (ya - f_cols[a][None, :]).mean(axis=1)
            for nm, pr in (('E_dec', E_dec), ('E_add', E_add),
                           ('E_alpha', E_alpha), ('E_off', E_off)):
                est[nm].append(metr_mae(y[tidx], pr))
            if Ms is not None:
                E_ds = (Ms[np.ix_(tidx, a)] + ya[None, :]).mean(axis=1)
                est['E_dec_antisym'].append(metr_mae(y[tidx], E_ds))
            eint_all.append(E_int); eint_abs.append(np.abs(E_int).mean())
        for nm, vals in est.items():
            if not vals:
                continue
            mn, lo, hi = pctl(vals)
            rows.append({'set': name, 'k': k, 'estimator': nm,
                         'mae_mean': mn, 'mae_p2.5': lo, 'mae_p97.5': hi,
                         'n_eval': int(len(tidx))})
        ei = np.concatenate(eint_all)
        mn, lo, hi = pctl(eint_abs)
        rows.append({'set': name, 'k': k, 'estimator': 'E_int',
                     'mae_mean': float('nan'), 'mae_p2.5': float('nan'), 'mae_p97.5': float('nan'),
                     'n_eval': int(len(tidx)),
                     'mean_abs_Eint': float(np.abs(ei).mean()), 'sd_Eint': float(ei.std(ddof=1)),
                     'mean_abs_Eint_rep_mean': mn, 'mean_abs_Eint_p2.5': lo, 'mean_abs_Eint_p97.5': hi})
    return rows


def knn_section(name, Mm, d, y, f, L):
    """4.5 cohorts only. Pools P in {50,200}, 200 reps seeds 0..199."""
    n = len(y)
    rows = []
    for P in (50, 200):
        for rep in range(NREP):
            rng = np.random.default_rng(rep)
            pool = rng.choice(n, size=P, replace=False)
            ev = np.setdiff1d(np.arange(n), pool, assume_unique=False)
            Lp, Le = L[pool], L[ev]
            # distances eval x pool
            mu, sd = Lp.mean(axis=0), Lp.std(axis=0)
            sd[sd == 0] = 1.0
            ze, zp = (Le - mu) / sd, (Lp - mu) / sd
            d_euc = np.sqrt(((ze[:, None, :] - zp[None, :, :]) ** 2).sum(axis=2))
            ce = Le / np.linalg.norm(Le, axis=1, keepdims=True)
            cp = Lp / np.linalg.norm(Lp, axis=1, keepdims=True)
            d_cos = 1.0 - ce @ cp.T
            off = float((y[pool] - f[pool]).mean())
            mae_pool_off = metr_mae(y[ev], f[ev] + off)
            rows.append({'set': name, 'P': P, 'k': 0, 'dist': '-', 'estimator': 'pool_off',
                         'rep': rep, 'mae': mae_pool_off, 'n_eval': int(len(ev))})
            rng_r = np.random.default_rng(rep + 1000)
            for dn, dm in (('euclid_z', d_euc), ('cosine', d_cos)):
                order = np.argsort(dm, axis=1)
                for k in (5, 10, 20):
                    nn = order[:, :k]                     # positions within pool
                    a = pool[nn]                          # kept-array indices
                    kNN_dec = (y[a] + Mm[ev[:, None], a]).mean(axis=1)
                    kNN_add = d['alpha'][ev] + d['m'] + (y[a] + d['beta'][a]).mean(axis=1)
                    kNN_lab = y[a].mean(axis=1)
                    ra = pool[rng_r.choice(P, size=k, replace=False)]
                    rand_dec = (y[ra] + Mm[ev[:, None], ra]).mean(axis=1)
                    for nm, pr in (('kNN_dec', kNN_dec), ('kNN_add', kNN_add),
                                   ('kNN_label', kNN_lab), ('rand_dec', rand_dec)):
                        rows.append({'set': name, 'P': P, 'k': k, 'dist': dn, 'estimator': nm,
                                     'rep': rep, 'mae': metr_mae(y[ev], pr), 'n_eval': int(len(ev))})
    return rows


def main():
    import pandas as pd
    os.makedirs(FIGS, exist_ok=True)
    print('env', {'python': platform.python_version(), 'numpy': np.__version__,
                  'torch': torch.__version__}, flush=True)
    encoder, decoder, predictor = W.load_triplet(CKPT)
    sets = {}
    for gse in GSES:
        sets[gse] = load_set(encoder, predictor, gse)
        print('loaded', gse, len(sets[gse]['y']), flush=True)
    ho = load_heldout(encoder, predictor)
    print('held-out val', len(ho['y']), 'pool', len(ho['yp']), flush=True)

    # ---- 4.1 matrices ----
    Ms = {}
    for gse in GSES:
        Mm = dec_matrix(decoder, sets[gse]['L'], sets[gse]['L'])
        np.save(os.path.join(V7B, f'w4_M_{gse}.npy'), Mm)
        Ms[gse] = Mm
        print('M', gse, Mm.shape, flush=True)
    Mh = dec_matrix(decoder, ho['L'], ho['Lp'])
    np.save(os.path.join(V7B, 'w4_M_heldout.npy'), Mh)
    Mp = dec_matrix(decoder, ho['Lp'], ho['Lp'])
    np.save(os.path.join(V7B, 'w4_M_heldout_pool.npy'), Mp)
    Ms['heldout'] = Mh
    print('M heldout', Mh.shape, 'pool', Mp.shape, flush=True)

    # ---- 4.2 decomposition ----
    dec_rows = []
    dd = {}
    for name in GSES:
        Mm = Ms[name].astype(np.float64)
        d = decomp(Mm); dd[name] = d
        s = d['share_row'] + d['share_col'] + d['share_int']
        assert abs(s - 1.0) < 1e-6, (name, s)
        s_ = sets[name]
        dec_rows.append({'set': name, 'n_rows': Mm.shape[0], 'n_cols': Mm.shape[1],
                         'var_M': d['var_M'], 'share_row': d['share_row'],
                         'share_col': d['share_col'], 'share_int': d['share_int'],
                         'corr_alpha_negbeta': corr(d['alpha'], -d['beta']),
                         'corr_alpha_f': corr(d['alpha'], s_['f']),
                         'corr_alpha_age': corr(d['alpha'], s_['y'])})
        print('decomp', name, {k: round(v, 4) for k, v in dec_rows[-1].items() if isinstance(v, float)}, flush=True)
    Mm = Mh.astype(np.float64)
    d = decomp(Mm); dd['heldout'] = d
    dp = decomp(Mp.astype(np.float64))
    dec_rows.append({'set': 'heldout', 'n_rows': Mm.shape[0], 'n_cols': Mm.shape[1],
                     'var_M': d['var_M'], 'share_row': d['share_row'],
                     'share_col': d['share_col'], 'share_int': d['share_int'],
                     'corr_alpha_negbeta': float('nan'),
                     'corr_alpha_f': corr(d['alpha'], ho['f']),
                     'corr_alpha_age': corr(d['alpha'], ho['y'])})
    pd.DataFrame(dec_rows).to_csv(os.path.join(V7B, 'w4_decomp.csv'), index=False)
    print('w4_decomp.csv', flush=True)

    # ---- 4.3 + 4.4 anchor estimators ----
    arows = []
    for gse in GSES:
        arows += anchor_estimators(gse, Ms[gse].astype(np.float64), dd[gse],
                                   sets[gse]['y'], sets[gse]['f'], gse)
        print('anchors', gse, flush=True)
    arows += anchor_estimators('heldout', Mh.astype(np.float64), dd['heldout'],
                               ho['y'], ho['f'], 'val',
                               y_cols=ho['yp'], f_cols=ho['fp'],
                               alpha_anchor=dp['alpha'])
    pd.DataFrame(arows).to_csv(os.path.join(V7B, 'w4_anchor_estimators.csv'), index=False)
    print('w4_anchor_estimators.csv', flush=True)

    # ---- GATE G1 ----
    ref = json.load(open(os.path.join(V7B, 'wave3_decoder_mi.json')))
    g1 = []
    ok = True
    adf = pd.DataFrame(arows)
    for gse in GSES:
        for k in KS:
            for est, refkey in (('E_dec', f'k{k}_decoder'), ('E_off', f'k{k}_offset')):
                got = float(adf[(adf.set == gse) & (adf.k == k) & (adf.estimator == est)]['mae_mean'].iloc[0])
                want = ref[gse]['cp300dec'][refkey]['mae_mean']
                g1.append({'set': gse, 'k': k, 'estimator': est, 'w4': got, 'w3': want,
                           'abs_diff': abs(got - want), 'pass': abs(got - want) <= 0.001})
                ok &= abs(got - want) <= 0.001
    g1df = pd.DataFrame(g1)
    g1df.to_csv(os.path.join(V7B, 'w4_g1_check.csv'), index=False)
    print('G1', 'PASS' if ok else 'FAIL', flush=True)
    print(g1df.to_string(index=False), flush=True)
    if not ok:
        print('G1 FAILED -- stopping wave 4 downstream sections', flush=True)
        json.dump({'gate': 'G1', 'pass': False}, open(os.path.join(V7B, 'w4_gate.json'), 'w'))
        sys.exit(2)
    json.dump({'gate': 'G1', 'pass': True}, open(os.path.join(V7B, 'w4_gate.json'), 'w'))

    # ---- 4.5 kNN ----
    krows = []
    for gse in GSES:
        krows += knn_section(gse, Ms[gse].astype(np.float64), dd[gse],
                             sets[gse]['y'], sets[gse]['f'], sets[gse]['L'])
        print('knn', gse, flush=True)
    kdf = pd.DataFrame(krows)
    kag = (kdf.groupby(['set', 'P', 'k', 'dist', 'estimator'], dropna=False)
             .agg(**{'mae_mean': ('mae', 'mean'),
                     'mae_p2.5': ('mae', lambda x: np.percentile(x, 2.5)),
                     'mae_p97.5': ('mae', lambda x: np.percentile(x, 97.5)),
                     'n_eval': ('n_eval', 'first')})
             .reset_index())
    kag.to_csv(os.path.join(V7B, 'w4_knn.csv'), index=False)
    print('w4_knn.csv', flush=True)

    # ---- 4.6 summary + figure ----
    write_summary(pd.DataFrame(dec_rows), adf, kag, g1df)
    make_fig(adf, pd.DataFrame(dec_rows))
    print('DONE', flush=True)


def md_table(df):
    df = df.copy()
    cols = list(df.columns)
    rows = [[str(c) for c in cols]] + [[('' if v != v else f'{v}') for v in r]
                                     for r in df.itertuples(index=False)]
    w = [max(len(r[i]) for r in rows) for i in range(len(cols))]
    fmt = lambda r: '| ' + ' | '.join(str(r[i]).ljust(w[i]) for i in range(len(cols))) + ' |'
    return '\n'.join([fmt(rows[0]), '|' + '|'.join('-' * (x + 2) for x in w) + '|'] +
                     [fmt(r) for r in rows[1:]])


def write_summary(dec, adf, kag, g1df):
    L = []
    L.append('# Wave 4 summary (tables only)')
    L.append('Model: cp300dec (out_W3DEC). Sources: w4_decomp.csv, w4_anchor_estimators.csv, '
             'w4_knn.csv, w4_M_<set>.npy, wave3_decoder_mi.json (G1 ref).')
    L.append('Flags: GSE72680 = not comparable (unnormalised betas); '
             'GSE40279 = training-GSE overlap risk.')
    L.append('alpha/beta use all cohort inputs without labels (transductive, label-free).')
    L.append('')
    L.append('## 4.2 double centring (w4_decomp.csv)')
    L.append(md_table(dec.round(4)))
    L.append('')
    L.append('## 4.3/4.4 anchor estimators (w4_anchor_estimators.csv)')
    L.append(md_table(adf.round(4)))
    L.append('')
    L.append('## G1 check (w4_g1_check.csv)')
    L.append(md_table(g1df.round(4)))
    L.append('')
    L.append('## 4.5 nearest-neighbour anchors (w4_knn.csv)')
    L.append(md_table(kag.round(4)))
    open(os.path.join(V7B, 'w4_summary.md'), 'w').write('\n'.join(L))


def make_fig(adf, dec):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    ests = ['E_off', 'E_dec', 'E_add', 'E_alpha']
    x = np.arange(len(GSES)); w = 0.2
    for i, e in enumerate(ests):
        vals = []
        for g in GSES:
            r = adf[(adf.set == g) & (adf.k == 50) & (adf.estimator == e)]
            vals.append(float(r['mae_mean'].iloc[0]) if len(r) else np.nan)
        axes[0].bar(x + (i - 1.5) * w, vals, w, label=e)
    axes[0].set_xticks(x); axes[0].set_xticklabels(GSES, rotation=20, fontsize=8)
    axes[0].set_ylabel('MAE (years)'); axes[0].set_title('anchor estimators at k=50')
    axes[0].legend(fontsize=8)
    names = GSES + ['heldout']
    axes[1].bar(np.arange(len(names)), dec['share_int'].values, 0.6)
    axes[1].set_xticks(np.arange(len(names))); axes[1].set_xticklabels(names, rotation=20, fontsize=8)
    axes[1].set_ylabel('share_int'); axes[1].set_title('interaction variance share')
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, 'w4_decomp.png'), dpi=160)
    print('fig -> figs/w4_decomp.png', flush=True)


if __name__ == '__main__':
    main()
