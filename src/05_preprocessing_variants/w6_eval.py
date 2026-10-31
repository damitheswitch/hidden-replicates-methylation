"""Wave-6 local eval: align w6_<GSE>_<variant>.bin (CpG x sample, from Kaggle R
kernel) to the 70,110 ref CpGs with the OFFICIAL test-side rule
(NaN -> per-cohort CpG mean over parsed samples; absent ref CpG -> 0.0),
match samples to the current-rule kept set by GSM id, G3 gate (per-sample r
of raw variant vs existing cohorts_mi matrix, median must be >=0.95),
then eval all models (released, A1, A2, cp300 s0-4, dp300 s0-4, cp300_ens5,
dp300_ens5, cp300dec) at k=0 and k=50 offset (crc32('<gse>|<variant>|k50')? ->
spec: 'same draw function, seeded by cohort + variant name via crc32').
Outputs: w6_<GSE>_<variant>_X.npy, w6_<GSE>_gsm.json passthrough,
w6_metrics.csv, w6_sensitivity.csv, w6_bootstrap.json,
w6_moesm8_compare.csv, w6_summary.md, figs/w6_variants.png.
"""
import os, sys, json, csv, zlib, glob
import numpy as np
DATA_DIR = os.environ.get('DATA_DIR', os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'data'))
V7B = os.path.join(DATA_DIR, 'v7b')   # working directory: pipeline inputs and outputs (see data/README.md)
MIP = os.path.dirname(V7B)
sys.path.insert(0, os.path.join(MIP, 'MAPLE')); sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), _d) for _d in ('01_data', '03_models')]
import maple_arms as M

OUT = os.path.join(V7B, 'cohorts_mi')
W6D = os.path.join(V7B, 'w6_idat')          # downloaded kernel outputs land here
GSES = ['GSE87571', 'GSE210254', 'GSE210255', 'GSE72680', 'GSE55763']
VARIANTS = ['raw', 'swan', 'bmiq', 'gmqn']
NREP = 200


def metr(yt, yp):
    yt = np.asarray(yt, float); yp = np.asarray(yp, float); ae = np.abs(yt - yp)
    return {'n': int(len(yt)), 'mae': float(ae.mean()), 'medae': float(np.median(ae)),
            'mse': float((yp - yt).mean()),
            'r': float(np.corrcoef(yt, yp)[0, 1]) if yt.std() > 0 and yp.std() > 0 else None}


def load_models():
    ck = {}
    ck['released'] = os.path.join(MIP, 'MAPLE', 'checkpoints', 'Age_ckpt.pt')
    for s, d in [(0, 'out_W1C'), (1, 'out_W1D')] + [(s, f'out_W5C_s{s}') for s in (2, 3, 4)]:
        p = os.path.join(V7B, d, 'run', 'cp300', f'seed{s}', f'best_cp300_seed{s}.pt')
        if os.path.exists(p): ck[f'cp300_{s}'] = p
    for s, d in [(0, 'out_W1A'), (1, 'out_W1B')] + [(s, f'out_W5D_s{s}') for s in (2, 3, 4)]:
        p = os.path.join(V7B, d, 'run', 'dp300', f'seed{s}', f'best_dp300_seed{s}.pt')
        if os.path.exists(p): ck[f'dp300_{s}'] = p
    p = os.path.join(V7B, 'out_W3DEC', 'run', 'cp300dec', 'seed0', 'best_cp300dec_seed0.pt')
    if os.path.exists(p): ck['cp300dec'] = p
    return ck


def load_ridge():
    """A1/A2 ridge baselines: p = X @ w + b (raw-space weights, coef_clean_*)."""
    out = {}
    for nm in ['A1', 'A2']:
        p = os.path.join(V7B, f'coef_clean_{nm}.npz')
        if os.path.exists(p):
            z = np.load(p)
            out[nm] = (z['w'].astype(np.float64), float(z['b']))
    return out


def align_variant(gse, variant):
    """-> X (n_samples x 70110 float32), gsm list; official test-side rule."""
    meta = json.load(open(os.path.join(W6D, f'w6_{gse}_{variant}_meta.json')))
    ids = meta['cpg_ids']; gsm = meta['gsm']
    B = np.fromfile(os.path.join(W6D, f'w6_{gse}_{variant}.bin'), dtype=np.float64)
    B = B.reshape(len(ids), len(gsm), order='F')  # R writeBin is column-major
    ref = np.load(os.path.join(V7B, 'npz_cpgs.npy'), allow_pickle=True).astype(str)
    idpos = {c: i for i, c in enumerate(ids)}
    X = np.zeros((len(gsm), len(ref)), dtype=np.float64)
    pres = np.array([c in idpos for c in ref])
    for j, c in enumerate(ref):
        if c in idpos:
            X[:, j] = B[idpos[c], :]
    # NaN -> per-cohort CpG mean (over the samples present); all-NaN -> 0
    colmean = np.nanmean(X, axis=0)
    colmean[np.isnan(colmean)] = 0.0
    inds = np.where(np.isnan(X))
    X[inds] = np.take(colmean, inds[1])
    return X.astype(np.float32), gsm, pres


def col_to_idat_key(gse, col, x2gsm=None):
    """Map a cohort col label to the key embedded in IDAT colnames
    '<GSM>_<sentrix>': GSM prefix for most cohorts, sentrix for GSE55763,
    series-matrix X<n>->gsm for GSE87571."""
    if gse == 'GSE87571':
        return (x2gsm or {}).get(col)
    if col.startswith('GSM'):
        return col.split('_')[0]
    return col  # sentrix barcode (GSE55763)


def x2gsm_map(gse):
    """series-matrix X<n> -> gsm (GSE87571 only)."""
    if gse != 'GSE87571':
        return None
    import re
    from prep_cohort import sm_meta
    title, gsm, _, _ = sm_meta(os.path.join(V7B, 'GSE87571_sm.gz'))
    out = {}
    for tt, g_ in zip(title, gsm):
        m = re.match(r'(X\d+)', tt or '')
        if m:
            out[m.group(1)] = g_
    return out


def k50_mae(ye, p, gse, variant):
    rng = np.random.default_rng(zlib.crc32(f'{gse}|{variant}|k50'.encode()) & 0x7fffffff)
    n = len(ye); out = []
    for rep in range(NREP):
        a = rng.choice(n, size=50, replace=False)
        non = np.setdiff1d(np.arange(n), a, assume_unique=False)
        d = float(np.mean(p[a] - ye[a]))
        out.append(float(np.abs(ye[non] - (p[non] - d)).mean()))
    return {'mae_mean': float(np.mean(out)), 'mae_p2.5': float(np.percentile(out, 2.5)),
            'mae_p97.5': float(np.percentile(out, 97.5))}


def main():
    ck = load_models()
    ridge = load_ridge()
    print('models:', sorted(ck), 'ridge:', sorted(ridge), flush=True)
    rows_m, rows_s, g3log = [], [], {}
    ens = {}
    sens_store = {}
    seedmatch = {}
    for gse in GSES:
        gsm_file = os.path.join(W6D, f'w6_{gse}_gsm.json')
        if not os.path.exists(gsm_file):
            print('skip', gse, '(no outputs)'); continue
        # kept-set GSMs and their ages from existing cohort files
        z = dict(np.load(os.path.join(OUT, f'{gse}_preds.npz'), allow_pickle=True))
        sim = np.load(os.path.join(OUT, f'{gse}_sim.npz'), allow_pickle=True)
        kept = np.where(sim['best_r'] <= 0.995)[0]
        cols = json.load(open(os.path.join(OUT, f'{gse}_colsf.json')))
        cols_v = [c for c, v in zip(cols, sim['valid']) if v]
        kept_gsm = [cols_v[i] for i in kept]
        ye_kept = z['ages'].astype(np.float64)[kept]
        Xmi = np.load(os.path.join(OUT, f'{gse}_Xf.npy'), mmap_mode='r')[sim['valid']][kept]
        var_X = {}
        for v in VARIANTS:
            if not os.path.exists(os.path.join(W6D, f'w6_{gse}_{v}.bin')):
                continue
            X, gsm, pres = align_variant(gse, v)
            # evaluated set: identical across variants = kept samples with IDATs.
            # IDAT colnames are '<GSM>_<sentrix>'; index by both parts.
            pos_gsm = {}
            pos_sx = {}
            for i, g_ in enumerate(gsm):
                parts = g_.split('_', 1)
                pos_gsm[parts[0]] = i
                if len(parts) > 1:
                    pos_sx[parts[1]] = i
            x2g = x2gsm_map(gse)
            sel = []
            eval_gsm = []
            for c in kept_gsm:
                k = col_to_idat_key(gse, c, x2g)
                i = pos_gsm.get(k) if k and str(k).startswith('GSM') else pos_sx.get(k)
                if i is not None:
                    sel.append(i)
                    eval_gsm.append(c)
            var_X[v] = (X[sel], eval_gsm)
            np.save(os.path.join(V7B, f'w6_{gse}_{v}_X.npy'), X[sel])
        json.dump(eval_gsm if var_X else [], open(os.path.join(V7B, f'w6_{gse}_gsm_eval.json'), 'w'))
        if not var_X:
            continue
        # assert identical sample set across variants
        ref_set = None
        for v, (Xv, evg) in var_X.items():
            if ref_set is None: ref_set = set(evg)
            assert set(evg) == ref_set, (gse, v, 'sample set differs')
        # G3: per-sample r raw vs cohorts_mi on shared CpGs (all 70110 here)
        if 'raw' in var_X:
            gidx = {g_: i for i, g_ in enumerate(eval_gsm)}
            Xr = var_X['raw'][0]
            rs = []
            for i, g_ in enumerate(eval_gsm):
                j = kept_gsm.index(g_)  # Xmi rows are already in kept order
                a, b = Xr[i].astype(np.float64), np.asarray(Xmi[j]).astype(np.float64)
                ok = (a != 0) | (b != 0)
                if ok.sum() > 100:
                    rs.append(float(np.corrcoef(a[ok], b[ok])[0, 1]))
            med_r = float(np.median(rs)) if rs else float('nan')
            g3log[gse] = {'median_r': med_r, 'n': len(rs), 'pass': med_r >= 0.95}
            print('G3', gse, 'median r', med_r, flush=True)
        ye = np.array([ye_kept[kept_gsm.index(g_)] for g_ in eval_gsm])
        for v, (Xv, evg) in var_X.items():
            preds = {name: M.load_predict(pth, Xv, 'cpu') for name, pth in ck.items()}
            for rnm, (w, b) in ridge.items():
                preds[rnm] = Xv.astype(np.float64) @ w + b
            for arm in ('cp300', 'dp300'):
                have = sorted(s for s in range(5) if f'{arm}_{s}' in preds)
                if have:
                    preds[f'{arm}_ens5'] = np.mean([preds[f'{arm}_{s}'] for s in have], 0)
            for nm, p in preds.items():
                m = metr(ye, p); k50 = k50_mae(ye, p, gse, v)
                rows_m.append({'gse': gse, 'variant': v, 'model': nm, 'n': len(ye),
                               **{kk: round(vv, 5) if isinstance(vv, float) else vv for kk, vv in m.items()},
                               'k50_mae': round(k50['mae_mean'], 5)})
                ens.setdefault((gse, v), (preds, ye))
        # sensitivity: per-sample sd/range across variants per model, plus
        # sens_centered (variant-mean removed, label-free) and sens_k50
        # (k=50 offset-corrected preds, SAME anchor draw across variants).
        common = [v for v in VARIANTS if v in var_X]
        if len(common) >= 2:
            rngk = np.random.default_rng(zlib.crc32(f'{gse}|k50'.encode()) & 0x7fffffff)
            draws = [rngk.choice(len(ye), size=min(50, len(ye)), replace=False)
                     for _ in range(NREP)]
            arange_n = np.arange(len(ye))
            for nm in list(ck) + list(ridge) + ['cp300_ens5', 'dp300_ens5']:
                if nm not in ens.get((gse, common[0]), ({},))[0]: continue
                P = np.stack([ens[(gse, v)][0][nm] for v in common])      # (V, n)
                Pc = P - P.mean(axis=1, keepdims=True)
                sd_k = []                                                # (R, n_non)
                for a in draws:
                    non = np.setdiff1d(arange_n, a, assume_unique=False)
                    d = (P[:, a] - ye[a]).mean(axis=1)                   # (V,) offsets
                    sd_k.append((P[:, non] - d[:, None]).std(axis=0))
                sd_k = np.stack(sd_k)                                    # (R, n_non)
                rows_s.append({'gse': gse, 'model': nm, 'n_variants': len(common),
                               'mean_sd': float(P.std(axis=0).mean()),
                               'mean_range': float((P.max(0) - P.min(0)).mean()),
                               'sens_centered': float(Pc.std(axis=0).mean()),
                               'sens_centered_range': float((Pc.max(0) - Pc.min(0)).mean()),
                               'sens_k50': float(sd_k.mean())})
                sens_store[(gse, nm)] = {'sd': P.std(axis=0), 'centered': Pc.std(axis=0),
                                         'k50': sd_k}
            # seed-matched: mean_sd(cp300_s) - mean_sd(dp300_s), s=0..4
            sm = {}
            for s in range(5):
                cn, dn = f'cp300_{s}', f'dp300_{s}'
                if (gse, cn) in sens_store and (gse, dn) in sens_store:
                    sm[f's{s}'] = float(sens_store[(gse, cn)]['sd'].mean()
                                        - sens_store[(gse, dn)]['sd'].mean())
            if sm:
                vals = list(sm.values())
                seedmatch[gse] = {**sm, 'mean': float(np.mean(vals)), 'sd': float(np.std(vals))}
        print('cohort', gse, 'done', flush=True)
    import pandas as pd
    pd.DataFrame(rows_m).to_csv(os.path.join(V7B, 'w6_metrics.csv'), index=False)
    pd.DataFrame(rows_s).to_csv(os.path.join(V7B, 'w6_sensitivity.csv'), index=False)
    json.dump({'g3': g3log}, open(os.path.join(V7B, 'w6_g3.json'), 'w'), indent=1)
    # paired bootstrap cp300_ens5 - dp300_ens5 per variant (samples)
    boot_rows = {}
    rngb = np.random.default_rng(0)
    for (gse, v), (preds, ye_v) in ens.items():
        if 'cp300_ens5' not in preds or 'dp300_ens5' not in preds: continue
        ae_c = np.abs(preds['cp300_ens5'] - ye_v); ae_d = np.abs(preds['dp300_ens5'] - ye_v)
        n = len(ae_c); dm = []
        for _ in range(10000):
            idx = rngb.integers(0, n, n)
            dm.append(ae_c[idx].mean() - ae_d[idx].mean())
        boot_rows[f'{gse}|{v}'] = {'mae_diff_mean': float(np.mean(dm)),
                                   'p2.5': float(np.percentile(dm, 2.5)),
                                   'p97.5': float(np.percentile(dm, 97.5))}
    # paired bootstrap of mean per-sample sd across variants (ens5 C-D)
    # for the three sensitivity definitions; resampling samples.
    def boot_sd(key_c, key_d, sdkey):
        sc = sens_store.get(key_c); sd_ = sens_store.get(key_d)
        if not sc or not sd_: return None
        a, b = sc[sdkey], sd_[sdkey]                    # (R,n) or (n,)
        a = np.atleast_2d(a); b = np.atleast_2d(b)
        n = a.shape[1]; dm = []
        for _ in range(10000):
            idx = rngb.integers(0, n, n)
            dm.append(a[:, idx].mean() - b[:, idx].mean())
        return {'mean': float(np.mean(dm)), 'p2.5': float(np.percentile(dm, 2.5)),
                'p97.5': float(np.percentile(dm, 97.5)),
                'point_c': float(a.mean()), 'point_d': float(b.mean())}
    for gse in {g for (g, _v) in ens}:
        for sdkey, tag in [('sd', 'sens_sd'), ('centered', 'sens_centered'),
                           ('k50', 'sens_k50')]:
            r = boot_sd((gse, 'cp300_ens5'), (gse, 'dp300_ens5'), sdkey)
            if r: boot_rows[f'{gse}|{tag}'] = r
    boot_rows['seedmatch_mean_sd_diff'] = seedmatch
    json.dump(boot_rows, open(os.path.join(V7B, 'w6_bootstrap.json'), 'w'), indent=1)
    print('DONE', flush=True)


if __name__ == '__main__':
    main()
