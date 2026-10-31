"""Addendum B2: Wave-8 completion — local CPU inference only, no training.

Families: mixA_0p2, noise_0p01, wd_1e-4 x seeds 0-2
  (s0 = stage-1 kernel_out_w78v4, s1/s2 = stage-2 kernel_out_w78s2)
Also stage-1-only arms for the held-out table: mixA_0p4, noise_0p03,
wd_1e-5 (seed 0).
References: dp300 s0-2 (kernel_out_w78), cp300 s0-2 (kernel_out_w78v3).

(a) stage-1 mixA held-out metrics from preds_val CSVs (ckpts not needed).
(b) wd_1e-4 vs dp300 max |pred diff| on held-out, seed-matched 0-2.
(c) held-out MAE/MedAE/MSE for the 9 family models + ens3
    (s0+s1+s2) and refs cp300_ens3/dp300_ens3; 5-cohort k0/k50 with the
    same anchor draws as wave 5.3 (crc32 '<gse>|k50', NREP=200).
(d) paired dup-group bootstrap (10k, seed 0): family_ens3 - dp300_ens3
    and family_ens3 - cp300_ens3 on held-out.
(e) per-variant metrics + sens_sd/sens_centered/sens_k50 for the 9
    models and 3 family ens3 on every w6 variant cohort available, plus
    the w6-rule bootstrap for each family ens3 - dp300_ens3.

Outputs: w8_metrics_B.json, w8_sens_B.csv, w8_bootstrap_B.json.
"""
import os, sys, json, csv, zlib, collections
import numpy as np
DATA_DIR = os.environ.get('DATA_DIR', os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'data'))
V7B = os.path.join(DATA_DIR, 'v7b')   # working directory: pipeline inputs and outputs (see data/README.md)
MIP = os.path.dirname(V7B)
sys.path.insert(0, os.path.join(MIP, 'MAPLE')); sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), _d) for _d in ('03_models', '05_preprocessing_variants')]
import maple_arms as M
from w5_eval import metr, boot, k50_mae as k50_cohort, OUT, GSES
from w6_eval import align_variant, col_to_idat_key, x2gsm_map, VARIANTS, W6D

FAMS = ['mixA_0p2', 'noise_0p01', 'wd_1e-4']
S1_ONLY = ['mixA_0p4', 'noise_0p03', 'wd_1e-5']   # stage-1 seed0 only
REFS = {'dp300': 'kernel_out_w78', 'cp300': 'kernel_out_w78v3'}
NREP = 200


def ckpt_map():
    m = {}
    for fam in FAMS + S1_ONLY:
        for part in ('part0', 'part1'):
            p = os.path.join(V7B, 'kernel_out_w78v4', part, 'run', fam, 'seed0',
                             f'best_{fam}_seed0.pt')
            if os.path.exists(p):
                m[f'{fam}_0'] = p
    for fam in FAMS:
        for s in (1, 2):
            for part in ('part0', 'part1'):
                p = os.path.join(V7B, 'kernel_out_w78s2', part, 'run', fam, f'seed{s}',
                                 f'best_{fam}_seed{s}.pt')
                if os.path.exists(p):
                    m[f'{fam}_{s}'] = p
    for arm, root in REFS.items():
        for s in (0, 1, 2):
            for part in ('part0', 'part1'):
                p = os.path.join(V7B, root, part, 'run', arm, f'seed{s}',
                                 f'best_{arm}_seed{s}.pt')
                if os.path.exists(p):
                    m[f'{arm}_{s}'] = p
    return m


def load_val_preds(arm, s, root):
    p = os.path.join(V7B, root, f'preds_val_{arm}_{s}.csv')
    rows = list(csv.DictReader(open(p)))
    return np.array([float(r['pred_age']) for r in rows])


def ens3(pred, fam):
    return np.mean([pred[f'{fam}_{s}'] for s in (0, 1, 2)], axis=0)


def variant_eval_set(gse):
    """Replicates w6_eval alignment -> (eval_gsm, ye, {variant: X})."""
    z = dict(np.load(os.path.join(OUT, f'{gse}_preds.npz'), allow_pickle=True))
    sim = np.load(os.path.join(OUT, f'{gse}_sim.npz'), allow_pickle=True)
    kept = np.where(sim['best_r'] <= 0.995)[0]
    cols = json.load(open(os.path.join(OUT, f'{gse}_colsf.json')))
    cols_v = [c for c, v in zip(cols, sim['valid']) if v]
    kept_gsm = [cols_v[i] for i in kept]
    ye_kept = z['ages'].astype(np.float64)[kept]
    var_X, eval_gsm = {}, None
    for v in VARIANTS:
        if not os.path.exists(os.path.join(W6D, f'w6_{gse}_{v}.bin')):
            continue
        X, gsm, pres = align_variant(gse, v)
        pos_gsm, pos_sx = {}, {}
        for i, g_ in enumerate(gsm):
            parts = g_.split('_', 1)
            pos_gsm[parts[0]] = i
            if len(parts) > 1:
                pos_sx[parts[1]] = i
        x2g = x2gsm_map(gse)
        sel, evg = [], []
        for c in kept_gsm:
            k = col_to_idat_key(gse, c, x2g)
            i = pos_gsm.get(k) if k and str(k).startswith('GSM') else pos_sx.get(k)
            if i is not None:
                sel.append(i); evg.append(c)
        var_X[v] = X[sel]
        eval_gsm = evg if eval_gsm is None else eval_gsm
    ye = np.array([ye_kept[kept_gsm.index(g_)] for g_ in eval_gsm])
    return eval_gsm, ye, var_X


def main():
    ck = ckpt_map()
    missing = [f'{f}_{s}' for f in FAMS for s in (0, 1, 2) if f'{f}_{s}' not in ck]
    print('ckpts:', len(ck), 'missing:', missing, flush=True)
    sp = json.load(open(os.path.join(V7B, 'splits.json')))
    grp = {r['key']: int(r['group_id']) for r in
           csv.DictReader(open(os.path.join(V7B, '..', 'v7', 'dup_groups.csv')))}
    gids = np.array([grp.get(k, -(i + 1)) for i, k in enumerate(sp['val'])])

    res = {'val': {}, 'cohorts': {}, 'wd_vs_dp300': {}, 'mixA_stage1': {}}
    preds_v = {}
    yv = None

    # ---------- held-out preds (CSVs) ----------
    for arm, root in [('mixA_0p2', 'kernel_out_w78v4'), ('mixA_0p4', 'kernel_out_w78v4'),
                      ('noise_0p01', 'kernel_out_w78v4'), ('noise_0p03', 'kernel_out_w78v4'),
                      ('wd_1e-4', 'kernel_out_w78v4'), ('wd_1e-5', 'kernel_out_w78v4'),
                      ('dp300', 'kernel_out_w78'), ('cp300', 'kernel_out_w78v3'),
                      ('cpWpb', 'kernel_out_w78'), ('cpXpb', 'kernel_out_w78')]:
        for s in (0, 1, 2):
            p = os.path.join(V7B, root, f'preds_val_{arm}_{s}.csv')
            if not os.path.exists(p):
                for alt in ('kernel_out_w78s2', 'kernel_out_w78v3'):
                    p2 = os.path.join(V7B, alt, f'preds_val_{arm}_{s}.csv')
                    if os.path.exists(p2):
                        p = p2; break
            if not os.path.exists(p):
                continue
            rows = list(csv.DictReader(open(p)))
            if yv is None:
                yv = np.array([float(r['true_age']) for r in rows])
                assert [r['key'] for r in rows] == sp['val']
            preds_v[f'{arm}_{s}'] = np.array([float(r['pred_age']) for r in rows])
    for fam in FAMS:
        if all(f'{fam}_{s}' in preds_v for s in (0, 1, 2)):
            preds_v[f'{fam}_ens3'] = ens3(preds_v, fam)
    for arm in ('dp300', 'cp300', 'cpWpb', 'cpXpb'):
        if all(f'{arm}_{s}' in preds_v for s in (0, 1, 2)):
            preds_v[f'{arm}_ens3'] = ens3(preds_v, arm)

    res['val'] = {nm: metr(yv, p) for nm, p in sorted(preds_v.items())}

    # (a) stage-1 mixA held-out
    for arm in ('mixA_0p2', 'mixA_0p4'):
        if f'{arm}_0' in preds_v:
            res['mixA_stage1'][f'{arm}_0'] = metr(yv, preds_v[f'{arm}_0'])

    # (b) wd_1e-4 vs dp300 max abs pred diff, seed-matched
    for s in (0, 1, 2):
        a, b = preds_v.get(f'wd_1e-4_{s}'), preds_v.get(f'dp300_{s}')
        if a is not None and b is not None:
            d = np.abs(a - b)
            res['wd_vs_dp300'][f's{s}'] = {'max_abs_diff': float(d.max()),
                                           'mean_abs_diff': float(d.mean())}

    # ---------- cohorts k0/k50 (needs ckpt inference) ----------
    cohort_preds = collections.defaultdict(dict)
    for gse in GSES:
        z = dict(np.load(os.path.join(OUT, f'{gse}_preds.npz'), allow_pickle=True))
        sim = np.load(os.path.join(OUT, f'{gse}_sim.npz'), allow_pickle=True)
        kept = np.where(sim['best_r'] <= 0.995)[0]
        ye = z['ages'].astype(np.float64)
        Xc = np.ascontiguousarray(
            np.load(os.path.join(OUT, f'{gse}_Xf.npy'), mmap_mode='r')[sim['valid']].astype(np.float32))
        res['cohorts'][gse] = {'n_kept': int(len(kept)), 'models': {}}
        for name, pth in sorted(ck.items()):
            pc = M.load_predict(pth, Xc, 'cpu')
            cohort_preds[gse][name] = pc
            res['cohorts'][gse]['models'][name] = {'k0': metr(ye[kept], pc[kept]),
                                                   'k50': k50_cohort(ye, pc, kept, gse)}
        for fam in FAMS + ['dp300', 'cp300']:
            if all(f'{fam}_{s}' in cohort_preds[gse] for s in (0, 1, 2)):
                pe = ens3(cohort_preds[gse], fam)
                cohort_preds[gse][f'{fam}_ens3'] = pe
                res['cohorts'][gse]['models'][f'{fam}_ens3'] = {
                    'k0': metr(ye[kept], pe[kept]), 'k50': k50_cohort(ye, pe, kept, gse)}
        print('cohort', gse, 'done', flush=True)

    # (d) paired dup-group bootstrap on held-out
    bres = {}
    ae = lambda p: np.abs(p - yv)
    for fam in FAMS:
        for ref in ('dp300_ens3', 'cp300_ens3'):
            if f'{fam}_ens3' in preds_v and ref in preds_v:
                bres[f'val:{fam}_ens3-{ref}_dupgroups'] = boot(
                    ae(preds_v[f'{fam}_ens3']), ae(preds_v[ref]), gids)

    # (e) variant sensitivity on available w6 variant cohorts
    rows_s = []
    rngb = np.random.default_rng(0)
    for gse in GSES:
        gsm_file = os.path.join(W6D, f'w6_{gse}_gsm.json')
        if not os.path.exists(gsm_file):
            continue
        eval_gsm, ye, var_X = variant_eval_set(gse)
        common = [v for v in VARIANTS if v in var_X]
        if len(common) < 2:
            continue
        sens_store = {}
        vres = res.setdefault('variants', {}).setdefault(gse, {'models': {}, 'variants': common})
        per_v_preds = {}
        for v in common:
            P = {}
            for name, pth in sorted(ck.items()):
                P[name] = M.load_predict(pth, var_X[v], 'cpu')
            for fam in FAMS + ['dp300', 'cp300']:
                if all(f'{fam}_{s}' in P for s in (0, 1, 2)):
                    P[f'{fam}_ens3'] = ens3(P, fam)
            per_v_preds[v] = P
            for nm, p in P.items():
                m = metr(ye, p)
                vres['models'].setdefault(nm, {})[v] = m
            # per-variant paired boot: fam_ens3 - dp300_ens3
            for fam in FAMS:
                if f'{fam}_ens3' in P and 'dp300_ens3' in P:
                    a_, b_ = np.abs(P[f'{fam}_ens3'] - ye), np.abs(P['dp300_ens3'] - ye)
                    dm = [a_[ix].mean() - b_[ix].mean()
                          for ix in (rngb.integers(0, len(ye), len(ye)) for _ in range(10000))]
                    bres[f'{gse}|{v}|{fam}_ens3-dp300_ens3'] = {
                        'mae_diff_mean': float(np.mean(dm)),
                        'p2.5': float(np.percentile(dm, 2.5)),
                        'p97.5': float(np.percentile(dm, 97.5))}
        rngk = np.random.default_rng(zlib.crc32(f'{gse}|k50'.encode()) & 0x7fffffff)
        draws = [rngk.choice(len(ye), size=min(50, len(ye)), replace=False) for _ in range(NREP)]
        ar = np.arange(len(ye))
        for nm in list(ck) + [f'{f}_ens3' for f in FAMS + ['dp300', 'cp300']]:
            if nm not in per_v_preds[common[0]]:
                continue
            P = np.stack([per_v_preds[v][nm] for v in common])
            Pc = P - P.mean(axis=1, keepdims=True)
            sd_k = []
            for a in draws:
                non = np.setdiff1d(ar, a, assume_unique=False)
                d = (P[:, a] - ye[a]).mean(axis=1)
                sd_k.append((P[:, non] - d[:, None]).std(axis=0))
            rows_s.append({'gse': gse, 'model': nm, 'n_variants': len(common),
                           'sens_sd': float(P.std(axis=0).mean()),
                           'sens_centered': float(Pc.std(axis=0).mean()),
                           'sens_k50': float(np.stack(sd_k).mean())})
            sens_store[nm] = {'sd': P.std(axis=0), 'centered': Pc.std(axis=0),
                              'k50': np.stack(sd_k)}
        # sens bootstrap: family ens3 - dp300_ens3 (same rule as w6_eval boot_sd)
        for fam in FAMS:
            for sdkey, tag in [('sd', 'sens_sd'), ('centered', 'sens_centered'), ('k50', 'sens_k50')]:
                if f'{fam}_ens3' in sens_store and 'dp300_ens3' in sens_store:
                    a = np.atleast_2d(sens_store[f'{fam}_ens3'][sdkey])
                    b = np.atleast_2d(sens_store['dp300_ens3'][sdkey])
                    dm = [a[:, ix].mean() - b[:, ix].mean()
                          for ix in (rngb.integers(0, a.shape[1], a.shape[1]) for _ in range(10000))]
                    bres[f'{gse}|{tag}|{fam}_ens3-dp300_ens3'] = {
                        'mean': float(np.mean(dm)), 'p2.5': float(np.percentile(dm, 2.5)),
                        'p97.5': float(np.percentile(dm, 97.5)),
                        'point_a': float(a.mean()), 'point_b': float(b.mean())}
        print('variant cohort', gse, 'done', flush=True)

    import pandas as pd
    pd.DataFrame(rows_s).to_csv(os.path.join(V7B, 'w8_sens_B.csv'), index=False)
    json.dump(bres, open(os.path.join(V7B, 'w8_bootstrap_B.json'), 'w'), indent=1)
    json.dump(res, open(os.path.join(V7B, 'w8_metrics_B.json'), 'w'), indent=1)
    print('DONE -> w8_metrics_B.json, w8_sens_B.csv, w8_bootstrap_B.json', flush=True)


if __name__ == '__main__':
    main()
