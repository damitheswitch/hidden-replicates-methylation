"""Wave-3 CPU task 2: rerun the k=0 external tables on the mean-imputed cohort
matrices (cohorts_mi/), all three exclusion rules (none / alt / current).
Models: released, A1, A2, B, pair_0-2, nopair_0-2 (+ens), cp300_0-1, dp300_0-1
(+ens) — writes cohorts_mi/<GSE>_preds.npz + ext_rules_metrics_mi.json.
Then emits wave3_ext_table.txt: new vs old (0-fill) side-by-side for the
task-listed models (A1, A2, released, cp300 s0/s1, dp300 s0/s1, both ens),
and wave3_sign_flags.json listing every comparison whose sign flipped.
"""
import os, sys, json
import numpy as np
DATA_DIR = os.environ.get('DATA_DIR', os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'data'))
V7B = os.path.join(DATA_DIR, 'v7b')   # working directory: pipeline inputs and outputs (see data/README.md)
MIP = os.path.dirname(V7B)
CKPT = os.path.join(MIP, 'MAPLE', 'checkpoints', 'Age_ckpt.pt')
sys.path.insert(0, os.path.join(MIP, 'MAPLE')); sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), _d) for _d in ('03_models',)]
import maple_arms as M

OUT = os.path.join(V7B, 'cohorts_mi')
OLD = os.path.join(V7B, 'cohorts_full')
GSES = ['GSE55763', 'GSE87571', 'GSE210254', 'GSE72680', 'GSE40279']
REQ = ['A1', 'A2', 'released', 'cp300_0', 'cp300_1', 'dp300_0', 'dp300_1',
       'cp300_ens', 'dp300_ens']
RULES = ['none', 'alt', 'current']


def metr(yt, yp):
    yt = np.asarray(yt, float); yp = np.asarray(yp, float); ae = np.abs(yt - yp)
    return {'n': int(len(yt)), 'mae': round(float(ae.mean()), 4),
            'medae': round(float(np.median(ae)), 4), 'mse': round(float((yp - yt).mean()), 4),
            'r': round(float(np.corrcoef(yt, yp)[0, 1]), 4) if yt.std() > 0 and yp.std() > 0 else None}


def arm_preds(X):
    P = {}
    P['released'] = M.load_predict(CKPT, X, 'cpu')
    for nm in ['A1', 'A2']:
        z = np.load(os.path.join(V7B, f'coef_clean_{nm}.npz')); P[nm] = X @ z['w'] + float(z['b'])
    z = np.load(os.path.join(V7B, 'enet_model.npz')); P['B'] = X[:, z['top']] @ z['coef'] + float(z['intercept'])
    for s in [0, 1, 2]:
        P[f'pair_{s}'] = M.load_predict(
            os.path.join(V7B, 'out_C0' if s == 0 else f'out_C{"1b" if s == 1 else s}',
                         'run', 'pair', f'seed{s}', f'best_pair_seed{s}.pt'), X, 'cpu')
        P[f'nopair_{s}'] = M.load_predict(
            os.path.join(V7B, f'out_D{s}', 'run', 'nopair', f'seed{s}', f'best_nopair_seed{s}.pt'),
            X, 'cpu')
    P['pair_ens'] = np.mean([P['pair_0'], P['pair_1'], P['pair_2']], 0)
    P['nopair_ens'] = np.mean([P['nopair_0'], P['nopair_1'], P['nopair_2']], 0)
    for arm, dirs in [('cp300', ['out_W1C', 'out_W1D']), ('dp300', ['out_W1A', 'out_W1B'])]:
        for s, d in enumerate(dirs):
            P[f'{arm}_{s}'] = M.load_predict(
                os.path.join(V7B, d, 'run', arm, f'seed{s}', f'best_{arm}_seed{s}.pt'), X, 'cpu')
        P[f'{arm}_ens'] = np.mean([P[f'{arm}_0'], P[f'{arm}_1']], 0)
    return P


def rule_masks(sim, ye):
    r = sim['best_r']; same_arg = np.abs(sim['argmax_age'] - ye) < 1e-6
    return {'none': np.ones(len(ye), bool),
            'alt': ~((r > 0.998) | ((r > 0.995) & same_arg)),
            'current': r <= 0.995}


def old_metrics():
    """old 0-fill metrics keyed [gse]['rule:arm'] -> metr dict (merged ext_rules+wave1)."""
    erm = json.load(open(os.path.join(V7B, 'ext_rules_metrics.json')))
    w1 = json.load(open(os.path.join(V7B, 'wave1_metrics.json')))['cohorts']
    out = {}
    for gse in GSES:
        out[gse] = {}
        for k, v in erm[gse]['arms'].items():
            out[gse][k] = v
        for k, v in w1[gse]['arms'].items():
            if k not in out[gse]:          # wave1 adds cp300/dp300 (skip alt_anyage dups)
                out[gse][k] = v
    return out


def main():
    res = {}
    for gse in GSES:
        Xf = np.load(os.path.join(OUT, f'{gse}_Xf.npy'), mmap_mode='r')
        ages = np.load(os.path.join(OUT, f'{gse}_agesf.npy'))
        cols = json.load(open(os.path.join(OUT, f'{gse}_colsf.json')))
        sim = np.load(os.path.join(OUT, f'{gse}_sim.npz'), allow_pickle=True)
        valid = sim['valid']
        Xe = np.ascontiguousarray(Xf[valid].astype(np.float32)); ye = ages[valid]
        ce = [c for c, v in zip(cols, valid) if v]
        print(f'== {gse}: parsed={len(ages)} valid={int(valid.sum())}', flush=True)
        P = arm_preds(Xe)
        np.savez(os.path.join(OUT, f'{gse}_preds.npz'), cols=np.array(ce), ages=ye,
                 **{k: v.astype(np.float32) for k, v in P.items()})
        rules = rule_masks(sim, ye)
        res[gse] = {'n_valid': int(valid.sum()),
                    'n_kept': {k: int(m.sum()) for k, m in rules.items()},
                    'excl': {k: int((~m).sum()) for k, m in rules.items()},
                    'arms': {}}
        for rn, m in rules.items():
            for an, p in P.items():
                res[gse]['arms'][f'{rn}:{an}'] = metr(ye[m], p[m])
        print(gse, {k: res[gse]['n_kept'][k] for k in RULES}, flush=True)
    json.dump(res, open(os.path.join(V7B, 'ext_rules_metrics_mi.json'), 'w'), indent=1)
    print('metrics -> ext_rules_metrics_mi.json', flush=True)

    # ---- side-by-side table (task models only) + sign flags ----
    try:
        old = old_metrics()
    except FileNotFoundError as e:   # zero-fill-era metrics are not part of this release
        print('skipping old-vs-new comparison (older zero-fill metrics not available):', e, flush=True); return
    lines = ['cohort     rule     model        n      MAE new/old      MedAE new/old    signed new/old']
    flags = []
    for gse in GSES:
        for rn in RULES:
            for an in REQ:
                nk = f'{rn}:{an}'
                if nk not in res[gse]['arms'] or nk not in old.get(gse, {}):
                    continue
                nw = res[gse]['arms'][nk]; ol = old[gse][nk]
                lines.append(f'{gse:10s} {rn:8s} {an:11s} {nw["n"]:5d}  '
                             f'{nw["mae"]:6.4f}/{ol["mae"]:6.4f}  {nw["medae"]:6.4f}/{ol["medae"]:6.4f}'
                             f'  {nw["mse"]:+6.4f}/{ol["mse"]:+6.4f}')
                for met in ('mae', 'medae', 'mse'):
                    d_old = ol[met]; d_new = nw[met]
                    if met == 'mse' and d_old * d_new < 0:
                        flags.append({'cohort': gse, 'rule': rn, 'model': an,
                                      'what': 'signed_error', 'old': d_old, 'new': d_new})
            # pairwise-conclusion sign checks per rule (MAE deltas)
            checks = [('cp300_ens', 'dp300_ens'), ('cp300_ens', 'released'),
                      ('dp300_ens', 'released'), ('cp300_ens', 'A1'), ('dp300_ens', 'A1'),
                      ('A1', 'released'), ('pair_ens', 'nopair_ens')]
            for a, b in checks:
                ka, kb = f'{rn}:{a}', f'{rn}:{b}'
                if ka in res[gse]['arms'] and kb in res[gse]['arms'] and \
                   ka in old.get(gse, {}) and kb in old[gse]:
                    do = old[gse][ka]['mae'] - old[gse][kb]['mae']
                    dn = res[gse]['arms'][ka]['mae'] - res[gse]['arms'][kb]['mae']
                    if do * dn < 0:
                        flags.append({'cohort': gse, 'rule': rn, 'what': f'dMAE {a}-{b}',
                                      'old': round(do, 4), 'new': round(dn, 4)})
    json.dump(flags, open(os.path.join(V7B, 'wave3_sign_flags.json'), 'w'), indent=1)
    open(os.path.join(V7B, 'wave3_ext_table.txt'), 'w').write('\n'.join(lines))
    print(f'sign flags: {len(flags)}', flush=True)
    for f_ in flags: print(' FLAG', f_, flush=True)
    print('DONE -> wave3_ext_table.txt / wave3_sign_flags.json', flush=True)


if __name__ == '__main__':
    main()
