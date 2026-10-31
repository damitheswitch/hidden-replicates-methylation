"""Wave-5 local eval (5.3/5.4 + 5.2 leak check) — CPU, no training.
Models: cp300 s0-4 (W1C/W1D + out_W5C_s2..4), dp300 s0-4 (W1A/W1B + out_W5D_s2..4),
        cp_full s0-1 (out_W5F_s0..1, pair arm on train_full selected on val).
Eval: held-out val (2549) + 5 cohorts (cohorts_mi, current rule) at k=0 and
k=50 offset (same crc32 draws as w3_anchor_rerun, 200 reps).
Leak: val MAE split by whether the val sample shares a dup group
(v7/dup_groups.csv) with any train_full sample.
Outputs: w5_val_preds.npz, w5_cohort_preds_<GSE>.npz, w5_metrics.json,
w5_bootstrap.json, w5_leak.json, preds_val_<arm>_<s>.csv.
"""
import os, sys, json, csv, zlib, collections
import numpy as np
DATA_DIR = os.environ.get('DATA_DIR', os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'data'))
V7B = os.path.join(DATA_DIR, 'v7b')   # working directory: pipeline inputs and outputs (see data/README.md)
MIP = os.path.dirname(V7B)
sys.path.insert(0, os.path.join(MIP, 'MAPLE')); sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), _d) for _d in ('03_models',)]
import maple_arms as M

OUT = os.path.join(V7B, 'cohorts_mi')
GSES = ['GSE55763', 'GSE87571', 'GSE210254', 'GSE72680', 'GSE40279']
NREP = 200

# model name -> ckpt path (filled by find_ckpts)
def find_ckpts():
    m = {}
    for s, d in [(0, 'out_W1C'), (1, 'out_W1D')] + [(s, f'out_W5C_s{s}') for s in (2, 3, 4)]:
        p = os.path.join(V7B, d, 'run', 'cp300', f'seed{s}', f'best_cp300_seed{s}.pt')
        if os.path.exists(p): m[f'cp300_{s}'] = p
    for s, d in [(0, 'out_W1A'), (1, 'out_W1B')] + [(s, f'out_W5D_s{s}') for s in (2, 3, 4)]:
        p = os.path.join(V7B, d, 'run', 'dp300', f'seed{s}', f'best_dp300_seed{s}.pt')
        if os.path.exists(p): m[f'dp300_{s}'] = p
    for s in (0, 1):
        for pat in (f'best_cp_full_seed{s}.pt', f'best_pair_seed{s}.pt'):
            p = os.path.join(V7B, f'out_W5F_s{s}', 'run', 'cp_full', f'seed{s}', pat)
            p2 = os.path.join(V7B, f'out_W5F_s{s}', 'run', 'pair', f'seed{s}', pat)
            for q in (p, p2):
                if os.path.exists(q): m[f'cp_full_{s}'] = q
    return m


def metr(yt, yp):
    yt = np.asarray(yt, float); yp = np.asarray(yp, float); ae = np.abs(yt - yp)
    return {'n': int(len(yt)), 'mae': float(ae.mean()), 'medae': float(np.median(ae)),
            'mse': float((yp - yt).mean())}


def k50_mae(ye, p, kept, gse):
    rng = np.random.default_rng(zlib.crc32(f'{gse}|k50'.encode()) & 0x7fffffff)
    out = []
    for rep in range(NREP):
        a = rng.choice(len(kept), size=50, replace=False)
        aidx = kept[a]
        non = np.setdiff1d(kept, aidx, assume_unique=False)
        d = float(np.mean(p[aidx] - ye[aidx]))
        out.append(float(np.abs(ye[non] - (p[non] - d)).mean()))
    return {'mae_mean': float(np.mean(out)), 'mae_p2.5': float(np.percentile(out, 2.5)),
            'mae_p97.5': float(np.percentile(out, 97.5))}


def boot(ae_a, ae_b, gids=None, n_boot=10000, seed=0):
    """same as analyze.boot_ci / v5_wave1_eval.boot: dup-group resample on val."""
    rng = np.random.default_rng(seed)
    dm = []
    if gids is not None:
        ug = np.unique(gids)
        for _ in range(n_boot):
            g = rng.choice(ug, len(ug), replace=True)
            idx = np.concatenate([np.where(gids == gg)[0] for gg in g])
            dm.append(ae_a[idx].mean() - ae_b[idx].mean())
    else:
        n = len(ae_a)
        for _ in range(n_boot):
            idx = rng.integers(0, n, n)
            dm.append(ae_a[idx].mean() - ae_b[idx].mean())
    return {'mae_diff_p2.5': float(np.percentile(dm, 2.5)),
            'mae_diff_p97.5': float(np.percentile(dm, 97.5)),
            'mae_diff_mean': float(np.mean(dm))}


def main():
    ck = find_ckpts()
    print('ckpts:', sorted(ck), flush=True)
    keys = json.load(open(os.path.join(V7B, 'npz_keys.json')))
    ki = {k: i for i, k in enumerate(keys)}
    sp = json.load(open(os.path.join(V7B, 'splits.json')))
    y = np.load(os.path.join(V7B, 'npz_y.npy')).astype(np.float64)
    Xall = np.asarray(np.load(os.path.join(V7B, 'npz_X.npy'), mmap_mode='r'), dtype=np.float32)
    vidx = np.array([ki[k] for k in sp['val']])
    Xv = np.ascontiguousarray(Xall[vidx]); yv = y[vidx]

    preds_v = {}
    res = {'val': {}, 'cohorts': {}, 'leak': {}}
    for name, p in sorted(ck.items()):
        arm, s = name.rsplit('_', 1)
        pv = M.load_predict(p, Xv, 'cpu')
        preds_v[name] = pv
        res['val'][name] = metr(yv, pv)
        with open(os.path.join(V7B, f'preds_val_{arm}_{s}.csv'), 'w', newline='') as fo:
            w = csv.writer(fo); w.writerow(['key', 'split', 'seed', 'arm', 'true_age', 'pred_age'])
            w.writerows([sp['val'][i], 'val', s, arm, float(yv[i]), float(pv[i])]
                        for i in range(len(vidx)))
        print('val', name, res['val'][name], flush=True)
    for arm in ('cp300', 'dp300'):
        have = sorted(s for s in range(5) if f'{arm}_{s}' in preds_v)
        if have:
            preds_v[f'{arm}_ens5'] = np.mean([preds_v[f'{arm}_{s}'] for s in have], 0)
            res['val'][f'{arm}_ens5'] = metr(yv, preds_v[f'{arm}_ens5'])
    np.savez(os.path.join(V7B, 'w5_val_preds.npz'), y=yv,
             **{k: v.astype(np.float32) for k, v in preds_v.items()})

    # ---- 5.2 leak split ----
    grp = {r['key']: int(r['group_id']) for r in csv.DictReader(open(os.path.join(V7B, '..', 'v7', 'dup_groups.csv')))}
    train_groups = {grp[k] for k in sp['train'] if k in grp}
    leak_mask = np.array([grp.get(k) in train_groups for k in sp['val']])
    res['leak']['n_shared'] = int(leak_mask.sum()); res['leak']['n_notshared'] = int((~leak_mask).sum())
    for name in [f'cp_full_{s}' for s in (0, 1) if f'cp_full_{s}' in preds_v] + \
                [f'cp300_{s}' for s in (0, 1) if f'cp300_{s}' in preds_v]:
        p = preds_v[name]
        res['leak'][name] = {'shared': metr(yv[leak_mask], p[leak_mask]),
                             'notshared': metr(yv[~leak_mask], p[~leak_mask]),
                             'all': metr(yv, p)}
    print('leak', json.dumps({k: v['all'] for k, v in res['leak'].items() if isinstance(v, dict)}, indent=1), flush=True)

    # ---- cohorts k0 + k50 ----
    cohort_preds = collections.defaultdict(dict)
    for gse in GSES:
        z = dict(np.load(os.path.join(OUT, f'{gse}_preds.npz'), allow_pickle=True))
        sim = np.load(os.path.join(OUT, f'{gse}_sim.npz'), allow_pickle=True)
        kept = np.where(sim['best_r'] <= 0.995)[0]
        ye = z['ages'].astype(np.float64)
        Xc = np.ascontiguousarray(np.load(os.path.join(OUT, f'{gse}_Xf.npy'), mmap_mode='r')[sim['valid']].astype(np.float32))
        res['cohorts'][gse] = {'n_kept': int(len(kept)), 'models': {}}
        for name, pth in sorted(ck.items()):
            pc = M.load_predict(pth, Xc, 'cpu')
            cohort_preds[gse][name] = pc
            res['cohorts'][gse]['models'][name] = {'k0': metr(ye[kept], pc[kept]),
                                                   'k50': k50_mae(ye, pc, kept, gse)}
        for arm in ('cp300', 'dp300'):
            have = sorted(s for s in range(5) if f'{arm}_{s}' in ck)
            if have:
                pe = np.mean([cohort_preds[gse][f'{arm}_{s}'] for s in have], 0)
                cohort_preds[gse][f'{arm}_ens5'] = pe
                res['cohorts'][gse]['models'][f'{arm}_ens5'] = {'k0': metr(ye[kept], pe[kept]),
                                                              'k50': k50_mae(ye, pe, kept, gse)}
        np.savez(os.path.join(V7B, f'w5_cohort_preds_{gse}.npz'), ages=ye,
                 **{k: v.astype(np.float32) for k, v in cohort_preds[gse].items()})
        print('cohort', gse, 'done', flush=True)

    # ---- C-D bootstrap + seed-matched diffs ----
    comp = {}
    gids = np.array([grp.get(k, -(i + 1)) for i, k in enumerate(sp['val'])])
    ae = lambda p: np.abs(p - yv)
    if 'cp300_ens5' in preds_v and 'dp300_ens5' in preds_v:
        comp['val:cp300_ens5-dp300_ens5_dupgroups'] = boot(ae(preds_v['cp300_ens5']), ae(preds_v['dp300_ens5']), gids)
    sd = [s for s in range(5) if f'cp300_{s}' in preds_v and f'dp300_{s}' in preds_v]
    diffs = [res['val'][f'cp300_{s}']['mae'] - res['val'][f'dp300_{s}']['mae'] for s in sd]
    comp['val:seed_matched_mae_diffs'] = {f's{s}': d for s, d in zip(sd, diffs)}
    comp['val:seed_matched_mean_sd'] = {'mean': float(np.mean(diffs)), 'sd': float(np.std(diffs, ddof=1))}
    for gse in GSES:
        cd = {}
        if 'cp300_ens5' in cohort_preds[gse] and 'dp300_ens5' in cohort_preds[gse]:
            cd['k0'] = res['cohorts'][gse]['models']['cp300_ens5']['k0']['mae'] - \
                       res['cohorts'][gse]['models']['dp300_ens5']['k0']['mae']
            cd['k50'] = res['cohorts'][gse]['models']['cp300_ens5']['k50']['mae_mean'] - \
                        res['cohorts'][gse]['models']['dp300_ens5']['k50']['mae_mean']
        comp[f'cohort:{gse}'] = cd
    cvals = [comp[f'cohort:{g}']['k0'] for g in GSES if 'k0' in comp.get(f'cohort:{g}', {})]
    cvals3 = [comp[f'cohort:{g}']['k0'] for g in ('GSE55763', 'GSE87571', 'GSE210254')]
    comp['cohort_mean_k0_all5'] = float(np.mean(cvals)) if cvals else None
    comp['cohort_mean_k0_3cohorts'] = float(np.mean(cvals3))
    json.dump(comp, open(os.path.join(V7B, 'w5_bootstrap.json'), 'w'), indent=1)
    json.dump(res['leak'], open(os.path.join(V7B, 'w5_leak.json'), 'w'), indent=1)
    json.dump(res, open(os.path.join(V7B, 'w5_metrics.json'), 'w'), indent=1)
    print('DONE', flush=True)


if __name__ == '__main__':
    main()
