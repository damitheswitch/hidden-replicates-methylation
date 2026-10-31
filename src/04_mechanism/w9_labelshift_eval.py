"""W9 P2 local eval — label-shift injection (cp300 vs dp300), CPU, no training.
Runs: kernel_out_w9_labelshift/part*/run/<arm>_sh<s>/seed<S>/best_<arm>_seed<S>.pt, s in {1,3}, S in {0,1}.
Level s=0 reuses W5 cp300/dp300 seeds 0-1 (w5_val_preds.npz, w5_cohort_preds_<GSE>.npz); the w78 dp300 s0/s1
reruns (kernel_out_w78) are reported as an alternative s=0 dp300 row set ('_w78rerun').
Held-out: val n=2549 (TRUE ages), preds from preds_val_<arm>_sh<s>_<S>.csv written by the kernel.
Cohorts: k0 MAE on kept samples (cohorts_mi sim best_r <= 0.995), 5 cohorts, TRUE ages.
Gap g(s) = MAE_cp - MAE_dp: val -> dup-group paired bootstrap (w5_eval.boot, 10k, seed 0);
cohorts -> sample bootstrap (w5_eval.boot with gids=None). 2-seed ensembles = mean of seeds 0,1 predictions.
Train fit: run_<arm>_sh<s>_<S>.json 'train_fit' (MAE vs shifted / vs true labels) copied into metrics.
Outputs: w9_labelshift_metrics.json, w9_labelshift_bootstrap.json.
"""
import os, sys, json, csv, glob
import numpy as np
DATA_DIR = os.environ.get('DATA_DIR', os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'data'))
V7B = os.path.join(DATA_DIR, 'v7b')   # working directory: pipeline inputs and outputs (see data/README.md)
MIP = os.path.dirname(V7B)
sys.path.insert(0, os.path.join(MIP, 'MAPLE')); sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), _d) for _d in ('03_models',)]
import maple_arms as M
from w5_eval import metr, boot, OUT, GSES

KO = os.path.join(V7B, 'kernel_out_w9_labelshift')
LEVELS = [1, 3]; SEEDS = [0, 1]; ARMS = ['cp300', 'dp300']


def find(pattern):
    r = glob.glob(os.path.join(KO, pattern), recursive=True)
    assert len(r) == 1, (pattern, r)
    return r[0]


def read_val_csv(path, keys):
    rows = list(csv.DictReader(open(path)))
    assert [r['key'] for r in rows] == keys
    return np.array([float(r['pred_age']) for r in rows])


def main():
    sp = json.load(open(os.path.join(V7B, 'splits.json')))
    grp = {r['key']: int(r['group_id']) for r in csv.DictReader(open(os.path.join(V7B, '..', 'v7', 'dup_groups.csv')))}
    gids = np.array([grp.get(k, -(i + 1)) for i, k in enumerate(sp['val'])])
    z = np.load(os.path.join(V7B, 'w5_val_preds.npz')); yv = z['y'].astype(np.float64)

    val = {}      # (level, arm, seed) -> preds
    ck = {}
    fit = {}
    for s in LEVELS:
        for a in ARMS:
            for S in SEEDS:
                val[(s, a, S)] = read_val_csv(find(f'**/preds_val_{a}_sh{s}_{S}.csv'), sp['val'])
                ck[(s, a, S)] = find(f'**/best_{a}_seed{S}.pt') if False else \
                    find(f'**/run/{a}_sh{s}/seed{S}/best_{a}_seed{S}.pt')
                fit[(s, a, S)] = json.load(open(find(f'**/run_{a}_sh{s}_{S}.json')))
    for a in ARMS:
        for S in SEEDS:
            val[(0, a, S)] = z[f'{a}_{S}'].astype(np.float64)
    for S in SEEDS:   # alternative s=0 dp300 rows
        rows = list(csv.DictReader(open(os.path.join(V7B, f'kernel_out_w78/preds_val_dp300_{S}.csv'))))
        assert [r['key'] for r in rows] == sp['val']
        val[('0r', 'dp300', S)] = np.array([float(r['pred_age']) for r in rows])
        val[('0r', 'cp300', S)] = z[f'cp300_{S}'].astype(np.float64)

    levels_all = [0] + LEVELS + ['0r']
    metrics = {'val': {}, 'cohorts': {}, 'train_fit': {}}
    ens = {}
    for l in levels_all:
        for a in ARMS:
            for S in SEEDS:
                metrics['val'][f'{a}|s{l}|seed{S}'] = metr(yv, val[(l, a, S)])
            ens[(l, a)] = np.mean([val[(l, a, S)] for S in SEEDS], 0)
            metrics['val'][f'{a}|s{l}|ens2'] = metr(yv, ens[(l, a)])
    for (s, a, S), d in fit.items():
        metrics['train_fit'][f'{a}|s{s}|seed{S}'] = {'shift_sd': d['shift'], 'emp_offset_sd': d['offsets_sd_emp'],
                                                      'best_epoch': d['meta']['best_epoch'],
                                                      'stopped_epoch': d['meta']['stopped_epoch'],
                                                      'time_limited': d['meta']['time_limited'],
                                                      'train_s': d['meta']['train_s'], **d['train_fit']}
    boots = {}
    for l in levels_all:
        ae_cp, ae_dp = np.abs(ens[(l, 'cp300')] - yv), np.abs(ens[(l, 'dp300')] - yv)
        boots[f'val:s{l}:ens2_cp-dp_dupgroups'] = boot(ae_cp, ae_dp, gids)
        metrics['val'][f'gap|s{l}|ens2'] = float(ae_cp.mean() - ae_dp.mean())
        sm = [metr(yv, val[(l, 'cp300', S)])['mae'] - metr(yv, val[(l, 'dp300', S)])['mae'] for S in SEEDS]
        metrics['val'][f'gap|s{l}|seed_matched'] = {f'seed{S}': d for S, d in zip(SEEDS, sm)}

    # cohorts (kept samples, k0)
    for gse in GSES:
        zz = dict(np.load(os.path.join(OUT, f'{gse}_preds.npz'), allow_pickle=True))
        sim = np.load(os.path.join(OUT, f'{gse}_sim.npz'), allow_pickle=True)
        kept = np.where(sim['best_r'] <= 0.995)[0]
        ye = zz['ages'].astype(np.float64)[kept]
        Xc = np.ascontiguousarray(np.load(os.path.join(OUT, f'{gse}_Xf.npy'), mmap_mode='r')[sim['valid']].astype(np.float32))
        old = dict(np.load(os.path.join(V7B, f'w5_cohort_preds_{gse}.npz'), allow_pickle=True))
        cp = {}
        for s in LEVELS:
            for a in ARMS:
                for S in SEEDS:
                    cp[(s, a, S)] = M.load_predict(ck[(s, a, S)], Xc, 'cpu')[kept].astype(np.float64)
        for a in ARMS:
            for S in SEEDS:
                cp[(0, a, S)] = old[f'{a}_{S}'].astype(np.float64)[kept]
        for S in SEEDS:
            cp[('0r', 'cp300', S)] = old[f'cp300_{S}'].astype(np.float64)[kept]
            cp[('0r', 'dp300', S)] = M.load_predict(os.path.join(V7B, f'kernel_out_w78/part0/run/dp300/seed{S}/best_dp300_seed{S}.pt'),
                                                    Xc, 'cpu')[kept].astype(np.float64)
        c = {}
        for l in levels_all:
            e = {a: np.mean([cp[(l, a, S)] for S in SEEDS], 0) for a in ARMS}
            for a in ARMS:
                for S in SEEDS:
                    c[f'{a}|s{l}|seed{S}'] = metr(ye, cp[(l, a, S)])
                c[f'{a}|s{l}|ens2'] = metr(ye, e[a])
            c[f'gap|s{l}|ens2'] = c[f'cp300|s{l}|ens2']['mae'] - c[f'dp300|s{l}|ens2']['mae']
            boots[f'cohort:{gse}:s{l}:ens2_cp-dp'] = boot(np.abs(e['cp300'] - ye), np.abs(e['dp300'] - ye), None)
        metrics['cohorts'][gse] = {'n_kept': int(len(kept)), **c}
        print('cohort', gse, 'done', flush=True)
    json.dump(metrics, open(os.path.join(V7B, 'w9_labelshift_metrics.json'), 'w'), indent=1)
    json.dump(boots, open(os.path.join(V7B, 'w9_labelshift_bootstrap.json'), 'w'), indent=1)
    print('DONE')


if __name__ == '__main__':
    main()
