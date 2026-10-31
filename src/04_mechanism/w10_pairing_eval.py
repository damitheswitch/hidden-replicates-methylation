"""W10 P5 local eval - cpWpb / cpXpb under label shift (template: scripts/w9_labelshift_eval.py, same helpers).
New runs: kernel_out_w10_pairing/part*/run/<arm>_sh<s>/seed<S>/best_<arm>_seed<S>.pt, arm in {cpWpb,cpXpb}, s in {1,3}, S in {0,1}.
References (not re-run): cp300/dp300 s=1,3 from kernel_out_w9_labelshift (preds csv + ckpts); cp300/dp300 s=0 from W5 (w5_val_preds.npz,
w5_cohort_preds_<GSE>.npz, same 's0' convention as W9); cpWpb/cpXpb s=0 seeds 0,1 from W7.4 (w74_val_preds.npz; ckpts kernel_out_w78/part1/run/<arm>/seed<S>).
Gap g_arm(s) = MAE_arm(ens2) - MAE_dp300(ens2) at matched s. Held-out: dup-group paired bootstrap (w5_eval.boot, 10k, seed 0);
cohorts (k0, kept = best_r<=0.995): sample bootstrap. Also train_fit (corr_pred_offset, MAE vs shifted/true) and same_gse_frac per run.
Outputs: w10_pairing_metrics.json, w10_pairing_bootstrap.json."""
import os, sys, json, csv, glob
import numpy as np
DATA_DIR = os.environ.get('DATA_DIR', os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'data'))
V7B = os.path.join(DATA_DIR, 'v7b')   # working directory: pipeline inputs and outputs (see data/README.md)
MIP = os.path.dirname(V7B)
sys.path.insert(0, os.path.join(MIP, 'MAPLE')); sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), _d) for _d in ('03_models',)]
import maple_arms as M
from w5_eval import metr, boot, OUT, GSES
KN = os.path.join(V7B, 'kernel_out_w10_pairing'); K9 = os.path.join(V7B, 'kernel_out_w9_labelshift')
LEVELS = [1, 3]; SEEDS = [0, 1]; NEW = ['cpWpb', 'cpXpb']; REF = ['cp300', 'dp300']


def find(root, pattern):
    r = glob.glob(os.path.join(root, pattern), recursive=True)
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
    z5 = np.load(os.path.join(V7B, 'w5_val_preds.npz')); yv = z5['y'].astype(np.float64)
    z74 = np.load(os.path.join(V7B, 'w74_val_preds.npz'))
    val, ck, fit = {}, {}, {}
    for s in LEVELS:
        for a in NEW:
            for S in SEEDS:
                val[(s, a, S)] = read_val_csv(find(KN, f'**/preds_val_{a}_sh{s}_{S}.csv'), sp['val'])
                ck[(s, a, S)] = find(KN, f'**/run/{a}_sh{s}/seed{S}/best_{a}_seed{S}.pt')
                fit[(s, a, S)] = json.load(open(find(KN, f'**/run_{a}_sh{s}_{S}.json')))
        for a in REF:
            for S in SEEDS:
                val[(s, a, S)] = read_val_csv(find(K9, f'**/preds_val_{a}_sh{s}_{S}.csv'), sp['val'])
                ck[(s, a, S)] = find(K9, f'**/run/{a}_sh{s}/seed{S}/best_{a}_seed{S}.pt')
    for S in SEEDS:
        for a in REF:
            val[(0, a, S)] = z5[f'{a}_{S}'].astype(np.float64)
        for a in NEW:
            val[(0, a, S)] = z74[f'{a}_{S}'].astype(np.float64)
            ck[(0, a, S)] = os.path.join(V7B, f'kernel_out_w78/part1/run/{a}/seed{S}/best_{a}_seed{S}.pt')
        rows = list(csv.DictReader(open(os.path.join(V7B, f'kernel_out_w78/preds_val_dp300_{S}.csv'))))
        assert [r['key'] for r in rows] == sp['val']
        val[('0r', 'dp300', S)] = np.array([float(r['pred_age']) for r in rows])
        for a in ['cp300'] + NEW:
            val[('0r', a, S)] = val[(0, a, S)]
    arms = REF + NEW
    levels_all = [0, 1, 3, '0r']
    metrics = {'val': {}, 'cohorts': {}, 'train_fit': {}, 'three_curve_val_ens2': {}}
    boots = {}
    ens = {}
    for l in levels_all:
        for a in arms:
            for S in SEEDS:
                metrics['val'][f'{a}|s{l}|seed{S}'] = metr(yv, val[(l, a, S)])
            ens[(l, a)] = np.mean([val[(l, a, S)] for S in SEEDS], 0)
            metrics['val'][f'{a}|s{l}|ens2'] = metr(yv, ens[(l, a)])
    for (s, a, S), d in fit.items():
        m = d['meta']
        metrics['train_fit'][f'{a}|s{s}|seed{S}'] = {
            'shift_sd': d['shift'], 'emp_offset_sd': d['offsets_sd_emp'], 'best_epoch': m['best_epoch'],
            'stopped_epoch': m['stopped_epoch'], 'time_limited': m['time_limited'], 'train_s': m['train_s'],
            'same_gse_frac': m.get('same_gse_frac'), **d['train_fit']}
    for l in levels_all:
        ae_dp = np.abs(ens[(l, 'dp300')] - yv)
        for a in ['cp300'] + NEW:
            ae = np.abs(ens[(l, a)] - yv)
            boots[f'val:s{l}:{a}-dp300_ens2_dupgroups'] = boot(ae, ae_dp, gids)
            metrics['val'][f'gap|{a}|s{l}|ens2'] = float(ae.mean() - ae_dp.mean())
            metrics['val'][f'gap|{a}|s{l}|seed_matched'] = {
                f'seed{S}': metr(yv, val[(l, a, S)])['mae'] - metr(yv, val[(l, 'dp300', S)])['mae'] for S in SEEDS}
            b = boots[f'val:s{l}:{a}-dp300_ens2_dupgroups']
            metrics['three_curve_val_ens2'].setdefault(f's{l}', {})[a] = {
                'MAE_ens2': metrics['val'][f'{a}|s{l}|ens2']['mae'], 'g': metrics['val'][f'gap|{a}|s{l}|ens2'],
                'ci95': [b['mae_diff_p2.5'], b['mae_diff_p97.5']]}
        metrics['three_curve_val_ens2'][f's{l}']['dp300'] = {'MAE_ens2': metrics['val'][f'dp300|s{l}|ens2']['mae']}
    for gse in GSES:
        zz = dict(np.load(os.path.join(OUT, f'{gse}_preds.npz'), allow_pickle=True))
        sim = np.load(os.path.join(OUT, f'{gse}_sim.npz'), allow_pickle=True)
        kept = np.where(sim['best_r'] <= 0.995)[0]
        ye = zz['ages'].astype(np.float64)[kept]
        Xc = np.ascontiguousarray(np.load(os.path.join(OUT, f'{gse}_Xf.npy'), mmap_mode='r')[sim['valid']].astype(np.float32))
        old = dict(np.load(os.path.join(V7B, f'w5_cohort_preds_{gse}.npz'), allow_pickle=True))
        cp = {}
        for (s, a, S), p in ck.items():
            cp[(s, a, S)] = M.load_predict(p, Xc, 'cpu')[kept].astype(np.float64)
        for a in REF:
            for S in SEEDS:
                cp[(0, a, S)] = old[f'{a}_{S}'].astype(np.float64)[kept]
        for S in SEEDS:
            for a in ['cp300'] + NEW:
                cp[('0r', a, S)] = cp[(0, a, S)]
            cp[('0r', 'dp300', S)] = M.load_predict(
                os.path.join(V7B, f'kernel_out_w78/part0/run/dp300/seed{S}/best_dp300_seed{S}.pt'), Xc, 'cpu')[kept].astype(np.float64)
        c = {}
        for l in levels_all:
            e = {a: np.mean([cp[(l, a, S)] for S in SEEDS], 0) for a in arms}
            for a in arms:
                for S in SEEDS:
                    c[f'{a}|s{l}|seed{S}'] = metr(ye, cp[(l, a, S)])
                c[f'{a}|s{l}|ens2'] = metr(ye, e[a])
            for a in ['cp300'] + NEW:
                c[f'gap|{a}|s{l}|ens2'] = c[f'{a}|s{l}|ens2']['mae'] - c[f'dp300|s{l}|ens2']['mae']
                boots[f'cohort:{gse}:s{l}:{a}-dp300_ens2'] = boot(np.abs(e[a] - ye), np.abs(e['dp300'] - ye), None)
        metrics['cohorts'][gse] = {'n_kept': int(len(kept)), **c}
        print('cohort', gse, 'done', flush=True)
    json.dump(metrics, open(os.path.join(V7B, 'w10_pairing_metrics.json'), 'w'), indent=1)
    json.dump(boots, open(os.path.join(V7B, 'w10_pairing_bootstrap.json'), 'w'), indent=1)
    print('DONE')


if __name__ == '__main__':
    main()
