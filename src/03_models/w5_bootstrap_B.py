"""Addendum B1b: recompute the W5 5.4 C-D table with an extra row set where
dp300 s0/s1 predictions come from the kernel_out_w78 reruns (7.4 fallback,
same code path, no wall limit) instead of out_W1A/out_W1B.

Same bootstrap code + same seed as w5_eval.py (dup-group resample, 10k,
seed 0; crc32 k50 anchor draws per cohort). Original rows are kept intact;
the substituted rows are appended with suffix _w78rerun.

Outputs: w5_bootstrap_B.json
"""
import os, sys, json, csv, zlib, collections
import numpy as np
DATA_DIR = os.environ.get('DATA_DIR', os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'data'))
V7B = os.path.join(DATA_DIR, 'v7b')   # working directory: pipeline inputs and outputs (see data/README.md)
MIP = os.path.dirname(V7B)
sys.path.insert(0, os.path.join(MIP, 'MAPLE')); sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), _d) for _d in ('03_models',)]
import maple_arms as M
from w5_eval import metr, k50_mae, boot, OUT, GSES

RERUN = {'dp300_0': 'kernel_out_w78/part0/run/dp300/seed0/best_dp300_seed0.pt',
         'dp300_1': 'kernel_out_w78/part0/run/dp300/seed1/best_dp300_seed1.pt'}


def main():
    z = np.load(os.path.join(V7B, 'w5_val_preds.npz'))
    yv = z['y'].astype(np.float64)
    sp = json.load(open(os.path.join(V7B, 'splits.json')))
    grp = {r['key']: int(r['group_id']) for r in
           csv.DictReader(open(os.path.join(V7B, '..', 'v7', 'dup_groups.csv')))}
    gids = np.array([grp.get(k, -(i + 1)) for i, k in enumerate(sp['val'])])
    ae = lambda p: np.abs(p - yv)

    # w78-rerun held-out preds (csv, aligned to sp['val'] order)
    rerun_v = {}
    for s in (0, 1):
        rows = list(csv.DictReader(open(os.path.join(V7B, f'kernel_out_w78/preds_val_dp300_{s}.csv'))))
        assert [r['key'] for r in rows] == sp['val']
        rerun_v[f'dp300_{s}'] = np.array([float(r['pred_age']) for r in rows])

    preds_v = {k: z[k].astype(np.float64) for k in z.files if k != 'y'}
    preds_v_B = dict(preds_v)
    preds_v_B.update(rerun_v)
    preds_v_B['dp300_ens5'] = np.mean([preds_v_B[f'dp300_{s}'] for s in range(5)], 0)

    comp = json.load(open(os.path.join(V7B, 'w5_bootstrap.json')))  # keep original rows
    comp['val:cp300_ens5-dp300_ens5_w78rerun_dupgroups'] = boot(
        ae(preds_v['cp300_ens5']), ae(preds_v_B['dp300_ens5']), gids)
    sd = [s for s in range(5) if f'cp300_{s}' in preds_v and f'dp300_{s}' in preds_v_B]
    diffs_B = [metr(yv, preds_v[f'cp300_{s}'])['mae'] - metr(yv, preds_v_B[f'dp300_{s}'])['mae']
               for s in sd]
    comp['val:seed_matched_mae_diffs_w78rerun'] = {f's{s}': d for s, d in zip(sd, diffs_B)}
    comp['val:seed_matched_mean_sd_w78rerun'] = {
        'mean': float(np.mean(diffs_B)), 'sd': float(np.std(diffs_B, ddof=1))}

    # cohort substitution: rerun ckpts are local (kernel_out_w78/part0) -> CPU predict
    cohort_preds_B = collections.defaultdict(dict)
    Xall = None
    for gse in GSES:
        zz = dict(np.load(os.path.join(OUT, f'{gse}_preds.npz'), allow_pickle=True))
        sim = np.load(os.path.join(OUT, f'{gse}_sim.npz'), allow_pickle=True)
        kept = np.where(sim['best_r'] <= 0.995)[0]
        ye = zz['ages'].astype(np.float64)
        Xc = np.ascontiguousarray(
            np.load(os.path.join(OUT, f'{gse}_Xf.npy'), mmap_mode='r')[sim['valid']].astype(np.float32))
        old = dict(np.load(os.path.join(V7B, f'w5_cohort_preds_{gse}.npz'), allow_pickle=True))
        cp = {k: old[k].astype(np.float64) for k in old if k != 'ages'}
        cp_B = dict(cp)
        for s in (0, 1):
            cp_B[f'dp300_{s}'] = M.load_predict(os.path.join(V7B, RERUN[f'dp300_{s}']), Xc, 'cpu')
        cp_B['dp300_ens5'] = np.mean([cp_B[f'dp300_{s}'] for s in range(5)], 0)
        cd_B = {'k0': metr(ye[kept], cp_B['cp300_ens5'][kept])['mae'] -
                       metr(ye[kept], cp_B['dp300_ens5'][kept])['mae'],
                'k50': k50_mae(ye, cp_B['cp300_ens5'], kept, gse)['mae_mean'] -
                       k50_mae(ye, cp_B['dp300_ens5'], kept, gse)['mae_mean']}
        comp[f'cohort:{gse}_w78rerun'] = cd_B
        print('cohort', gse, 'B rows done', flush=True)
    cvals_B = [comp[f'cohort:{g}_w78rerun']['k0'] for g in GSES]
    cvals3_B = [comp[f'cohort:{g}_w78rerun']['k0'] for g in ('GSE55763', 'GSE87571', 'GSE210254')]
    comp['cohort_mean_k0_all5_w78rerun'] = float(np.mean(cvals_B))
    comp['cohort_mean_k0_3cohorts_w78rerun'] = float(np.mean(cvals3_B))
    comp['_B_meta'] = {'rule': 'dp300 s0/s1 preds from kernel_out_w78 reruns '
                       '(best_dp300_seed{0,1}.pt; preds_val_dp300_{0,1}.csv for held-out); '
                       's2-4 unchanged (out_W5D_s{2,3,4}); original rows kept unsuffixed'}
    json.dump(comp, open(os.path.join(V7B, 'w5_bootstrap_B.json'), 'w'), indent=1)
    print('DONE -> w5_bootstrap_B.json', flush=True)


if __name__ == '__main__':
    main()
