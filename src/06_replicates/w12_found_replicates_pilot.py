"""W12 pilot (CPU, existing files only): benchmark-cohort samples vs their training-pool twins.

For each cohort, pairs = cohort sample + most similar pool row with 0.9975 < best_r < 0.99999
(non-exact copies of the same data record). Reports:
  - residual structure between copies (shared shift, type I/II signature, low rank)
  - copy disagreement |pred(copy A) - pred(copy B)| for twins in the held-out val rows,
    for cp300 / dp300 (5 seeds) and ridge A1.
Usage: python src/06_replicates/w12_found_replicates_pilot.py    -> w12_found_replicates_pilot.json
"""
import os
DATA_DIR = os.environ.get('DATA_DIR', os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'data'))
os.chdir(os.path.join(DATA_DIR, 'v7b'))   # this script uses paths relative to the v7b working directory
import json
import numpy as np
import pandas as pd

X = np.load('npz_X.npy', mmap_mode='r')
cpgs = np.load('npz_cpgs.npy', allow_pickle=True).astype(str)
ann = pd.read_csv('w11_scratch/ann/GPL13534_full.txt', sep='\t', skiprows=39,
                  usecols=['ID', 'Infinium_Design_Type'], low_memory=False)
dt = dict(zip(ann.ID, ann.Infinium_Design_Type))
typ2 = np.array([dt.get(c) == 'II' for c in cpgs])
A1 = np.load('coef_clean_A1.npz')
w1, b1 = A1['w'], float(A1['b'])
val = np.load('w5_val_preds.npz')
pos = {k: i for i, k in enumerate(json.load(open('splits.json'))['val'])}

out = {}
for g in ['GSE55763', 'GSE87571', 'GSE210254', 'GSE72680', 'GSE40279']:
    s = np.load(f'cohorts_mi/{g}_sim.npz', allow_pickle=True)
    Xc = np.load(f'cohorts_mi/{g}_Xf.npy', mmap_mode='r')[s['valid']]
    r, idx, key = s['best_r'], s['argmax_idx'], s['argmax_key'].astype(str)
    hi = np.where((r > 0.9975) & (r < 0.99999))[0]
    D = np.asarray(Xc[hi], np.float64) - np.asarray(X[idx[hi]], np.float64)
    sv = np.linalg.svd(D - D.mean(0), compute_uv=False) ** 2
    shift = D[:, typ2].mean(1) - D[:, ~typ2].mean(1)
    o = {'n_pairs': int(len(hi)),
         'n_exact_excluded': int((r >= 0.99999).sum()),
         'mean_abs_resid': float(np.abs(D).mean()),
         'frac_energy_shared_mean': float((D.mean(0) ** 2).sum() * len(hi) / (D ** 2).sum()),
         'top5_frac_of_centred': float(sv[:5].sum() / sv.sum()),
         'typeII_minus_typeI_shift_same_sign_frac': float(max(np.mean(shift > 0), np.mean(shift < 0)))}
    hv = np.array([i for i in hi if key[i] in pos])
    if len(hv):
        j = np.array([pos[key[i]] for i in hv])
        w = np.load(f'w5_cohort_preds_{g}.npz')
        o['n_val_twins'] = int(len(hv))
        for m in ['cp300', 'dp300']:
            per_seed = [float(np.abs(w[f'{m}_{k}'][hv] - val[f'{m}_{k}'][j]).mean()) for k in range(5)]
            o[f'{m}_copy_disagreement_per_seed'] = per_seed
            o[f'{m}_copy_disagreement_mean'] = float(np.mean(per_seed))
        lin = (np.asarray(Xc[hv], np.float64) - np.asarray(X[idx[hv]], np.float64)) @ w1
        o['A1_copy_disagreement'] = float(np.abs(lin).mean())
        o['A1_copy_signed'] = float(lin.mean())
    out[g] = o
    print(g, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in o.items() if 'per_seed' not in k}, flush=True)

json.dump(out, open('w12_found_replicates_pilot.json', 'w'), indent=1)
