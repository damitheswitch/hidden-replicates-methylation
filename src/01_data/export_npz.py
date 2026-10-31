"""Export MAPLE's released training pool (epiAge_traindata.npz) to the flat arrays used by every later script.

Writes into DATA_DIR/v7b:  npz_X.npy (11313 x 70110 float32), npz_y.npy (float32), npz_keys.json,
npz_cpgs.npy, npz_sex.npy, and npz_cpgs.txt (one CpG id per line, the CpG reference list read by the
R preprocessing kernel).

Provenance note: the original export was done interactively and the code was not saved. This script was
reconstructed afterwards from the loading code in the Kaggle kernels and arm_b2.py, and its output was
verified to be identical (np.array_equal / list equality) to the arrays used for the paper.

Usage:  python src/01_data/export_npz.py
"""
import os, json
import numpy as np

DATA_DIR = os.environ.get('DATA_DIR', os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'data'))
V7B = os.path.join(DATA_DIR, 'v7b')
NPZ = os.path.join(DATA_DIR, 'MAPLE', 'train_dataset', 'epiAge_traindata.npz')
os.makedirs(V7B, exist_ok=True)

data = np.load(NPZ, allow_pickle=True)
d = data['data'].item()
keys = sorted(d.keys(), key=lambda k: (k.split('_')[0], int(k.split('_')[1])))   # train_0.., val_0..
N = len(keys)
X = np.zeros((N, 70110), dtype=np.float32)
y = np.zeros(N, dtype=np.float32)
for i, k in enumerate(keys):
    X[i] = d[k]['feature']
    y[i] = float(np.ravel(d[k]['target'])[0])
sex = np.array([str(d[k]['additional']['sex']) for k in keys])
cpgs = np.asarray(data['cpgs'])

np.save(os.path.join(V7B, 'npz_X.npy'), X)
np.save(os.path.join(V7B, 'npz_y.npy'), y)
np.save(os.path.join(V7B, 'npz_cpgs.npy'), cpgs)
np.save(os.path.join(V7B, 'npz_sex.npy'), sex)
json.dump(keys, open(os.path.join(V7B, 'npz_keys.json'), 'w'))
with open(os.path.join(V7B, 'npz_cpgs.txt'), 'w') as f:
    f.write('\n'.join(map(str, cpgs)))
print('exported', X.shape, 'to', V7B)
