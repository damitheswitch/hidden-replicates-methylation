"""Build the split definitions used by every model: splits.json and inner_split.json.

  train / val : MAPLE's official project-level split (keys train_* / val_* of the released pool)
  train_clean : train minus every record that shares a duplicate group (dup_groups.csv) with any val record
  inner split : GroupShuffleSplit(test_size=0.1, random_state=0) by duplicate group on train_clean
                (inner_train 7,357 / inner_val 806); early stopping and checkpoint choice use inner_val only.

Provenance note: the original files were written interactively and the code was not saved. This script was
reconstructed afterwards from the protocol description; its output was verified to be identical (same
members, same order) to the splits.json / inner_split.json used for the paper.

Usage:  python src/01_data/make_splits.py   (needs v7b/npz_keys.json and v7/dup_groups.csv)
"""
import os, json, csv
import numpy as np
from sklearn.model_selection import GroupShuffleSplit

DATA_DIR = os.environ.get('DATA_DIR', os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'data'))
V7B = os.path.join(DATA_DIR, 'v7b')
V7 = os.path.join(DATA_DIR, 'v7')

keys = json.load(open(os.path.join(V7B, 'npz_keys.json')))
grp = {r['key']: int(r['group_id']) for r in csv.DictReader(open(os.path.join(V7, 'dup_groups.csv')))}
train = [k for k in keys if k.startswith('train_')]
val = [k for k in keys if k.startswith('val_')]
val_groups = {grp[k] for k in val}
train_clean = [k for k in train if grp[k] not in val_groups]
json.dump({'train': train, 'val': val, 'train_clean': train_clean, 'n_removed': len(train) - len(train_clean)},
          open(os.path.join(V7B, 'splits.json'), 'w'))

g = np.array([grp[k] for k in train_clean])
a, b = next(GroupShuffleSplit(n_splits=1, test_size=0.1, random_state=0).split(np.zeros(len(train_clean)), groups=g))
json.dump({'inner_train': [train_clean[i] for i in a], 'inner_val': [train_clean[i] for i in b]},
          open(os.path.join(V7B, 'inner_split.json'), 'w'))
print('train', len(train), 'val', len(val), 'train_clean', len(train_clean), 'inner', len(a), len(b))
