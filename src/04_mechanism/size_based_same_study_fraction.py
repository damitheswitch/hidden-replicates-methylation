"""Size-only expectation of the within-study pair fraction.

Fraction of ordered record pairs drawn uniformly from the 11,313-record training pool that fall in the same
training study, from the study sizes in MAPLE's Supplementary Table 1 (176 training series):
    sum_g n_g (n_g - 1) / (N (N - 1)),  N = sum_g n_g.
The paper quotes 2.8% (Results, 'What pairwise learning does in MAPLE'), next to the 6.4% obtained under
MAPLE's batch sampler with approximate study labels (w7_local.py).

Provenance note: the original calculation was done interactively and the code was not saved; this script
reproduces the quoted number (0.0282).

Input : DATA_DIR/v7/supp/MOESM4_ESM.csv (Supplementary Table 1 saved as CSV; see data/README.md)
Output: DATA_DIR/v7b/size_based_same_study_fraction.json
Usage : python src/04_mechanism/size_based_same_study_fraction.py
"""
import os, csv, json

DATA_DIR = os.environ.get('DATA_DIR', os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'data'))
rows = list(csv.reader(open(os.path.join(DATA_DIR, 'v7', 'supp', 'MOESM4_ESM.csv'), encoding='utf-8-sig')))
hi = [i for i, r in enumerate(rows) if r and r[0].strip().lower() == 'split'][0]
sizes = {r[1].strip(): int(float(r[2])) for r in rows[hi + 1:]
         if len(r) >= 3 and r[0].strip().lower() == 'train' and r[1].startswith('GSE')}
N = sum(sizes.values())
frac = sum(n * (n - 1) for n in sizes.values()) / (N * (N - 1))
out = {'n_training_studies': len(sizes), 'n_samples': N, 'same_study_fraction_uniform_pairs': frac}
os.makedirs(os.path.join(DATA_DIR, 'v7b'), exist_ok=True)
json.dump(out, open(os.path.join(DATA_DIR, 'v7b', 'size_based_same_study_fraction.json'), 'w'), indent=1)
print(out)
