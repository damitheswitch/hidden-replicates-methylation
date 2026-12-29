"""End-to-end example on simulated arrays: values -> candidate pairs -> review -> groups -> folds -> check.

Run:  python examples/end_to_end.py [OUTPUT_FOLDER]
It needs no download. The known relationships are checked at the end, so a run that finishes has worked.

Simulated: 120 training and 60 test arrays with 3,000 CpGs. Test arrays T000 to T009 are copies of training arrays after
different processing. T010 to T014 come from people who also have a different training array.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from methylaudit import assign_folds, audit, candidate_pairs, check_folds, relationship_groups

out = Path(sys.argv[1] if len(sys.argv) > 1 else "example_output")
out.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(1)

# 1. Inputs: beta values with CpGs in rows and arrays in columns, and one metadata table per side.
n_cpg, n_train, n_test = 3000, 120, 60
base = rng.beta(0.6, 0.6, n_cpg)
people = np.clip(base + rng.normal(0, 0.05, (n_train + n_test, n_cpg)), 0.001, 0.999)
train = np.clip(people[:n_train] + rng.normal(0, 0.004, (n_train, n_cpg)), 0, 1)
test = np.clip(people[n_train:] + rng.normal(0, 0.004, (n_test, n_cpg)), 0, 1)
test[:10] = np.clip(0.98 * train[:10] + 0.01 + rng.normal(0, 0.002, (10, n_cpg)), 0, 1)       # same array, processed again
test[10:15] = np.clip(people[10:15] + rng.normal(0, 0.012, (5, n_cpg)), 0, 1)                 # same person, another array
cpgs = [f"cg{i:08d}" for i in range(n_cpg)]
train_ids = [f"R{i:03d}" for i in range(n_train)]
test_ids = [f"T{i:03d}" for i in range(n_test)]
train_betas = pd.DataFrame(train.T, cpgs, train_ids)
test_betas = pd.DataFrame(test.T, cpgs, test_ids)
train_meta = pd.DataFrame({"dataset": [f"TRAIN{i % 4}" for i in range(n_train)]}, train_ids)
test_meta = pd.DataFrame({"dataset": "TEST"}, test_ids)

# 2. Retrieval: list the pairs that need review. Nothing is confirmed at this step.
result = audit(train_betas, test_betas, train_meta, test_meta)
records, pairs = candidate_pairs(result)
pairs.to_csv(out / "1_candidate_pairs.csv", index=False)

# 3. Review: a person decides each pair from barcodes, GEO text or SNPs. Here the simulated truth stands in for that work.
reviewed = pairs.copy()
number = lambda s: s.astype(str).str[1:].astype(int)
same_index = number(reviewed.sample_a) == number(reviewed.sample_b)
low = np.minimum(number(reviewed.sample_a), number(reviewed.sample_b))
reviewed["disposition"] = np.select([same_index & (low < 10), same_index & (low < 15)], ["confirmed", "same_donor_distinct"], "different_donor")
reviewed.to_csv(out / "2_reviewed_pairs.csv", index=False)

# 4. Groups and folds.
groups = relationship_groups(records, reviewed)
groups["fold"] = assign_folds(groups, 5, "donor_group")
groups.to_csv(out / "3_groups_and_folds.csv", index=False)

# 5. Check: raises an error if a documented group crosses folds.
report = check_folds(groups, groups["fold"], "donor_group")
pd.Series(report, dtype=object).to_csv(out / "4_fold_check.csv", header=["value"])

# 6. The simulated truth, checked.
listed = {frozenset(p) for p in zip(pairs.sample_a.astype(str), pairs.sample_b.astype(str))}
truth = {frozenset((f"R{i:03d}", f"T{i:03d}")) for i in range(15)}
g = groups.set_index("sample_id")
together = lambda column, i: g.loc[f"R{i:03d}", column] == g.loc[f"T{i:03d}", column]
assert truth <= listed, "a known pair was not listed"
assert all(together("array_group", i) for i in range(10)), "copies must share an array group"
assert not any(together("array_group", i) for i in range(10, 15)), "different arrays must not share an array group"
assert all(together("donor_group", i) and together("fold", i) for i in range(15)), "one person must stay in one fold"
print(f"{len(pairs)} pairs listed for review, all 15 known pairs among them.")
print("10 copies share an array group; 5 people with two arrays share a donor group only.")
print("No documented person crosses folds. Files are in", out)
