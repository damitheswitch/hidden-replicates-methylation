# methylaudit

methylaudit finds records in DNA methylation datasets that share a source (reused arrays, reprocessed copies, repeat measurements) and turns reviewed relationship evidence into relationship-aware training and evaluation splits. It returns candidates for review; it does not decide reuse or donor identity, and its masks do not guarantee donor-disjoint splits.

## Why it exists

Training exposure to a counterpart cut ridge error about sixfold in one barcode-confirmed family and one near-identical-profile family. In a diagnostic on 204 reprocessed same-array pairs, exact matching found none while nearest-neighbour ranking placed the known partner first for all of them. Fixed thresholds missed copies that ranking found. The accompanying paper is *Hidden reuse of DNA methylation arrays across public datasets can inflate apparent epigenetic clock accuracy* (preprint, version 2, on Research Square: https://doi.org/10.21203/rs.3.rs-11898022/v2).

## Install

From a source checkout:

```sh
python -m pip install -e .
```

For parquet support, use `python -m pip install -e ".[parquet]"`.

## Workflow

**1. Screen.** Matrices have CpGs as rows and samples as columns. Metadata tables are optional and indexed by sample, with columns `dataset`, `age` and `barcode` (for example `200134080018_R01C01`).

```sh
methylaudit audit --train train.csv --test test.csv --train-meta train_meta.csv --test-meta test_meta.csv --out audit-output
```

**2. Review.** `review_pairs.csv` includes every shared-barcode pair alongside profile matches, with each pair marked `unreviewed`. Barcode pairs outside the nearest matches have blank ranking fields. Check the pairs against barcodes, depositor records and SNP evidence, then edit their `evidence` and `disposition`.

**3. Split.**

```sh
methylaudit graph --records audit-output/records.csv --pairs audit-output/review_pairs.csv --out split-output
```

`masks.csv` holds the record selections and the integer columns `primary_group` and `candidate_group`. Pass one of them as `groups` to scikit-learn's `GroupKFold` to keep related records in one fold. These groups join records that share an array or a near-identical profile. They do not join different arrays of one donor, so add donor labels yourself if you have them.

To see step 3 alone, run the packaged example:

```sh
methylaudit graph --records examples/records.csv --pairs examples/pairs.csv --out example-output
```

## Python

```python
import pandas as pd
from methylaudit import audit

train = pd.DataFrame({"train_a": [0.1, 0.2, 0.4], "train_b": [0.9, 0.1, 0.3]}, index=["cg1", "cg2", "cg3"])
test = pd.DataFrame({"test_a": [0.1, 0.2, 0.4]}, index=train.index)
result = audit(train, test, min_joint=3)
print(result.matches[["best_train_id", "r", "margin", "is_mutual_nn"]])
```

`candidate_pairs(result)` returns the records and pairs tables, and `build_partitions(records, pairs)` returns the ledger, masks and checks.

## How to read the matches table

| Column | Meaning |
|---|---|
| `best_train_id`, `r`, `n_joint` | Nearest training record, its Pearson r, and the CpGs observed in both |
| `r_second`, `margin` | Next-best training r, and the gap to it |
| `reverse_rank`, `is_mutual_nn` | Rank of this record among all test records for its matched training record; rank 1 is mutual |
| `same_barcode` | Both records carry the same chip and position (needs the barcode column in both tables) |
| `snp_calls`, `snp_concordance`, `donor_evidence` | Agreement of rs control probes (needs them in both matrices) |
| `exact`, `is_copy` | Equal values; r above the threshold (0.9975 without age data) or equal values |

- Screen by rank and margin. `is_copy` applies a threshold only and flagged none of the 204 reprocessed copies above.
- Every record gets a nearest neighbour, whether or not a copy exists. A match is a candidate, not proof.
- Same array, same donor and similar profile are different kinds of evidence. SNP agreement concerns the donor and cannot show that two records are one array.
- The SNP thresholds are the study-defined ones of the paper, not a validated identity test.
- Unflagged records are not certified independent.

## Graph inputs

Records CSV (composite dataset and sample keys must be unique):

| Field | Meaning |
|---|---|
| `dataset_id` | Dataset identifier |
| `sample_id` | Sample identifier |
| `partition` | `train` or `bench` |

Pairs CSV:

| Field | Meaning |
|---|---|
| `dataset_a`, `sample_a` | First record key |
| `dataset_b`, `sample_b` | Second record key |
| `evidence` | `same_array`, `exact_profile`, `correlation_candidate`, or `unresolved` |
| `disposition` | `unreviewed`, `unresolved`, `different_donor`, or `same_donor_distinct` |

`primary` uses same-array and exact-profile edges; `candidate` also admits correlation candidates, subject to exclusions. `within` selects benchmark representatives; `combined` also excludes components connected to training; `first` and `last` select by composite-key order.

## Run time and memory

| Training × evaluation records | CpGs | Missing values | Seconds, median (range) | Peak memory, GB |
| --- | --- | --- | --- | --- |
| 1,000 × 1,000 | 5,000 | none | 2 (1–2) | 0.2 |
| 7,419 × 10,006 | 5,000 | none | 48 (19–60) | 1.2 |
| 7,419 × 10,006 | 5,000 | 2% | 200 (53–217) | 2.0 |
| 2,000 × 2,000 | 70,110 | none | 66 (30–87) | 3.5 |
| 2,000 × 2,000 | 70,110 | 2% | 115 (65–198) | 4.7 |

Three runs per row on a laptop (16 physical cores, 32 GB memory, CPU only) with random profiles and ordinary desktop programs open, hence the wide ranges. Times exclude reading the files; memory includes the matrices. Reproduce with `python benchmarks/runtime.py N_TRAIN N_TEST N_CPGS MISSING_FRACTION` (needs `psutil`). Screening on a few thousand CpGs is enough for a first pass.

## Tests

```sh
python -m pip install -e ".[test]"
python -m pytest tests -m "not slow"
```

## Citation

See [CITATION.cff](CITATION.cff). Preprint (version 2, Research Square): https://doi.org/10.21203/rs.3.rs-11898022/v2. Software archive of version 0.4.0: https://doi.org/10.5281/zenodo.25468488. Data and analysis archive: https://doi.org/10.5281/zenodo.24076744.

## License

GPL-3.0-only; see [LICENSE](LICENSE).
