# methylaudit

methylaudit finds records in DNA methylation datasets that share a source (reused arrays, reprocessed copies, repeat measurements) and turns reviewed relationship evidence into relationship-aware training and evaluation splits. It returns candidates for review; it does not decide reuse or donor identity, and its masks do not guarantee donor-disjoint splits.

## Why it exists

Training exposure to a counterpart cut ridge error about sixfold in one barcode-confirmed family and one near-identical-profile family. In a diagnostic on 204 reprocessed same-array pairs, exact matching found none while nearest-neighbour ranking placed the known partner first for all of them. Fixed thresholds missed copies that ranking found. The accompanying paper is *Hidden reuse of DNA methylation arrays across public datasets can inflate apparent epigenetic clock accuracy* (preprint, version 1, on Research Square: https://doi.org/10.21203/rs.3.rs-11898022/v1).

## Install

From a source checkout:

```sh
python -m pip install -e .
```

For parquet support, use `python -m pip install -e ".[parquet]"`.

## Quick start

From the repository root, run the graph example with a new output directory:

```sh
methylaudit graph --records examples/records.csv --pairs examples/pairs.csv --out example-output
```

`ledger.csv` records the input evidence and policy flags; `masks.csv` contains record-level selections; `checks.json` reports graph checks and scope.

The Python audit interface finds the nearest training profile for each evaluation profile. Matrices have CpGs as rows and samples as columns:

```python
import pandas as pd
from methylaudit import audit

train = pd.DataFrame({"train_a": [0.1, 0.2, 0.4]}, index=["cg1", "cg2", "cg3"])
test = pd.DataFrame({"test_a": [0.1, 0.2, 0.4]}, index=train.index)
result = audit(train, test, min_joint=3)
print(result.matches[["best_train_id", "is_copy"]])
```

## Input formats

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

## How to read the output

- A flag, including the historical `is_copy` field, is a same-source candidate, not proof of reuse.
- Same array, same donor and similar profile are different evidence types.
- Unflagged records are not certified independent.
- `primary` uses same-array and exact-profile edges; `candidate` also admits correlation candidates, subject to exclusions.
- `within` selects benchmark representatives; `combined` also excludes components connected to training; `first` and `last` select by composite-key order.

## Tests

```sh
python -m pytest tests -m "not slow"
```

## Citation

See [CITATION.cff](CITATION.cff). Preprint (version 1, Research Square): https://doi.org/10.21203/rs.3.rs-11898022/v1. Software archive: https://doi.org/10.5281/zenodo.24075801. Data and analysis archive: https://doi.org/10.5281/zenodo.24076744.

## License

GPL-3.0-only; see [LICENSE](LICENSE).
