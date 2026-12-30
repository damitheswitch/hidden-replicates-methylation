# methylaudit

methylaudit finds records in DNA methylation datasets that share a source (reused arrays, reprocessed copies, repeat measurements) and turns reviewed relationship evidence into relationship-aware training and evaluation splits. It returns candidates for review; it does not decide reuse or donor identity. It keeps documented donors together across folds and counts the records whose donor is unknown.

## Why it exists

Training exposure to a counterpart cut ridge error about sixfold in one barcode-confirmed family and one near-identical-profile family. In a diagnostic on 204 reprocessed same-array pairs, exact matching found none while nearest-neighbour ranking placed the known partner first for all of them. (That search used every shared CpG and went in one direction. The call-rate filter below matters more in the other.) Fixed thresholds missed copies that ranking found. The accompanying paper is *Hidden reuse of DNA methylation arrays across public datasets can inflate apparent epigenetic clock accuracy* (preprint, version 2, on Research Square: https://doi.org/10.21203/rs.3.rs-11898022/v2).

## Report an audit

[Reporting checklist and Methods template](REPORTING.md) · [View a simulated result](examples/donor_report.md)

In the worked simulation, review distinguishes **10 reused arrays** from **5 distinct arrays from the same people**. After grouping, zero documented donor groups cross the five folds. Donor status remains unknown for 150 of 180 records. The [report example](examples/report_folds.py) writes aggregate counts without printing sample IDs.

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

**2. Review.** `review_pairs.csv` includes every shared-barcode pair alongside profile matches, with each pair marked `unreviewed`. Barcode pairs outside the nearest matches have blank ranking fields. Check the pairs against barcodes, depositor records and SNP evidence, then set `disposition`: `confirmed`, `rejected`, `different_donor` or `same_donor_distinct` (different arrays of one donor). `reason` says why a pair is listed:

| `reason` | Why the pair is listed |
|---|---|
| `same_record`, `shared_barcode` | Same dataset and sample key, or same chip and position |
| `mutual` | Each record is the other's nearest neighbour |
| `threshold` | Not mutual, but r reaches the threshold or the values are equal |
| `clear_margin` | Not mutual, but the nearest match stands clear of the other training records. Two test copies of one array look like this |
| `companion` | Another match that stands clear, or lies within 0.001 of the best match of a pair that shares a key or barcode, is equal, or reaches the threshold. Two training copies of one array look like this |

Matches stand clear when they come before the widest gap in the record's list of ten, that gap is at least 0.001, and there are at most five of them. If the widest gap comes after the fifth, only the nearest match can stand clear, by being at least 0.001 ahead of the second.

**Not every copy is listed.** Without a shared key or barcode, these can be missed:

- a copy that is not the nearest match of its test record. This happened to 3 of 204 known pairs in the hardest search below. `reverse_neighbors.csv`, which starts from the training records, can still show it;
- a second training copy that is much noisier than the first, so that the widest gap lies between them. `neighbors.csv` shows it;
- more than five training copies of one array: from the sixth on, some or most can be missed. `neighbors.csv` shows up to ten (`--top-k`);
- a second test copy whose nearest match is less than 0.001 ahead of the next record. `neighbors.csv` shows it.

`split.json` applies the threshold alone and keeps reprocessed copies in the test set. It names the kept records that still wait for review. Do not use it as the final split.

The output folder must be new or empty. `run.json` records the version, settings, file hashes and review workload.

**3. Split.**

```sh
methylaudit graph --records audit-output/records.csv --pairs audit-output/review_pairs.csv --out split-output
```

`masks.csv` holds the record selections and the integer columns `primary_group` and `candidate_group`. Pass one of them as `groups` to scikit-learn's `GroupKFold` to keep related records in one fold. These groups join records that share an array or a near-identical profile. `primary_group` uses shared barcodes, equal profiles and confirmed pairs; `candidate_group` also uses unreviewed profile matches. `--reviewed-only` restricts both to confirmed pairs.

**4. Keep donors together.** `groups.csv` holds three nested labels: `array_group`, `donor_group` and `source_family_group`. They use shared barcodes, equal profiles and pairs you marked `confirmed`. **They leave out unreviewed `correlation_candidate` pairs.** Donors come only from pairs reviewed as `same_donor_distinct` and from an optional `donor_id` column in the records table; entries such as `unknown` or `n/a` count as missing. Two further labels, `array_candidate_group` and `donor_candidate_group`, also join every pair not yet reviewed.

```sh
methylaudit folds --groups split-output/groups.csv --level donor --k 5 --out folds.csv
```

The command writes balanced folds and a report. If you have not reviewed the pairs, possible copies can land in different folds: the report counts them, prints `NOT SAFE YET` and the exit status is 3 (also when a groups file lacks the columns needed to count them). Review the pairs, or use `--level donor_candidate` to keep them together. The exit status is 1 if documented groups of the chosen level cross folds, and 0 if nothing listed does. With `--level array`, different arrays of one donor may cross; the report says how many donors do. Pairs that were never listed cannot be counted. To check folds you already have, add them as a column and pass `--fold-col`. The report always gives the number of records whose donor is unknown, because a pass covers documented relationships only. `audit` compares training with evaluation records, so links inside either table must come from metadata or pairs you add.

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

`candidate_pairs(result)` returns the records and pairs tables, `build_partitions(records, pairs)` returns the ledger, masks and checks, `relationship_groups(records, pairs)` returns the three group labels, and `check_folds(groups, fold)` tests a set of folds.

## How to read the matches table

| Column | Meaning |
|---|---|
| `best_train_id`, `r`, `n_joint` | Nearest training record, its Pearson r, and the CpGs observed in both |
| `r_second`, `margin` | Next-best training r, and the gap to it |
| `n_close` | Training records within 0.001 of the best match, including it; at most ten |
| `joint_fraction` | Share of the CpGs used that both records have |
| `same_record` | The same dataset and sample key is in both tables |
| `reverse_rank`, `is_mutual_nn` | Rank of this record among all test records for its matched training record; rank 1 is mutual |
| `same_barcode` | Both records carry the same chip and position (needs the barcode column in both tables) |
| `snp_calls`, `snp_concordance`, `donor_evidence` | Agreement of rs control probes (needs them in both matrices) |
| `exact`, `is_copy` | Equal values; r above the threshold (0.9975) or equal values |

- `neighbors.csv` lists the ten nearest training records of every query. Start from it and `review_pairs.csv`, not from the margin alone: when a record has two copies in training, both score alike and the margin is near zero. `n_close` above 1 does not prove that: in most blood datasets unrelated people are also this close.
- `is_copy` applies a threshold only. It flagged none of the 204 reprocessed copies above, and 24 with the call-rate filter.
- The threshold is fixed (`--threshold`). `--calibrate` sets it from the ages of the audited data instead, so do not use it in a validation.
- Only CpGs observed in at least 90% of the records of every dataset are used (`--cpg-call-rate`, 0 keeps all), because correlations over different CpGs are not comparable. In the hardest search on the paper's data (GSE125105 against all other series), the known partner came first for 201 of 204 records with the filter and for 185 without it. Name the datasets in the metadata so that each is checked. The rate is taken for each dataset within each table, so a few records in the test table count as a dataset of their own. Very small datasets with scattered gaps can remove many CpGs: `audit` warns when under half are left, names the dataset responsible, and stops below `--min-joint`. Failed arrays (under half the values of the median record of their dataset) do not count.
- `reverse_rank` depends on which evaluation records are submitted together.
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
| `donor_id` | Optional donor identifier |
| `donor_scope` | Optional study within which `donor_id` is unique; default is the dataset |
| `source_family` | Optional label for datasets from one source |

Pairs CSV:

| Field | Meaning |
|---|---|
| `dataset_a`, `sample_a` | First record key |
| `dataset_b`, `sample_b` | Second record key |
| `evidence` | `same_array`, `exact_profile`, `correlation_candidate`, or `unresolved` |
| `disposition` | `unreviewed`, `unresolved`, `confirmed`, `rejected`, `different_donor`, or `same_donor_distinct` |

`primary` uses same-array, exact-profile and confirmed edges; `candidate` also admits correlation candidates, subject to exclusions. `within` selects benchmark representatives; `combined` also excludes components connected to training; `first` and `last` select by composite-key order.

## Run time and memory

| Training × evaluation records | CpGs | Missing values | Seconds, median (range) | Peak memory, GB |
| --- | --- | --- | --- | --- |
| 1,000 × 1,000 | 5,000 | none | 1.7 (1.6–1.8) | 0.2 |
| 7,419 × 10,006 | 5,000 | none | 70 (65–76) | 1.5 |
| 7,419 × 10,006 | 5,000 | 2% | 132 (124–149) | 2.2 |
| 2,000 × 2,000 | 70,110 | none | 213 (192–218) | 4.2 |
| 2,000 × 2,000 | 70,110 | 2% | 378 (332–510) | 5.4 |

Version 0.5.0, five runs per row on a laptop (16 physical cores, 32 GB memory, CPU only) with random profiles. Each run started only when other programs used less than 20% of the processor. Times exclude reading the files; memory includes the matrices. Reproduce with `python benchmarks/runtime.py N_TRAIN N_TEST N_CPGS MISSING_FRACTION` (needs `psutil`). Screening on a few thousand CpGs is enough for a first pass.

## Tests

```sh
python -m pip install -e ".[test]"
python -m pytest tests -m "not slow"
```

## Citation

See [CITATION.cff](CITATION.cff). Preprint (version 2, Research Square): https://doi.org/10.21203/rs.3.rs-11898022/v2. Software archive of version 0.5.1 (packaging and metadata update to 0.5.0; computational behaviour unchanged): https://doi.org/10.5281/zenodo.25468488. Data and analysis archive: https://doi.org/10.5281/zenodo.24076744.

## License

GPL-3.0-only; see [LICENSE](LICENSE).
