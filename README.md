# methylaudit 0.2.2

A research tool for evidence-aware auditing of methylation records across data partitions. Candidate similarity, exact-profile equality, reported array identity and donor evidence must remain distinct. Unflagged records are not certified independent. The current study reproduced the 65-series, 13-clock ComputAgeBench baseline; its graph scope includes 10,006 of 10,410 benchmark records. PhenoAgeV2 remains first under the studied policies. A controlled 222-pair, one-source-family ridge experiment observed a -3.387-year fitted-versus-withheld error contrast; this does not establish MAPLE pool identities or general prevalence. See the current manuscript and evidence record in the project workspace before citing any result.

The former project README and earlier manuscript are historical artifacts; they contain superseded interpretations and are preserved in `v9/paper_build_20261104_r2/README_before_consolidation.md` and the existing manuscript directories. Do not treat age agreement as independent identity truth.

# Evidence graph interface

`methylaudit graph --records records.csv --pairs pairs.csv --out NEW_DIRECTORY` creates a versioned pair ledger, joint train/benchmark component assignments, quarantine flags and first/last within and combined masks. The destination must not already exist. The Python interface is `methylaudit.build_partitions(records, pairs)`. Existing nearest-neighbor `audit` and its CLI remain available; its age-calibrated threshold flags candidates and is not independent identity verification. An unflagged record is not certified independent.

Records CSV fields: `dataset_id`, `sample_id`, `partition` (`train` or `bench`), with unique composite keys. Pair CSV fields: `dataset_a`, `sample_a`, `dataset_b`, `sample_b`, `evidence` (`same_array`, `exact_profile`, `correlation_candidate`, `unresolved`), `disposition` (`unreviewed`, `unresolved`, `different_donor`, `same_donor_distinct`). An unresolved disposition does not validate an edge. Contradicted and distinct-measurement donor edges are excluded; contradictory transitive components are quarantined. Barcode/same-array, exact-profile and donor evidence have different meanings. The caller must document how any exact-profile label was derived; in the supplied historical ledger it means maximum absolute difference below 10⁻⁶ on compared cached CpGs after dataset-mean imputation, not bitwise or physical-array identity. Pair connectivity does not establish truth. Input should include all scoped records; records outside the supplied scope are unassessed. `primary` uses same-array or exact-profile evidence, while `candidate` additionally includes correlation candidates. `combined` excludes benchmark records connected to any training record. `within` keeps one benchmark record per nonquarantined component. `first` and `last` use lexicographic composite keys.

The nearest-neighbor interface aligns CpG labels and checks shared feature count; its pairwise-complete mode excludes insufficient joint coverage. Approximate mean imputation is explicitly labeled and does not reconstruct observed joint coverage. Inputs must have unique feature identifiers and unique sample labels within a matrix; use composite keys when sample identifiers recur. Public data can be retrieved from the pinned ComputAge dataset revision recorded in `v9/continuation_20261104_r1/REPORT.md`; retain accession/sample provenance and validate hashes. Do not distribute credentials, SNP genotype calls, or raw identity-control matrices. This project retains its existing GPL-3.0 license; no new code was copied from the ComputAge package. Confirm any data redistribution rights separately.

Install: `python -m pip install -e .` (Python >=3.9, numpy and pandas; add `[parquet]` for parquet support). Run `python -m pytest tests -m "not slow"`. The checked-in two-record example below uses only invented identifiers.

Example (from the repository root):

```
methylaudit graph --records examples/records.csv --pairs examples/pairs.csv --out example-output
```

`ledger.csv` retains input evidence and explicit edge-policy flags. `masks.csv` includes all records and partition-specific flags. `checks.json` reports known contradictory components and path checks. These checks are conditional on the supplied evidence, not a claim that all relationships were tested. The matching API retains its historical `is_copy` field for compatibility: treat it as a candidate flag, not as independent proof. Package version: 0.2.2.

For explicit coverage reporting, pass `--total-benchmark-records N` or `benchmark_population_size=N`; `checks.json` then reports scoped and outside-scope record counts. Without a declared population size, outside scope is explicitly unknown. The program does not infer the identity status of outside-scope records.

## Pinned public input retrieval

The following downloads one public file, not the full dataset. Install `huggingface_hub`, then run:

```python
from huggingface_hub import hf_hub_download
from pathlib import Path
import hashlib
p = Path(hf_hub_download(repo_id="computage/computage_bench", repo_type="dataset",
    revision="3cf52681537b303a5b7e21df03a3ae0a94ed497e",
    filename="data/train/computage_train_data_GSE72773.parquet"))
h = hashlib.sha256()
with p.open("rb") as f:
    for block in iter(lambda: f.read(1024 * 1024), b""):
        h.update(block)
assert h.hexdigest() == "e372967630f266c31b96d6d980f6fa050d0ef2ee2934e3e3cc7f1a06aa0747b2"
print(p, h.hexdigest())
```

Other series and the benchmark's published checksum inventory are described in the pinned public repository and `v9/continuation_20261104_r1/kaggle_author/kernel.py`. Fetch and validate each required file individually. The package example does not require public data.

## Discovery versus partitioning and validation

`audit` and `best_matches` discover a single best training-profile candidate per evaluation record; they do not implement the historical B1 R4 reciprocal-best and margin rules. The default `audit` aligns CpGs, requires 1,000 joint observations, calibrates a correlation threshold from age agreement when possible, and flags observed joint values within 1e-6 as numerically near-equal. Age agreement is not independent identity evidence. Approximate mean imputation reports nominal rather than observed joint coverage. `graph` and `build_partitions` consume an existing labeled ledger; they do not discover pairs, extract barcodes, call SNPs, or verify labels.

The graph implementation was checked against all eight previously validated masks and has a long-chain regression test. The historical B1 R4 barcode-positive validation and the separate Horvath family control assess their own scripts only, not the nearest-neighbor package interface. Details and denominators are documented in the project manuscript supplement.

`historical_r4` accepts already globally imputed/raw-normalized and group-residualized matrices and applies the B1 reciprocal candidate and margin/floor rule. It does not compute global means, assemble groups, establish identity, or apply a universal raw-correlation threshold. The caller must preserve preprocessing and exclude comparisons within the same historical split/series group. It is distinct from `audit` and graph ledger partitioning; flags are not adjudicated truth.
