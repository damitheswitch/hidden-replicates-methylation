# Changelog

## 0.5.0

**Changed defaults**

- Only CpGs observed in at least 90% of the records of every dataset enter the correlation. `cpg_call_rate=None` (`--cpg-call-rate 0`) gives the behaviour of 0.4.0, and with it the retrieval results reported in the paper are unchanged. Failed arrays do not count towards the call rate. `audit` warns when the filter removes over half of the CpGs or lacks dataset names, and when test records could not be screened.
- The threshold is fixed at 0.9975. Setting it from ages now needs `--calibrate`, at least 20 aged pairs in a bin and a chance rate below 0.5.
- SNP probes no longer enter the correlation.

**Neighbours and review**

- `neighbors.csv` and `reverse_neighbors.csv` list the ten nearest records in each direction. Shortlisted pairs are scored again in double precision, so results no longer change with block size or thread count.
- `review_pairs.csv` gives a `reason` for each pair. New reasons are `clear_margin` (a second test copy of one array) and `companion` (further training copies). Up to five matches are listed when a clear gap follows them.
- Pairs can be reviewed as `confirmed` or `rejected`; `--reviewed-only` uses confirmed pairs only. Group numbers no longer depend on row order.

**Donors and folds**

- `relationship_groups`, `check_folds`, `assign_folds` and the `methylaudit folds` command, with array, donor and source-family groups and an explicit unknown state. Placeholders such as `unknown` are not donors.
- Fold reports also count possible copies that cross folds because their pairs are unreviewed, conflicting donor evidence and records per fold.
- `split.json` says that it uses the threshold alone and names the kept records that still wait for review.

**Input and output**

- Input is refused if it holds infinite values, values outside [0, 1], repeated identifiers, text cells, text ages, metadata that match no sample, or if a named column does not exist. Identifiers are read as text.
- `run.json` records version, code hash, settings, input and output hashes, and review workload. Output folders must be new or empty. Files have the same bytes on Windows and Linux.
- Command-line errors are one line with exit status 2; `--version` prints the version.
- `examples/end_to_end.py` runs the whole workflow on simulated data. Run times in the README are measured with this version, which is slower than 0.4.0.

## 0.4.0

- `audit` reports ranking evidence for every test record: `r_second`, `margin`, `reverse_rank` and `is_mutual_nn`.
- New barcode evidence: `parse_sentrix`, `shared_barcodes`, and a `same_barcode` column when both metadata tables have barcodes.
- New donor evidence: `snp_concordance` for rs control probes, added to the matches when both matrices contain them.
- `candidate_pairs` exports an audit as records and unreviewed pairs for `build_partitions`, including all shared-barcode pairs even when the profiles are not nearest neighbours.
- Masks carry integer `primary_group` and `candidate_group` labels for grouped cross-validation.
- New `methylaudit audit` command. The earlier form without a subcommand still works.
- New run-time and validation scripts in `benchmarks/`.
- The correlation scores, the threshold rule and the `is_copy` column are unchanged from 0.3.0.

## 0.3.0

- Prepare the repository and package metadata for public release.
- Update documentation and package docstrings. No algorithm changes from 0.2.2.
- Set the runtime version metadata to 0.3.0.
