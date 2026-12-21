# Changelog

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
