# Reporting array reuse in methylation prediction studies

Proposed checklist for authors and reviewers · version 0.1

Use this alongside [REFORMS](https://pmc.ncbi.nlm.nih.gov/articles/PMC11092361/), especially its guidance on dependent observations. This is a project proposal without external endorsement. It applies with any screening tool. Give a value, an explicit unknown with the reason, or an explanation of why an item does not apply. Include a table or file reference for each answer.

## What to report

| Item | Minimum information |
|---|---|
| 1 · Prediction target | Outcome and unit of independence. Specify whether the intended use concerns a new array, person, time point or study. |
| 2 · Partitions | Cohorts, accessions, platforms, counts and role of each split. Include pretraining, tuning and checkpoint selection if relevant. Mark unavailable membership explicitly. |
| 3 · Coverage | For each comparison, give total, eligible, screened and excluded records with reasons. Specify whether the search also covered pairs within each partition. |
| 4 · Screen | Panel, shared CpGs, missingness, processing, thresholds, neighbours, direction, versions and any use of ages or labels in choosing settings. |
| 5 · Evidence | State how reviewers distinguished same array, same donor on a different array and unrelated profiles. Give barcode and metadata coverage, conflicting evidence, blinding and rules for disagreements. |
| 6 · Counts | Report candidate pairs, confirmed pairs, same-donor distinct pairs, rejected and pending pairs. Separately count unique evaluation records linked to training over the number screened. Provide both primary and broader candidate counts if used. |
| 7 · Action | Define group construction, transitive connections, removals or reassignment, handling of uncertain links, and train sizes before and after. Describe fold-local preprocessing, tuning and stopping. |
| 8 · Verification | Name the grouping level, fold counts and sizes, documented group crossings, additional candidate crossings, and records with unknown or conflicting donor status. Explain any allowed crossings. |
| 9 · Consequences | On the same evaluation records where possible, give before and after errors, the signed difference, uncertainty unit and what was held fixed. If no predictor was fitted, say so. Never infer a performance change from a link count. |
| 10 · Reproduction | Provide the software version or commit, settings and seeds, a privacy-reviewed summary or ledger, fold checks and code. State which resources cannot be shared. |

A pair can be linked to several other pairs. Compute record percentages from unique records and declare the denominator. Candidate matches require review. Absence of detected crossings covers only relationships the audit can observe.

## Adaptable Methods paragraph

> We screened [screened] of [eligible] evaluation records against [training count] training records across [sources] using [tool, version, settings]. We defined independence at the [unit] level. We reviewed [pairs] candidate pairs using [evidence]. [Records] evaluation records shared a confirmed array with training, [count] involved distinct arrays from the same donor and [count] remained uncertain. We handled unresolved links by [policy]. After [action], [count] documented groups and [count] additional candidate groups crossed [k] folds. Donor status was unknown for [records/total]. On [evaluation population], [metric] changed from [before] to [after], with uncertainty estimated by [method and unit]. [Location] provides the settings and checks.

## Generate a local summary

See the [simulated result](examples/donor_report.md). From a checkout with the project installed, use a new output directory and a new report filename.

```sh
python examples/end_to_end.py demo
python examples/report_folds.py demo/3_groups_and_folds.csv demo/2_reviewed_pairs.csv demo/summary.md --simulated
```

For your data, use the default primary grouping policy. Retain the original **train** and **bench** partition values, the donor metadata used for grouping and the **fold** column in the folds export. Supply the complete matching pair table, including unresolved links. Use the same package version at both steps.

```sh
python examples/report_folds.py folds.csv review_pairs.csv summary.md
```

The example recomputes primary groups and checks them against the supplied labels. It reports donor separation even if you assigned folds by another rule. It cannot verify that all links were supplied, or infer the original screening procedure. Keep the original audit and fold reports. A successful render only means a report was written. Inspect review flags and complete the missing checklist items before citing it. Do not publish raw record IDs without a separate privacy review.
