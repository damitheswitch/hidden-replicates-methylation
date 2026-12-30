# Simulated example | Donor separation across folds

**No listed donor group crosses folds.** The check covers documented relationships and listed candidates only.
Missing links can remain. Unknown donor status limits what the check can establish.

## Original training and evaluation split

| Measure | Count |
|---|---:|
| Training records | 120 |
| Evaluation records | 60 |
| Evaluation records sharing a primary array group with training | 10 / 60 |
| Listed pairs across supplied data | 26 |
| Pairs marked confirmed | 10 |
| Pairs marked same donor, distinct arrays | 5 |
| Pairs marked rejected or different donor | 11 |
| Unreviewed or unresolved pairs | 0 |

Primary array groups join accepted same-array and exact-profile evidence and confirmed pairs.
A group can contain several records. The pair counts include any supplied within-partition links.

## Supplied folds

| Measure | Count |
|---|---:|
| Folds | 5 |
| Records per fold, smallest to largest | 36, 36, 36, 36, 36 |
| Documented donor groups crossing folds | 0 |
| Additional candidate groups crossing folds | 0 |
| Records with unknown donor status | 150 / 180 |
| Records with conflicting donor evidence | 0 |

## Methods draft

We used methylaudit 0.5.0 with the primary grouping policy. Of 60 evaluation
records, 10 shared an array group with training. Across 5 folds, 0 documented
donor groups and 0 additional candidate groups crossed folds. Donor status was
unknown for 150 of 180 records. There were 0 pending pairs
and 0 records with conflicting donor evidence.

Add the data sources, screening settings, review evidence, treatment of unresolved links
and performance comparison before publication. This summary does not estimate accuracy.
