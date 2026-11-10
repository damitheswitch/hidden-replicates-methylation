# methylaudit vs baseline copy detectors

Script: `bench.py` (`synth --N --seed`, `real`, `summarize`). Raw output: `results/run_*.json`, `results/metrics_long.csv`, `results/perf.csv`, `results/run_log.txt`. Big intermediates go to `BENCH_WORK` (default `benchmarks/_work`, gitignored).

## Setup

* Pool: `v7b/npz_X.npy` (11,313 profiles x 70,110 CpGs), ages `npz_y.npy`.
* **N = n_train + n_test** (balanced halves). Train = random pool rows. Test = 30% planted copies (6 types x 5% of n_test, sources drawn from train, copy keeps source age) + 70% real negatives from pool rows not in train (half "random", half "hard" = highest max-r to train).
* Copy types: `exact`; `qnorm` (per-profile quantile-normalised to the mean sorted profile of 200 other pool samples); `bmiq_like`; `noise_0.01/0.03/0.05` (Gaussian on beta, clipped to [0,1]).
* **`bmiq_like` is a proxy.** No 450K manifest with probe types exists in `v7/geo/` (only a header-description xlsx), so a random fixed 65% of probes stand in for type II: M-value compressed (x0.85) and shifted (+0.35), plus N(0,0.005) noise.
* Negatives must have max r to train < 0.995 (see caveat 1).
* Methods: fixed cutoff r > 0.99 / 0.995 / 0.999; `hash_exact` (blake2b of float32 row), `hash_round3` (same after rounding to 3 decimals); `doppelgangR_like`; `methylaudit` (same calls as `audit()` without the DataFrame wrapper; checked to give identical flags to `audit()` at N=1k); `methylaudit_noage` (no age metadata, so no calibration, falls back to r >= 0.9975 or exact).
* **doppelgangR is "doppelgangR-like".** `Rscript` is not installed on this machine, so Bioconductor was not attempted. Implementation: Fisher-z (arctanh) of the test x train Pearson matrix, robust centre/scale (median, 1.4826 MAD) estimated from a 500-column subsample per row chunk, a test sample is flagged if its largest pair z exceeds centre + k*scale with k = one-sided Bonferroni normal quantile at p = 0.5/n_pairs. It is not the package: no per-dataset handling, no smoking-gun test, all CpGs used.
* ewastools-style genotype check: out of scope, not run.
* Seeds: 3 for N=1k and 5k, 1 for N=10k. Pilot (N=1k, seed 0) passed: all methods ran.

## F1 by copy type (N = 5,000, mean of 3 seeds; precision uses all negatives of that run)

| method | exact | qnorm | bmiq_like | noise 0.01 | noise 0.03 | noise 0.05 | all copies |
|---|---|---|---|---|---|---|---|
| fixed r>0.99 | 0.132 | 0.127 | 0.132 | 0.132 | 0.132 | 0.122 | 0.470 |
| fixed r>0.995 | 1.000 | 0.957 | 0.984 | 1.000 | 0.984 | 0.000 | 0.894 |
| fixed r>0.999 | 1.000 | 0.613 | 0.000 | 1.000 | 0.000 | 0.000 | 0.579 |
| hash exact | 1.000 | 0 | 0 | 0 | 0 | 0 | 0.286 |
| hash round3 | 1.000 | 0 | 0 | 0 | 0 | 0 | 0.286 |
| doppelgangR-like | 1.000 | 0.011 | 0 | 0 | 0 | 0 | 0.287 |
| **methylaudit** | 1.000 | 0.957 | 0.984 | 1.000 | 0.984 | 0.000 | 0.894 |
| methylaudit, no ages | 1.000 | 0.862 | 0.243 | 1.000 | 0.077 | 0.000 | 0.657 |

All-copies F1 at N=1k / 5k / 10k: methylaudit 0.896 / 0.894 / 0.897; fixed 0.995 identical; fixed 0.99 0.475 / 0.470 / 0.479; fixed 0.999 0.580 / 0.579 / 0.585. Seed SD of all-copies F1 is 0.002 to 0.003 for methylaudit and fixed 0.995.

All-copies precision / recall at N=5k: fixed 0.99 0.309 / 0.979 (FPR 100% on hard negatives, 88% on random); fixed 0.995, fixed 0.999, hashes, doppelgangR-like, methylaudit: precision 1.000, recall 0.809 / 0.407 / 0.167 / 0.168 / 0.809. methylaudit calibrated its threshold to 0.995 in 6 of 7 synthetic runs and 0.9955 in the other.

## Real labelled case: GSE87571 vs the full MAPLE pool (circular)

Queries: 729 GSE87571 samples vs 11,313 pool rows. Positives (266): audit r >= 0.9975 and |age diff| < 0.5. Negatives (300): audit r < 0.995. 163 samples in the grey zone are dropped.

| method | precision | recall | F1 |
|---|---|---|---|
| fixed 0.99 | 0.483 | 1.000 | 0.651 |
| fixed 0.995 | 1.000 | 1.000 | 1.000 |
| fixed 0.999 | 1.000 | 0.414 | 0.585 |
| hash (both) | n/a | 0 | 0 |
| doppelgangR-like | 1.000 | 0.192 | 0.322 |
| methylaudit | 1.000 | 1.000 | 1.000 |
| methylaudit, no ages | 1.000 | 1.000 | 1.000 |

**Circularity:** the labels are defined by the audit's own statistic (r and age agreement), so methylaudit and any cutoff in 0.9975 to 0.995 reproduce them by construction. This case shows only that the baselines disagree with the audit's definition, not that the audit is right.

## Runtime and peak memory (method only, data loading excluded for time; peak working set of the whole process for memory)

Fixed cutoffs, methylaudit and doppelgangR-like all do one train x test GEMM over 70,110 CpGs, so they cost about the same.

| method | N=1k s / GB | N=5k s / GB | N=10k s / GB | real (11.9k) s / GB |
|---|---|---|---|---|
| fixed cutoffs (3 at once) | 2.2 / 0.73 | 17.9 / 2.45 | 52.3 / 4.30 | 22.5 / 6.42 |
| hash | 1.7 / 0.29 | 10.8 / 1.34 | 15.4 / 2.65 | 15.4 / 3.14 |
| doppelgangR-like | 3.5 / 0.75 | 22.2 / 2.47 | 53.7 / 4.32 | 17.5 / 6.43 |
| methylaudit | 2.8 / 0.73 | 24.1 / 2.45 | 50.4 / 4.30 | 19.9 / 6.42 |

Times are one run on a 22-thread CPU and are noisy at this scale (the 5k and real timings are not monotone in size). Memory includes the arrays held in the process (about 2.7 GB for the real case's pool). Hashing is cheaper only because it skips the GEMM.

## Caveats

1. **Negative ceiling.** Pool samples with max r >= 0.995 to the reference were excluded because they cannot be labelled (they may be real hidden replicates; the pool has thousands). This is what lets fixed 0.995 reach zero false positives, and it is why methylaudit's age calibration lands exactly on 0.995. The tie between methylaudit and fixed 0.995 is therefore partly built into the design. Fixed 0.99 is the only cutoff that sees confusable negatives (r 0.99 to 0.995 are common among unrelated pool samples, median max-r of random negatives 0.992 to 0.993).
2. methylaudit uses ages; the other baselines do not. Without ages it is a 0.9975 cutoff plus exact match.
3. `bmiq_like` is a random-probe proxy; real BMIQ effects are probe-design aligned and may differ.
4. The pool is mostly blood 450K, so unrelated profiles correlate at 0.99+; results for other tissues or platforms are untested.
5. The F1 for copy types uses precision against all negatives, so per-type F1 values share one FP count.
6. noise 0.05 copies (r about 0.99) are missed by every method that has acceptable precision; they sit inside the negative r range.

## Verdict

methylaudit matches the best fixed cutoff (0.995) on every copy type and beats cutoffs 0.99 (false positives) and 0.999 (misses qnorm, BMIQ-like and noisy copies), exact hashing and the doppelgangR-like test (both only catch exact copies; the Gaussian z null breaks down because all 70k-CpG profiles correlate highly). It does not beat a well-chosen fixed cutoff in accuracy here; its advantage is choosing that cutoff from age concordance rather than by hand, and that edge depends on age metadata and on a data design that favours the 0.995 cutoff. No method detects noise 0.05 copies. Hashing is the cheapest.

---

# Follow-up: real hard negatives (`bench_hardneg.py`)

Reason: caveat 1 above. Synthetic negatives were capped at r<0.995, which built in the tie between methylaudit and fixed 0.995. Here the negatives are real samples of distinct individuals at high r. Outputs: `results/hardneg_pilot.json`, `results/hardneg_all.json`, `results/hardneg_rows_*.csv`. Run: `python benchmarks/bench_hardneg.py pilot|all`.

## Design

* Collections: 5 MAPLE 450K cohorts, EPIC GSE210255, and the CAB look-alike band (table only). 3 seeds per cohort (random R/Q split, planting); metrics are means over seeds.
* Cohort split into reference R and queries Q (about half each). Real pairs with r>=0.9975 and age gap >2 y are put on opposite sides, so they become R-Q nearest neighbours. Nothing is transformed.
* **Hard negative:** natural Q sample whose best R match has r>=0.995 and |age gap|>2 y. **Easy negative:** r<0.995. **Ambiguous** (r>=0.995, gap<=2 y, possible duplicate or twin): unlabelled, but kept in the query set and in the calibration curve, as the tool would see it.
* **Positives:** planted copies of R samples (the bench.py transforms: exact, qnorm, bmiq_like, noise 0.01/0.03/0.05, source age kept), with 6k about equal to the hard-negative count; for EPIC also 100 real exact copies of MAPLE-pool rows (sim.npz best_r>=0.99999, same age).
* **CAB (no betas, r-based methods only):** `w11_cab_bestmatch.parquet`, r_any. Negatives: 34 unordered pairs with r in [0.9975,0.9995) and |dage|>2. Positives: exact cross-accession pairs (r>=0.9999, |dage|<0.5, includes GSE111629<->GSE72773), capped at 100.
* methylaudit calibrates on each collection's own curve (all rows). `methylaudit_platform` calibrates on the pooled curve of the 5 450K cohorts. Fixed cutoffs use r>=c. Hash and doppelgangR-like follow bench.py (round3 and the CAB case differ: hashes compare the best-match pair only; neither is run on CAB).
* Pilot (GSE55763 + GSE210255): GO, 576 / 346 positives and 572 / 244 hard negatives (seed 0).

## Hard negatives are mostly in 0.995 to 0.9975

Mean hard negatives per seed by r band: GSE55763 552 (0.995-0.9975) + 6 (0.9975-0.999); GSE87571 115; GSE72680 138; GSE40279 39 (all 0.995-0.9975); **GSE210254 0** (max within-cohort r 0.9947, so no hard negatives); EPIC 101 + 140 (0.9975-0.999) + 1 (0.999-0.9995); CAB 10 + 1.3 per 34 pairs after dedup, i.e. 0.9975-0.9995 by construction.

## F1 with hard negatives only (headline), mean of 3 seeds

| method | 450K (5 cohorts) | EPIC GSE210255 | CAB band | pooled beta | 
|---|---|---|---|---|
| fixed 0.995 | 0.598 | 0.682 | 0.855 | 0.620 |
| fixed 0.9975 | 0.705 | 0.692 | 0.855 | 0.700 |
| fixed 0.999 | 0.651 | 0.766 | 0.980 | 0.685 |
| fixed 0.9995 | 0.632 | 0.749 | 1.000 | 0.667 |
| hash exact / round3 | 0.286 | 0.581 | n/a | 0.380 |
| doppelgangR-like | 0.669 | 0.736 | n/a | 0.690 |
| methylaudit (per collection) | **0.720** | **0.762** | 1.000 | **0.732** |
| methylaudit (per platform) | 0.659 | 0.762 | 1.000 | 0.689 |

Per 450K cohort, methylaudit F1: GSE55763 0.662, GSE87571 0.667, GSE72680 0.906, GSE40279 0.723 (GSE210254 has no hard negatives; its 0.909 uses easy negatives only). Pooled including CAB (r-based methods): methylaudit 0.740, fixed 0.9975 0.705, fixed 0.999 0.695, fixed 0.9995 0.677, fixed 0.995 0.625.

**Recall caps F1.** About half of the planted copies (bmiq_like, noise 0.03, noise 0.05) have r below 0.998 and are missed by every method that has acceptable precision, so F1 stays about 0.65-0.75. On the copies that are detectable at all (exact, qnorm, noise 0.01, real exact; `f1_hard_core`): pooled beta methylaudit 0.989, fixed 0.9975 0.900, fixed 0.999 0.982, fixed 0.9995 0.961, doppelgangR-like 0.969, fixed 0.995 0.550. Precision/recall, `f1_all` (hard + easy negatives) and recall by copy type are in the JSON.

## False positives on real hard negatives (mean per seed; totals over 450K cohorts in the 450K column)

| method | 450K | EPIC | CAB (34) | pooled beta |
|---|---|---|---|---|
| fixed 0.995 | 851 | 242 | 34 | 1092 |
| fixed 0.9975 | 6.3 | 141 | 34 | 147 |
| fixed 0.999 | 0 | 1 | 4 | 1 |
| fixed 0.9995, hashes | 0 | 0 | 0 | 0 |
| doppelgangR-like | 1 | 32 | n/a | 33 |
| methylaudit (per collection) | 1 | 0.7 | 0 | 1.7 |

## Calibrated thresholds

Per-collection methylaudit thresholds: GSE210254 0.997, GSE72680 0.997, GSE87571 0.9975-0.998, GSE40279 0.996-0.999, GSE55763 0.9985, EPIC 0.999-0.9995, CAB 0.9995. Per-platform (pooled 450K) 0.9985 for all 450K cohorts, which is too strict for cohorts whose own curve is clean (GSE72680 F1 0.906 vs 0.654). So the per-collection calibration matters, and a single fixed value does not transfer: the best fixed cutoff is 0.9975 for 450K, 0.999 for EPIC and 0.9995 for CAB, whereas the fixed 0.995 gives 0.6 to 0.85 precision at best.

## Caveats

1. Labels use age (gap>2 y = distinct), and methylaudit calibrates on age concordance, so negatives with a large gap are guaranteed discordant. Mitigation: ambiguous rows stay in the curve. Residual advantage for methylaudit remains and was not removed.
2. Negatives with gap<=2 y at r>=0.995 are unlabelled, so real within-cohort duplicates are neither rewarded nor penalised. Hard negatives are 0.995-0.9975 dominated except EPIC and CAB, so the 0.9975-0.9995 region rests on EPIC (141 per seed, many from the same individuals' neighbours) and 34 CAB pairs.
3. Hard negatives overlap across seeds (same pairs). Counts are per-seed means, not independent samples. Pooled metrics sum collections of very different size (GSE55763 and EPIC dominate).
4. CAB positives are defined by r>=0.9999 and CAB negatives by band, so fixed cutoffs between 0.9975 and 0.9995 behave as constructed; only the choice of cutoff is informative. CAB has no planted copies and no hash/doppelgangR-like results.
5. Planted types bmiq_like and noise 0.03/0.05 are not detectable at these r levels; `f1_hard_core` removes them.
6. doppelgangR-like and the bmiq_like proxy are as in bench.py; hash round3 uses the best-match pair only.

## Verdict

With real hard negatives methylaudit no longer ties a fixed cutoff, and the reason is not the 0.995 ceiling: the best fixed cutoff differs per platform (0.9975, 0.999, 0.9995), fixed 0.995 and 0.9975 produce hundreds of false positives, and methylaudit's per-collection calibration lands near the best cutoff in each (1.0 to 1.7 false positives per seed in total, versus 6 to 147 for fixed 0.9975). Its edge over the best single fixed cutoff in F1 is small (pooled 0.732 vs 0.700, core copies 0.989 vs 0.982 for 0.999) and age-dependent. Calibrating on a pooled platform curve is worse (0.689). Caveat 1 (age used in both label and calibration) is not removed.
