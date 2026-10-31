# Accession-disjoint is not record-disjoint

Code, summary results and manuscript source for *"Accession-disjoint is not record-disjoint: hidden replicates in public DNA methylation data and the MAPLE epigenetic clock"* (Imad Charradi, School of Artificial Intelligence, Xidian University).

Epigenetic clocks are trained and evaluated on pooled public methylation data, and an external cohort is usually taken to be independent of the training data when it has a different accession number. We audited the training pool and benchmark cohorts of MAPLE, a pairwise-learning clock, at the level of individual profiles. In MAPLE's four public 450K test cohorts, 19 to 37% of samples have a training profile with correlation r >= 0.9975, and these matches share the chronological age of their counterpart in 99.9 to 100% of cases, against 3 to 6% below r = 0.995. Copies whose counterpart was used for fitting are predicted 1.1 to 1.3 years more accurately than age-matched clean samples on the largest cohort, whereas copies whose counterpart was not seen show no advantage. The two copies of a record are rarely identical: their differences have the cohort-wide, probe-design-aligned structure that distinct normalizations of the same samples produce. Treated as found technical replicates, they show that the two copies of one record receive ages 1.19 years apart from an absolute-age network and 0.92 years apart from a retrained MAPLE model. MAPLE's decoder is additive to within 1e-4 of its variance, and the gain from pairwise learning is 0.15 years under equal early-stopping rules. A test of training on found replicates, with its success criterion fixed in advance, reduced copy disagreement by 13.8%, short of the 20% criterion. Record-level audits should accompany external evaluation of clocks, and found replicates provide a measurement of processing sensitivity that needs no new data.

The pipeline re-runs MAPLE's released code and checkpoint on public GEO data. No data are redistributed here; see [`data/README.md`](data/README.md).

## Layout

```
src/
  01_data/                   export of the MAPLE pool, duplicate groups, splits, GEO cohort parsing, EPIC cohort
  02_overlap_audit/          overlap step function, released model on copies vs clean, ewastools identity check
    kernels/w9p0/            Kaggle CPU kernel + R scripts for the ewastools check
  03_models/                 network arms (cp300, dp300, regulariser arms), ridge baselines, evaluation, bootstraps
    kernels/{v4_cfg,w5,w78}/ Kaggle GPU training kernels and workers
  04_mechanism/              decoder decomposition, pairing and label-shift experiments, offset scale, study labels
    kernels/{w7,w9,w10}/
  05_preprocessing_variants/ raw/SWAN/BMIQ/GMQN reprocessing, variant sensitivity
    kernels/w6/              Kaggle CPU kernel + R script (minfi, wateRmelon, GMQN)
  06_replicates/             found-replicate analysis, copy disagreement, replicate-trained elastic net, review checks
  07_figures/                the five figure scripts and shared style
results/                     small summary files (JSON/CSV) that the paper's numbers come from
paper/                       main.tex, references.bib, figures/*.pdf
data/README.md               how to obtain every input (the folder itself is git-ignored)
```

## Paper figures and tables

| Item | Script(s) | Result file(s) in `results/` |
|---|---|---|
| Fig 1 (schematic, no data) | `07_figures/fig1_schematic.py` | none |
| Fig 2a, identical-age rate by correlation bin | `02_overlap_audit/step_function_table.py`, plot by `07_figures/fig2_overlap.py` | `step_function.json` |
| Fig 2b, Table 1 (exposure split) | `06_replicates/w13_review_checks.py` (`exposure_split`) | `w13_review_checks.json` |
| Fig 2c (official validation split) | `03_models/w5_eval.py` | `w5_leak.json` |
| Fig 3a (type II minus type I residual) | `07_figures/fig3_copy_disagreement.py`; cross-check in `06_replicates/w12_found_replicates_pilot.py` | `w12_found_replicates_pilot.json` |
| Fig 3b, Table 3 (copy disagreement) | `06_replicates/w12_cd_bootstrap.py` | `w12_cd_bootstrap.json` |
| Fig 3c (copy A vs copy B scatter) | `07_figures/fig3_copy_disagreement.py` from `w5_val_preds.npz`, `w5_cohort_preds_*.npz` (made by `w5_eval.py`) | none (recomputed from predictions) |
| Table 2 (residual structure) | copies: `06_replicates/w12_found_replicates_pilot.py`; controls: `06_replicates/w13_review_checks.py` | `w12_found_replicates_pilot.json`, `w13_review_checks.json` |
| Fig 4a (decoder variance shares) | `04_mechanism/w3_anchor_rerun.py decoder`, `04_mechanism/w4_anchor_decomp.py` | `w4_decomp.csv`, `w4_anchor_estimators.csv` |
| Fig 4b (regularisers) | `03_models/w8_eval_B.py` | `w8_metrics_B.json`, `w8_bootstrap_B.json` |
| Fig 4c (pairing on external cohorts) | `04_mechanism/w10_pairing_eval.py` | `w10_pairing_bootstrap.json` |
| Fig 4d (label-shift dose response, tau) | `04_mechanism/w10_pairing_eval.py`, `04_mechanism/w10_offset_scale.py` (adds to the file made by `05_preprocessing_variants/w10_frontier.py`) | `w10_pairing_metrics.json`, `w10_frontier.json` |
| Fig 5a (variant spread) | `05_preprocessing_variants/w6_eval.py`, `03_models/w8_eval_B.py` | `w6_sensitivity.csv`, `w8_sens_B.csv` |
| Fig 5b,c (replicate-trained elastic net) | `06_replicates/w12_r2_replicate_enet.py` (R2 and R2b) | `w12_r2_replicate_enet.json`, `w12_r2b_replicate_enet.json` |

Other numbers quoted in the text:

| Quantity | Script | Result file(s) |
|---|---|---|
| duplicate groups (8,799 groups, 4,548 edges) | `01_data/dup_groups.py` | `dup_groups_stats.json` |
| released checkpoint on copies vs clean samples | `02_overlap_audit/overlap_effect.py` | `overlap_effect.json`, `ext_rules_metrics_mi.json` |
| cp300 minus dp300 on copies vs clean samples | `02_overlap_audit/w11_infl.py` | `w11_overlap_inflation.json`, `.csv` |
| independent identity check (ewastools) | `02_overlap_audit/w9_dupqc.py` | `w9_dupqc_concordance.json` |
| patience-100 gap, ridge A1 vs networks | `03_models/assemble_preds.py`, `analyze.py` | `bootstrap_ci.json` |
| 5-seed gap and seed-matched differences | `03_models/w5_eval.py`, `w5_bootstrap_B.py` | `w5_metrics.json`, `w5_bootstrap.json`, `w5_bootstrap_B.json` |
| partner choice (three seeds; two-seed ensembles) | `03_models/w74_eval.py`; `04_mechanism/w10_pairing_eval.py` | `w74_metrics.json`; `w10_pairing_metrics.json` |
| within-study pair fraction, pseudo-batches | `04_mechanism/w7_local.py`, `w7_pseudobatch.py`, `size_based_same_study_fraction.py`; labels from `w7_pass2_local.py`, `w7_pass2_eval.py` | `w7_pair_stats.json`, `w7_pseudobatch_stats.json`, `size_based_same_study_fraction.json`, `w7_diag.json`, `w7_pass2_report.json` |
| label-shift runs | `04_mechanism/w9_labelshift_eval.py` | `w9_labelshift_metrics.json`, `w9_labelshift_bootstrap.json` |
| preprocessing variants, G3 gate | `05_preprocessing_variants/w6_eval.py` | `w6_metrics.csv`, `w6_bootstrap.json`, `w6_g3.json` |
| cohort parsing / imputation report | `01_data/w3_meanimp_build.py` | `wave3_impute_report.json` |

## Running the pipeline

All commands run from the repository root. `DATA_DIR` (default `./data`) points at the inputs described in `data/README.md`.

```bash
pip install -r requirements.txt
export DATA_DIR=$PWD/data

# 1. Data (local CPU)
python src/01_data/export_npz.py              # flat arrays from MAPLE's epiAge_traindata.npz
python src/01_data/dup_groups.py              # v7/dup_groups.csv
python src/01_data/make_splits.py             # splits.json, inner_split.json
python src/01_data/make_gse72680_maps.py
python src/01_data/w3_meanimp_build.py        # cohorts_mi/ for GSE55763, 87571, 210254, 72680, 40279
python src/01_data/w6_prep_gse210255.py meta  # EPIC cohort GSE210255

# 2. Linear baselines (local CPU)
python src/03_models/arm_ridge.py             # ridge A1/A2, about 35 min
python src/03_models/fix_a2_coef.py
python src/03_models/arm_b2.py                # elastic-net baseline, only loaded by w3_ext_rerun.py

# 3. Network arms (Kaggle GPU). Push the kernels in src/03_models/kernels/{v4_cfg,w5,w78} and
#    src/04_mechanism/kernels/{w9,w10}, then download the outputs as listed in data/README.md section 6.

# 4. Evaluation of the arms (local CPU)
python src/03_models/w3_ext_rerun.py          # model predictions on the cohorts (cohorts_mi/*_preds.npz)
python src/03_models/w5_eval.py               # 5-seed metrics, leakage check, w5_*_preds.npz
python src/03_models/w5_bootstrap_B.py
python src/03_models/assemble_preds.py && python src/03_models/analyze.py
python src/03_models/w74_eval.py

# 5. Overlap audit
python src/02_overlap_audit/step_function_table.py
python src/02_overlap_audit/overlap_effect.py
python src/02_overlap_audit/w11_infl.py
#    Kaggle CPU: push src/02_overlap_audit/kernels/w9p0, download to v7b/kernel_out_w9_p0, then
python src/02_overlap_audit/w9_dupqc.py

# 6. Preprocessing variants
#    Kaggle CPU: push src/05_preprocessing_variants/kernels/w6 once per cohort (GSE87571, GSE210254),
#    download each output to v7b/w6_idat/<GSE>/, then
python src/05_preprocessing_variants/w6_eval.py
python src/05_preprocessing_variants/w9_sens_dir.py
python src/05_preprocessing_variants/w10_frontier.py
python src/03_models/w8_stage2_cfg.py kernel_out_w78v4   # builds the stage-2 regulariser config
python src/03_models/w8_eval_B.py                        # needs the w6 outputs above

# 7. Mechanism
python src/04_mechanism/w3_anchor_rerun.py decoder
python src/04_mechanism/w4_anchor_decomp.py
python src/04_mechanism/size_based_same_study_fraction.py
#    Series labels (approximate; see data/README.md section 5): inventory, then pass 1 on Kaggle CPU
#    (push src/04_mechanism/kernels/w7, download to v7b/kernel_out_w7), then pass 2 locally.
python src/04_mechanism/ewas_inventory.py
python src/04_mechanism/w7_pass2_local.py && python src/04_mechanism/w7_pass2_eval.py
python src/04_mechanism/w7_pseudobatch.py
cp data/v7b/kernel_out_w7v2_local/w7_labels.csv data/v7b/w7_labels.csv
python src/04_mechanism/w7_local.py
python src/04_mechanism/w9_labelshift_eval.py
python src/04_mechanism/w10_pairing_eval.py
python src/04_mechanism/w10_offset_scale.py

# 8. Found replicates and review checks (local CPU only)
python src/06_replicates/w12_found_replicates_pilot.py
python src/06_replicates/w12_cd_bootstrap.py
python src/06_replicates/w12_r2_replicate_enet.py                      # R2, criterion fixed before the run, about 1.6 h (CV alpha dominates)
python src/06_replicates/w12_r2_replicate_enet.py --alpha 0.005663194931801593 --max-group 50 \
       --lams 0,100,300,1000,3000 --out w12_r2b_replicate_enet.json    # R2b, exploratory follow-up
python src/06_replicates/w13_review_checks.py

# 9. Figures -> paper/figures/
for f in src/07_figures/fig[1-5]_*.py; do python $f; done
```

Some scripts end with an optional comparison against earlier zero-filled runs that are not part of this release; they print a message and exit cleanly when those files are absent.

## Compute

| Stage | Where |
|---|---|
| training of cp300, dp300, regulariser, pairing, label-shift arms (`03_models/kernels`, `04_mechanism/kernels/{w9,w10}`) | Kaggle GPU (Tesla T4, one or two per session; torch 2.11.0+cu128) |
| R preprocessing of IDATs (`05_preprocessing_variants/kernels/w6`), ewastools check (`02_overlap_audit/kernels/w9p0`), study-label recovery pass 1 (`04_mechanism/kernels/w7`) | Kaggle CPU |
| everything else: data preparation, ridge, evaluation, bootstraps, decoder analysis, replicates, figures; study-label recovery pass 2 | local CPU (author's machine: 34 GB RAM; the largest arrays are the 3.2 GB pool and the cohort matrices) |

Local timings seen: ridge A1/A2 about 35 min, `w5_eval.py` about 9 min, R2 elastic net about 1.6 h.

## R packages

Used on Kaggle (R 4.6.1): minfi 1.58.0, wateRmelon 2.18.0, IlluminaHumanMethylation450kanno.ilmn12.hg19 0.6.1, IlluminaHumanMethylation450kmanifest 0.4.0, illuminaio 0.54.0, R.utils 2.13.0, gmqn 0.1.0 (GitHub `MengweiLi-project/gmqn`, commit 27e0fa4), ewastools 1.8.2 (GitHub `hhhh5/ewastools`), plus data.table, jsonlite, remotes, BiocManager, doParallel, foreach, mclust, RPMM (CRAN versions current at install time; not recorded). The kernels install them (`kernel.py` writes and runs the install script).

## Provenance and known gaps

- Three small data-preparation steps were originally done interactively and the code was not saved. They were reconstructed (`export_npz.py`, `make_splits.py`, `make_gse72680_maps.py`) and each output was checked to be identical to the file used for the paper. The same holds for `size_based_same_study_fraction.py` (reproduces the 2.8% in the text).
- Not traced to a script: `meta_all_450k_reconstructed.tsv` (EWAS Data Hub sample metadata for study-label recovery); the Kaggle job lists for the W5 seeds 2 to 4 and the W7.4/W7.8 runs (only the last version of each config survives; formats are shown by the included configs); `GPL13534_full.txt` and the GEO downloads (manual downloads, see `data/README.md`); the comparison with MAPLE's reported errors (1.45 vs 4.14 years in the introduction, "within 0.37 years" in Results), which is arithmetic on `w6_metrics.csv` and MAPLE's Supplementary Table MOESM8 and has no script.
- `w6_preprocess.R` is the final, batched revision (needed for the EPIC cohort); the 450K cohorts were processed with an earlier revision whose per-sample operations are the same.
- Outputs of selected scripts were re-run from the original intermediate files and compared with the stored results: `step_function_table.py`, `overlap_effect.py`, `w11_infl.py`, `w12_found_replicates_pilot.py`, `w12_cd_bootstrap.py`, `w13_review_checks.py` and the plotted values of Figs 2 to 5 reproduce exactly. The training and Kaggle steps were not re-run.

## License

GPL-3.0 (see [`LICENSE`](LICENSE)). Several files in `src/03_models/` (`maple_arms.py`, `w5_arms.py`, `w7_arms.py`, `w8_arms.py`) adapt MAPLE's training code (https://github.com/Drizzle-Zhang/MAPLE, GPL-3.0), so the repository as a whole is released under the same licence.
