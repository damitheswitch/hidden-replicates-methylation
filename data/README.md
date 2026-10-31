# data/

No data files are included in this repository. Everything below is public and has to be downloaded by you. The scripts find it through one variable:

```bash
export DATA_DIR=$PWD/data      # optional; this is the default (<repo>/data)
```

`DATA_DIR` mirrors the working tree of the original analysis. The folder names `v7` and `v7b` are historical and are kept because the scripts use them:

```
$DATA_DIR/
  MAPLE/       clone of the MAPLE repository (third-party code and release files), see section 1
  geo/         two GEO series matrices, see section 2
  v7/          duplicate-group outputs and the MAPLE supplementary table, see sections 3 and 5
  v7b/         main working directory: GEO downloads, Kaggle outputs, every script's inputs and outputs
```

Scripts write their outputs into `v7b/` (or `v7/` for the duplicate groups). The copies of the outputs behind the paper are in `../results/`.

## 1. MAPLE release (Drizzle-Zhang/MAPLE, commit 24bdbdd)

MAPLE's own source code is not redistributed here. Our scripts import its model classes (`models.CT`, `models.FC`, `utils.*`), so clone it at the commit used:

```bash
git clone https://github.com/Drizzle-Zhang/MAPLE.git data/MAPLE
git -C data/MAPLE checkout 24bdbdd        # full hash 24bdbdda85f59e58752d817464fabca61eb50559
```

Then download the two release files that MAPLE's README links on Google Drive:

| file | place at | note |
|---|---|---|
| preprocessed training data `epiAge_traindata.npz` (3.2 GB) | `data/MAPLE/train_dataset/epiAge_traindata.npz` | Drive file id `1krIh0JC8ejN8gnQpJIHrkqnmINdc9Iyg` (MAPLE README, "preprocessed training data") |
| model parameters archive (2.6 GB) | extract `Age_ckpt.pt` to `data/MAPLE/checkpoints/Age_ckpt.pt` | Drive file id `1cYjp4UqXEgM8QHV2p-qekoadW-37itH8` (MAPLE README, "model parameters") |

The Kaggle kernels download both files themselves with `gdown`.

## 2. GEO accessions

Download the files below and save them under the **local name** shown (the scripts expect these names). All are in `v7b/` unless stated otherwise. FTP paths are `https://ftp.ncbi.nlm.nih.gov/geo/series/GSExxxnnn/GSExxxxxx/{matrix,suppl,soft}/`.

| accession | role | GEO file | local name |
|---|---|---|---|
| GSE55763 | benchmark, 450K, n = 2,711 | `GSE55763_normalized_betas.txt.gz` (suppl) | `v7b/GSE55763_normalized_betas.txt.gz` |
| | | `GSE55763_series_matrix.txt.gz` | `geo/GSE55763_series_matrix.txt.gz` |
| GSE87571 | benchmark, 450K, n = 732 | `GSE87571_series_matrix.txt.gz` | `v7b/GSE87571_sm.gz` |
| | | `GSE87571_matrix1of2.txt.gz`, `GSE87571_matrix2of2.txt.gz` (suppl) | `v7b/GSE87571_m1.gz`, `v7b/GSE87571_m2.gz` |
| | | `GSE87571_RAW.tar` (IDATs, 6.5 GB) | input to the R preprocessing kernel (section 6) |
| GSE210254 | benchmark, 450K, n = 418 | `GSE210254_series_matrix.txt.gz` | `v7b/GSE210254_sm.gz` |
| | | `GSE210254_Beta_value_450K.txt.gz` (suppl) | `v7b/GSE210254_beta.gz` |
| | | `GSE210254_RAW.tar` (IDATs, 3.8 GB) | input to the R preprocessing kernel (section 6) |
| GSE72680 | benchmark, 450K, n = 422 | `GSE72680_series_matrix.txt.gz` | `v7b/GSE72680_sm.gz` |
| | | `GSE72680_beta_values.txt.gz` (suppl) | `v7b/GSE72680_beta.gz` |
| | | `GSE72680_family.soft.gz` (soft) | `v7b/GSE72680_family.soft.gz` |
| GSE40279 | listed by MAPLE as a training series; n = 656 | `GSE40279_series_matrix.txt.gz` | `geo/GSE40279_series_matrix.txt.gz` |
| GSE210255 | EPIC, n = 1,394 | series matrix and `GSE210255_Beta_value_EPIC.txt.gz` | fetched by `src/01_data/w6_prep_gse210255.py meta` (9.4 GB) |

GSE196696, MAPLE's sixth blood test cohort, is under controlled access (EGA) and is not used. GSE55763 and GSE72680 have no public IDATs.

Platform annotation (probe design type, used in the residual analysis): the GEO GPL13534 platform table, saved as `v7b/w11_scratch/ann/GPL13534_full.txt`:
`https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GPL13534&targ=self&form=text&view=data`.

## 3. MAPLE supplementary tables

From the MAPLE paper's Supplementary Information (Nature Computational Science 2026):

- Supplementary Table 1 (training and test datasets, with sample sizes), saved as CSV (title row, then the header `Split,GSE number,Sample size ,Tissue`): `v7/supp/MOESM4_ESM.csv`. `ewas_inventory.py` expects the same file as `v7/supp/MOESM4.csv`; copy it.
- Reported MAPLE errors (MOESM8) are used only for the comparison in the Setting section; the extracted table is not needed to run any script here.

## 4. Kaggle inputs

The training and preprocessing kernels in `src/*/kernels/` read Kaggle datasets that you create from the files named below (private datasets named `<kaggle-user>/maple-v7b-...`; the placeholder `<kaggle-user>` replaces the original account names in every `kernel-metadata.json`, so fill in your own username and dataset slugs). Files from this repo are under `src/`; the rest are produced by the pipeline.

| dataset (suffix) | files |
|---|---|
| `inputs` | `maple_arms.py`, `geo_parse.py`, `npz_keys.json`, `npz_cpgs.npy`, `splits.json`, `inner_split.json`, `dup_groups.csv`, `coef_{clean,full}_{A1,A2}.npz`, `GSE55763_series_matrix.txt.gz` |
| `cfg` | `cfg.json` for the `v4_cfg` kernel (example: `src/03_models/kernels/v4_cfg/cfg_example_cp300dec.json`) |
| `w5cfg` | `cfg.json`, `w5_worker.py`, `w5_arms.py`, `hist_cp300_seed0.json`, `hist_dp300_seed0.json` (from `out_W1C` / `out_W1A`, used by the kernel's reproduction gate) |
| `w78cfg` | `cfg_w78*.json`, `w78_worker.py`, `w5_arms.py`, `w7_arms.py`, `w8_arms.py`, `splits.json`, `inner_split.json`, `npz_keys.json`, `dup_groups.csv`, `w7_labels.csv`, `w7_pseudobatch.csv` |
| `w9in`, `w10in` | `cfg_w9.json` + `w9_worker.py`, `cfg_w10.json` + `w10_worker.py` (the `w9in` dataset also carries `p0_batch.R` and `p0_donors.R`) |
| `w7in` | `cfg_w7.json`, `ewas_db_inventory.json`, `meta_all_450k_reconstructed.tsv`, `MOESM4_ESM.csv`, `npz_cpgs.npy`, `npz_keys.json`, `splits.json` |
| `w6in` | `cfg_w6.json`, `w6_preprocess.R`, `npz_cpgs.txt` (one CpG id per line; written by `export_npz.py`) |
| `w6raw`, `w6raw-all` | the extracted IDAT trees of GSE87571 and GSE210254 (from the `*_RAW.tar` archives) |

## 5. Other inputs created by scripts you run

- `v7/ewas_db_inventory.json`: `src/04_mechanism/ewas_inventory.py` (lists the EWAS Data Hub per-series sample files); copy it to `v7b/kaggle_w7in/`.
- `v7b/kaggle_w7in/meta_all_450k_reconstructed.tsv`: sample metadata from the EWAS Data Hub used to label training records by series. **The script that built this file was not preserved** (see README, "Provenance and known gaps"). It only affects the approximate study labels (6.4% within-study pair fraction, pseudo-batch comparison).

## 6. Where downloaded Kaggle outputs go

Local evaluation scripts read the outputs of the Kaggle runs from these folders under `v7b/` (the folder names are historical; each holds the downloaded kernel output, with checkpoints at `run/<arm>/seed<i>/best_<arm>_seed<i>.pt`):

| folder | produced by | contents |
|---|---|---|
| `out_C0`, `out_C1b`, `out_C2` / `out_D0`, `out_D1`, `out_D2` | `v4_cfg` kernel, patience 100 | pair / no-pair, seeds 0 to 2 |
| `out_W1C`, `out_W1D` / `out_W1A`, `out_W1B` | `v4_cfg` kernel, patience 300 | cp300 / dp300, seeds 0 and 1 |
| `out_W3DEC` | `v4_cfg` kernel (`cfg_example_cp300dec.json`) | cp300 with saved decoder, seed 0 |
| `out_W5C_s{2,3,4}`, `out_W5D_s{2,3,4}`, `out_W5F_s{0,1}` | `w5` kernel | cp300 / dp300 seeds 2 to 4; pair-trained on the full split (`cp_full`) |
| `kernel_out_w78`, `kernel_out_w78v3` | `w78` kernel | dp300 (and reruns), within- and cross-cluster pairing; cp300 seeds 0 to 2 |
| `kernel_out_w78v4`, `kernel_out_w78s2` | `w78` kernel with `cfg_w78_w8s1.json` / `cfg_w78_w8s2.json` | regulariser arms, stage 1 and stage 2 |
| `kernel_out_w9_labelshift` | `w9` kernel | cp300 / dp300 under injected label offsets |
| `kernel_out_w10_pairing` | `w10` kernel | within- and cross-cluster pairing under injected label offsets |
| `kernel_out_w9_p0` | `w9p0` kernel (`src/02_overlap_audit/kernels/w9p0`) | ewastools duplicate-QC tables |
| `w6_idat/<GSE>/` | `w6` kernel, one push per cohort | `w6_<GSE>_{raw,swan,bmiq,gmqn}.bin` and metadata |
| `kernel_out_w7`, `kernel_out_w7v2_local` | `w7` kernel (pass 1) and `w7_pass2_local.py` (pass 2) | series-label recovery outputs |
| `enet_model.npz` | `src/03_models/arm_b2.py` | reduced elastic-net baseline (loaded by `w3_ext_rerun.py`; not used in the paper's results) |
