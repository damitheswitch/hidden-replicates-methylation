# p0_donors.R <merged_snpbeta.csv> <out.csv>: cohort-wide ewastools genotype calls + donor enumeration
args <- commandArgs(trailingOnly = TRUE)
suppressPackageStartupMessages({ library(ewastools); library(data.table) })
d <- fread(args[1]); ids <- d[[1]]; m <- as.matrix(d[, -1, with = FALSE]); rownames(m) <- ids
gt <- call_genotypes(m, learn = FALSE)
cat('genotypes names:', paste(names(gt), collapse = ','), '
')
out <- data.table(gsm = colnames(m))
out$donor_id <- as.character(enumerate_sample_donors(gt))
out$snp_outlier_logodds <- as.numeric(snp_outliers(gt))
out[, donor_group_size := .N, by = donor_id]
fwrite(out, args[2])
cat('DONORS_DONE n_groups', uniqueN(out$donor_id), 'n_in_multi', sum(out$donor_group_size > 1), '
')
