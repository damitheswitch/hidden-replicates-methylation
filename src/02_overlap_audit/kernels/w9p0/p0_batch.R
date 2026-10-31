# p0_batch.R <idat_dir> <out_prefix>   one batch of IDAT pairs (uncompressed) in idat_dir
# ewastools workflow (Heiss & Just 2018): read_idats -> control_metrics/sample_failure -> check_sex
#  -> dont_normalize -> rs-probe genotypes -> call_genotypes(learn=FALSE) -> snp_outliers
args <- commandArgs(trailingOnly = TRUE); DIR <- args[1]; PRE <- args[2]
suppressPackageStartupMessages({ library(ewastools); library(data.table) })
lg <- function(...) cat(sprintf('[%s]', format(Sys.time(), '%H:%M:%S')), ..., '\n', flush = TRUE)
grn <- list.files(DIR, pattern = '_Grn\\.idat$', full.names = TRUE)
stems <- sub('_Grn\\.idat$', '', grn)
gsm <- sub('^(GSM[0-9]+).*', '\\1', basename(stems))
lg('stems', length(stems), 'ewastools', as.character(packageVersion('ewastools')))
meth <- read_idats(stems, quiet = TRUE)
res <- data.table(gsm = gsm, stem = basename(stems))
nsamp <- length(stems)
step <- function(name, expr) tryCatch(expr, error = function(e) { lg('STEP_FAILED', name, conditionMessage(e)); NULL })

ctrl <- step('control_metrics', control_metrics(meth))
if (!is.null(ctrl)) {
  for (nm in names(ctrl)) { v <- ctrl[[nm]]
    if (is.numeric(v) && length(v) == nsamp) res[[paste0('ctrl_', nm)]] <- v }
  sf <- step('sample_failure', sample_failure(ctrl))
  if (!is.null(sf) && length(sf) == nsamp) res$ctrl_failed <- as.logical(sf)
}
sx <- step('check_sex', check_sex(meth))
if (!is.null(sx)) { res$sex_X <- as.numeric(sx$X); res$sex_Y <- as.numeric(sx$Y) }

lg('meth names:', paste(names(meth), collapse = ','))
get_beta <- function(meth) {
  step('correct_dye_bias', correct_dye_bias(meth))   # ewastools default workflow; in-place
  b <- step('beta_values', beta_values(meth))
  if (!is.null(b) && is.matrix(b)) { lg('beta via beta_values', paste(dim(b), collapse = 'x')); return(b) }
  lg('manual beta = M/(M+U)')
  meth$M / (meth$M + meth$U)
}
beta <- step('get_beta', get_beta(meth))
if (!is.null(beta)) {
  idx <- meth$manifest[probe_type == 'rs', index]
  snpids <- meth$manifest[probe_type == 'rs', probe_id]
  snps <- beta[idx, , drop = FALSE]
  colnames(snps) <- gsm
  fwrite(data.table(probe_id = snpids, snps), paste0(PRE, '_snpbeta.csv'))
  lg('rs probes', nrow(snps))
  gt <- step('call_genotypes', call_genotypes(snps, learn = FALSE))
  if (!is.null(gt)) {
    lg('genotypes names:', paste(names(gt), collapse = ','))
    so <- step('snp_outliers', snp_outliers(gt))
    if (!is.null(so) && length(so) == nsamp) res$snp_outlier_logodds <- as.numeric(so)
    for (nm in names(gt)) { v <- gt[[nm]]
      if (is.matrix(v) && ncol(v) == nsamp && is.numeric(v)) {
        colnames(v) <- gsm
        fwrite(data.table(probe_id = snpids[seq_len(nrow(v))], v), paste0(PRE, '_gt_', nm, '.csv'))
      } else if (is.numeric(v) && !is.matrix(v) && length(v) == nsamp) res[[paste0('gt_', nm)]] <- v }
  }
}
fwrite(res, paste0(PRE, '_samples.csv'))
lg('BATCH_DONE')
