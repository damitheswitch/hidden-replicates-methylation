# w6_preprocess.R — called by kernel.py:
#   Rscript w6_preprocess.R <gse> <idat_dir> <cpg_ref_txt> <outdir> <variants_csv> [plat]
# File-batched version: the full EPIC RGset (~1.05M x 466, ~8GB) OOMs the R
# worker, so IDATs are read in ~120-sample batches via per-batch link dirs.
# raw/swan/bmiq/gmqn are all PER-SAMPLE operations -> batch results are
# identical to whole-cohort; gmqn_bmiq is called per sample on that batch's
# m/um. Outputs: w6_<gse>_<variant>.bin (+ _meta.json), gsm order = colnames.
args <- commandArgs(trailingOnly = TRUE)
GSE <- args[1]; IDIR <- args[2]; CPGF <- args[3]; OUT <- args[4]
WANT <- strsplit(args[5], ',')[[1]]
PLAT <- if (length(args) >= 6) args[6] else '450k'   # '450k' | 'epic'
GMQN_TYPE <- if (PLAT == 'epic') '850k' else '450k'
REF <- readLines(CPGF)
log <- function(...) cat(sprintf('[%s]', format(Sys.time(), '%H:%M:%S')), ..., '\n', flush = TRUE)
errlog <- file.path(OUT, paste0('w6_', GSE, '_rscript.log'))
elog <- function(...) { txt <- paste(..., collapse = ' ');
  cat(txt, '\n', file = errlog, append = TRUE); cat(txt, '\n', flush = TRUE) }
elog('args', paste(args, collapse = ' | '))
elog('R', R.version.string)
elog('minfi', as.character(packageVersion('minfi')),
     'wateRmelon', as.character(packageVersion('wateRmelon')))

suppressPackageStartupMessages({ library(minfi); library(wateRmelon); library(data.table) })

gzs <- list.files(IDIR, pattern = 'idat\\.gz$', recursive = TRUE, full.names = TRUE)
if (length(gzs)) { elog('gunzip', length(gzs), 'files')
  for (g in gzs) R.utils::gunzip(g, remove = TRUE, overwrite = TRUE) }
idats <- list.files(IDIR, pattern = 'idat$', recursive = TRUE, full.names = TRUE)
elog('n_idat', length(idats))
if (!length(idats)) { elog('FATAL: no idat'); quit(save = 'no', status = 2) }

# ---- group files into sample stems and split into batches -------------------
stem <- sub('_(Grn|Red)\\.idat$', '', basename(idats), ignore.case = TRUE)
gstems <- sort(unique(stem))
BATCH <- if (PLAT == 'epic') 120 else 150
batches <- split(gstems, ceiling(seq_along(gstems) / BATCH))
elog('n_stem', length(gstems), 'batches', length(batches), 'of', BATCH)

save_variant <- function(name, B, gsm_all) {
  keep <- rownames(B)[rownames(B) %in% REF]
  B2 <- as.matrix(B[keep, , drop = FALSE])
  con <- file(file.path(OUT, paste0('w6_', GSE, '_', name, '.bin')), 'wb')
  writeBin(as.double(B2), con); close(con)
  jsonlite::write_json(list(gse = GSE, variant = name, cpg_ids = rownames(B2), gsm = gsm_all),
                       file.path(OUT, paste0('w6_', GSE, '_', name, '_meta.json')), auto_unbox = FALSE)
  elog('saved', name, nrow(B2), 'cpgs x', ncol(B2))
}

read_batch <- function(files) {
  bdir <- file.path(IDIR, '.__batch'); dir.create(bdir, showWarnings = FALSE)
  for (f in list.files(bdir, full.names = TRUE)) file.remove(f)
  for (f in files) file.link(f, file.path(bdir, basename(f)))
  tryCatch(read.metharray.exp(base = bdir, recursive = TRUE, force = FALSE),
           error = function(e) tryCatch(
             read.metharray.exp(base = bdir, recursive = TRUE, force = TRUE),
             error = function(e2) { elog('batch read failed:', conditionMessage(e2)); NULL }))
}

# keep only REF CpG rows before accumulating (1.05M -> 70,110 rows; prevents
# holding ~16GB of full-width batch parts until the merge step)
keep_ref <- function(B) B[rownames(B) %in% REF, , drop = FALSE]

anno <- NULL
parts <- list(raw = list(), swan = list(), bmiq = list(), gmqn = list())
for (bi in seq_along(batches)) {
  st <- batches[[bi]]
  bf <- idats[stem %in% st]
  RGset <- read_batch(bf)
  if (is.null(RGset)) next
  elog('batch', bi, '/', length(batches), 'rgset', paste(dim(RGset), collapse = 'x'))

  if ('raw' %in% WANT) {
    B <- tryCatch(getBeta(preprocessRaw(RGset)), error = function(e) NULL)
    if (!is.null(B)) parts$raw[[bi]] <- keep_ref(B); rm(B)
  }
  if ('swan' %in% WANT) {
    B <- tryCatch(getBeta(preprocessSWAN(RGset)), error = function(e) NULL)
    if (!is.null(B)) parts$swan[[bi]] <- keep_ref(B); rm(B)
  }
  if ('bmiq' %in% WANT) {
    if (is.null(anno)) anno <- tryCatch(getAnnotation(RGset), error = function(e) NULL)
    tcol <- if (!is.null(anno)) intersect(c('Type', 'Infinium_Design_Type'), colnames(anno))[1] else NA
    if (!is.na(tcol)) {
      Bsub <- tryCatch(getBeta(preprocessRaw(RGset)), error = function(e) NULL)
      if (!is.null(Bsub)) {
        type <- anno[match(rownames(Bsub), rownames(anno)), tcol]
        design <- ifelse(as.character(type) %in% c('II', '2', 2), 2, 1)
        Bq <- Bsub
        for (i in seq_len(ncol(Bq))) {
          bv <- tryCatch(BMIQ(beta.v = Bsub[, i], design.v = design, plots = FALSE)$nbeta,
                         error = function(e) NULL)
          if (!is.null(bv)) Bq[, i] <- bv
        }
        parts$bmiq[[bi]] <- keep_ref(Bq); rm(Bq, Bsub)
      }
    } else elog('bmiq skipped: no Type column')
  }
  if ('gmqn' %in% WANT &&
      suppressPackageStartupMessages(requireNamespace('gmqn', quietly = TRUE))) {
    MS <- tryCatch(preprocessRaw(RGset), error = function(e) NULL)
    if (!is.null(MS)) {
      m <- getMeth(MS); um <- getUnmeth(MS); rm(MS)
      rn <- rownames(m)
      B <- matrix(NA_real_, nrow(m), ncol(m), dimnames = list(rn, colnames(m)))
      for (i in seq_len(ncol(m))) {
        res <- tryCatch(
          gmqn::gmqn_bmiq(as.numeric(m[, i]), as.numeric(um[, i]), rn,
                          type = GMQN_TYPE, ref = 'default', verbose = FALSE),
          error = function(e) { elog('gmqn sample', i, 'failed:', conditionMessage(e)); NULL })
        if (!is.null(res) && !is.null(res$beta)) B[, i] <- res$beta
      }
      parts$gmqn[[bi]] <- keep_ref(B); rm(B, m, um)
    }
  }
  rm(RGset); gc(verbose = FALSE)
}
unlink(file.path(IDIR, '.__batch'), recursive = TRUE)

variants_done <- c()
gsm_all <- gstems
for (v in c('raw', 'swan', 'bmiq', 'gmqn')) {
  ps <- parts[[v]][!sapply(parts[[v]], is.null)]
  if (length(ps)) {
    B <- do.call(cbind, ps)
    save_variant(v, B, colnames(B)); variants_done <- c(variants_done, v)
    rm(B); gc(verbose = FALSE)
  }
}
elog('variants done:', paste(variants_done, collapse = ','))
elog('R_DONE')
