# Times the R/limma pipeline on the datasets written by run.py.
# Usage: Rscript bench_limma.R <datadir> <reps> <nthreads> <out.csv>
suppressPackageStartupMessages(library(limma))
args <- commandArgs(trailingOnly = TRUE)
datadir <- args[1]; reps <- as.integer(args[2]); nthreads <- as.integer(args[3]); outfile <- args[4]
manifest <- read.csv(file.path(datadir, "manifest.csv"), stringsAsFactors = FALSE)

readmat <- function(f, nr, nc) matrix(readBin(f, "double", nr * nc), nr, nc, byrow = TRUE)

rows <- list()
for (k in seq_len(nrow(manifest))) {
  m <- manifest[k, ]
  y <- readmat(file.path(datadir, m$y), m$genes, m$samples)
  design <- readmat(file.path(datadir, m$design), m$samples, m$ncoef)
  w <- if (nzchar(m$weights)) readmat(file.path(datadir, m$weights), m$genes, m$samples) else NULL
  for (r in seq_len(reps)) {
    gc()
    t0 <- proc.time()[["elapsed"]]
    if (m$scenario == "voom") {
      v <- suppressMessages(voom(y, design))
      t1 <- proc.time()[["elapsed"]]
      fit <- lmFit(v, design, nthreads = nthreads)
    } else {
      t1 <- t0
      fit <- lmFit(y, design, weights = w, nthreads = nthreads)
    }
    t2 <- proc.time()[["elapsed"]]
    eb <- eBayes(fit)
    t3 <- proc.time()[["elapsed"]]
    tt <- topTable(eb, coef = 2, number = Inf, sort.by = "none")
    t4 <- proc.time()[["elapsed"]]
    rows[[length(rows) + 1]] <- data.frame(id = m$id, rep = r, voom = t1 - t0, lmfit = t2 - t1,
                                           ebayes = t3 - t2, toptable = t4 - t3, total = t4 - t0)
  }
  writeBin(as.vector(eb$t[, 2]), file.path(datadir, paste0("t_limma_", m$id, ".bin")))
}
write.csv(do.call(rbind, rows), outfile, row.names = FALSE)
