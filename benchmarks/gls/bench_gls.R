# Times the R side of benchmarks/gls/run_gls.py.
# Usage: Rscript bench_gls.R <datadir> <reps> <nthreads> <out.csv>
suppressPackageStartupMessages({
  library(limma)
  library(nlme)
  library(phyloDE)
  library(ape)
})
args <- commandArgs(trailingOnly = TRUE)
datadir <- args[1]; reps <- as.integer(args[2]); nthreads <- as.integer(args[3]); outfile <- args[4]
manifest <- read.csv(file.path(datadir, "manifest.csv"), stringsAsFactors = FALSE)
readmat <- function(f, nr, nc) matrix(readBin(f, "double", nr * nc), nr, nc, byrow = TRUE)
tree <- read.tree(text = "(((Hgla:32.9,Fdam:32.9):12.4,Cpor:45.3):37.1,Mmus:82.4);")

rows <- list()
for (k in which(as.logical(manifest$run_r))) {
  m <- manifest[k, ]
  y <- readmat(file.path(datadir, m$y), m$genes, m$samples)
  design <- readmat(file.path(datadir, m$design), m$samples, m$ncoef)
  base <- sub("NA$", "", m$task)
  if (base %in% c("phyloBM", "phyloOU")) {
    samples <- readLines(file.path(datadir, m$block))
    colnames(y) <- rownames(design) <- samples
    colnames(design) <- c("(Intercept)", "condition1")
  }
  for (r in seq_len(reps)) {
    gc()
    t0 <- proc.time()[["elapsed"]]
    if (base == "block") {
      block <- readBin(file.path(datadir, m$block), "double", m$samples)
      dc <- duplicateCorrelation(y, design, block = block, nthreads = nthreads)
      t1 <- proc.time()[["elapsed"]]
      fit <- lmFit(y, design, block = block, correlation = dc$consensus.correlation, nthreads = nthreads)
      t2 <- proc.time()[["elapsed"]]
      eb <- eBayes(fit)
      t3 <- proc.time()[["elapsed"]]
      out <- eb$t[, 3]
    } else if (base %in% c("phyloBM", "phyloOU")) {
      model <- if (base == "phyloBM") "BM" else "OUfixedRoot"
      fit <- phyloDE::phylolmFit(y, design = design, phy = tree, model = model,
                                 measurement_error = TRUE, use_consensus = TRUE, ncores = nthreads)
      t1 <- t2 <- proc.time()[["elapsed"]]   # consensus and GLS are one call in phyloDE
      eb <- eBayes(fit, trend = TRUE)
      t3 <- proc.time()[["elapsed"]]
      out <- eb$t[, 2]
    } else {
      tt <- seq_len(m$samples)
      out <- vapply(seq_len(nrow(y)), function(i) {
        d <- data.frame(yi = y[i, ], x1 = design[, 2], x2 = design[, 3], idx = tt)
        g <- gls(yi ~ x1 + x2, data = d, correlation = corAR1(form = ~ idx), method = "REML",
                 control = glsControl(opt = "optim"))  # nlminb stops with "singular convergence" on some genes
        coef(g$modelStruct$corStruct, unconstrained = FALSE)
      }, numeric(1))
      t1 <- t2 <- t3 <- proc.time()[["elapsed"]]
    }
    rows[[length(rows) + 1]] <- data.frame(id = m$id, rep = r, correlation = t1 - t0, lmfit = t2 - t1,
                                           ebayes = t3 - t2, total = t3 - t0)
  }
  writeBin(as.vector(out), file.path(datadir, paste0("out_", m$id, ".bin")))
  cat(m$id, rows[[length(rows)]]$total, "\n")
  res <- do.call(rbind, rows)
  res$impl <- ifelse(grepl("^phylo", res$id), sprintf("R phyloDE (%d cores)", nthreads),
                     ifelse(grepl("^ar1", res$id), "R nlme (1 thread)", sprintf("R limma (%d threads)", nthreads)))
  write.csv(res, outfile, row.names = FALSE)  # after every dataset, so a failure keeps what ran
}
