# Export the crayfish (Stern & Crandall 2018) and mammals (Chen et al. 2019) sets of the phyloDE
# paper (github.com/i2bc/phyloDE_paper2026) for shrink_trees.py: log2 TPM, the sample-level
# tree covariance (replicates on zero-length tips, height 1) and the paper's condition.
#   Rscript benchmarks/gls/export_phylode_sets.R /path/to/phyloDE_paper2026 OUTDIR
library(ape)
library(jsonlite)
args <- commandArgs(trailingOnly = TRUE)
base <- args[1]
outdir <- args[2]
dir.create(outdir, showWarnings = FALSE, recursive = TRUE)
files <- c(crayfish = "crayfish_RNAseq/results/stern2018_cpd.rds",
           mammals = "mammals_RNAseq/results/chen2019_primates_cpd.rds")
for (ds in names(files)) {
  # compcodeR phyloCompData objects; slots are read as attributes so compcodeR is not needed
  d <- readRDS(file.path(base, files[[ds]]))
  cm <- attr(d, "count.matrix")
  len <- attr(d, "length.matrix")[rownames(cm), colnames(cm)]
  sa <- attr(d, "sample.annotations")
  stopifnot(identical(colnames(cm), rownames(sa)))
  tree <- phyloDE:::check_tree(attr(d, "tree"), list(exprs = cm), NULL)
  stopifnot(identical(tree$tip.label, colnames(cm)))
  C <- vcv(tree)
  rate <- cm / len
  y <- log2(t(t(rate) / colSums(rate)) * 1e6 + 1)
  y <- y[apply(y, 1, function(x) all(is.finite(x)) && var(x) > 1e-6), ]
  con <- gzfile(file.path(outdir, paste0(ds, ".json.gz")), "w")
  writeLines(toJSON(list(y = unname(y), C = unname(C / max(diag(C))),
                         condition = as.integer(as.character(sa$condition)), species = sa$species),
                    digits = NA), con)
  close(con)
  cat(ds, nrow(y), "genes,", ncol(y), "samples,", length(unique(sa$species)), "species\n")
}
