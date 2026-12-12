# Per-gene phylolm REML fits (BM / OUfixedRoot with measurement error) on the
# mole-rat RNA-seq data, with phyloDE's bounds and starting values, as inside
# phyloDE::phylolmFit. Hgla+Fdam (MR) design. Run from the repo root:
#   Rscript tests/fixtures/make_fixtures_phylolm.R /path/to/phyloDE_paper2026
suppressPackageStartupMessages({
  library(phyloDE)
  library(phylolm)
  library(ape)
  library(limma)
  library(jsonlite)
})

args <- commandArgs(trailingOnly = TRUE)
base <- file.path(args[1], "mole_rat_RNAseq")
outdir <- file.path("tests", "fixtures", "data")
save_fixture <- function(name, inputs, outputs) {
  json <- toJSON(list(inputs = inputs, outputs = outputs), digits = I(17), na = "string",
                 auto_unbox = TRUE, matrix = "rowmajor", dataframe = "columns")
  con <- gzfile(file.path(outdir, paste0(name, ".json.gz")), "w")
  writeLines(json, con)
  close(con)
}

tree <- read.tree(file.path(base, "data/data_formatted/species_tree_mya.nwk"))
for (tissue in c("Liver", "Heart")) {
  y <- as.matrix(read.table(file.path(base, "data/Daunesse2025",
                                      paste0(tissue, "_salmon_matrix_normalised_counts.tab"))))
  y <- y[!apply(y, 1, function(x) var(x) < 1e-6), ]
  phy <- phyloDE:::check_tree(tree, list(exprs = y), NULL)
  stopifnot(identical(phy$tip.label, colnames(y)))
  dd <- data.frame(condition = factor(grepl("Hgla|Fdam", colnames(y)) + 0))
  rownames(dd) <- colnames(y)
  design <- model.matrix(~ condition, dd)
  alpha_bounds <- getBoundsSelectionStrength(phy)
  min_error <- getMinError(phy)
  for (model in c("BM", "OUfixedRoot")) {
    lower <- list(sigma2_error = min_error, alpha = alpha_bounds[1], lambda = 1e-16)
    upper <- list(alpha = alpha_bounds[2], lambda = 1 / (1 + min_error))
    fits <- lapply(seq_len(nrow(y)), function(i) {
      d <- as.data.frame(cbind(expr = y[i, ], design))
      f <- withCallingHandlers(
        phylolm(expr ~ -1 + ., data = d, phy = phy, model = model, measurement_error = TRUE,
                lower.bound = lower, upper.bound = upper, starting.value = list(), REML = TRUE),
        warning = function(w) invokeRestart("muffleWarning"))
      c(sigma2 = f$sigma2, sigma2_error = f$sigma2_error,
        optpar = if (is.null(f$optpar)) NA_real_ else f$optpar, logLik = f$logLik)
    })
    fits <- do.call(rbind, fits)
    save_fixture(paste0("phylolm_", tolower(tissue), "_MR_", model),
      inputs = list(C = unname(vcv(phy)), design = unname(design),
                    alpha_bounds = alpha_bounds, min_error = min_error),
      outputs = as.list(as.data.frame(fits)))
    cat(tissue, model, "\n")
  }
}
