# phyloDE reference fixtures on the mole-rat RNA-seq data of Gallopin et al. 2026
# (https://doi.org/10.64898/2026.06.30.734542), following the paper's
# mole_rat_RNAseq/scripts/04_data_analysis/01_data_analysis.R.
# Needs phyloDE (github.com/pbastide/phyloDE) and a clone of
# github.com/i2bc/phyloDE_paper2026; run from the repo root:
#   Rscript tests/fixtures/make_fixtures_phylo.R /path/to/phyloDE_paper2026
# It writes all 12 tissue x branch x model fits; only the MR branch (Hgla+Fdam)
# is committed, to keep the repository small (the full set is about 28 MB).
suppressPackageStartupMessages({
  library(phyloDE)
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
fields <- c("coefficients", "stdev.unscaled", "sigma", "df.residual", "Amean", "cov.coefficients",
            "df.prior", "s2.prior", "var.prior", "proportion", "s2.post", "df.total",
            "t", "p.value", "lods", "F", "F.p.value")

tree <- read.tree(file.path(base, "data/data_formatted/species_tree_mya.nwk"))
for (tissue in c("Liver", "Heart")) {
  y <- as.matrix(read.table(file.path(base, "data/Daunesse2025",
                                      paste0(tissue, "_salmon_matrix_normalised_counts.tab"))))
  y <- y[!apply(y, 1, function(x) var(x) < 1e-6), ]
  save_fixture(paste0("phylo_", tolower(tissue), "_data"),
               inputs = list(y = unname(y), genes = rownames(y), samples = colnames(y)),
               outputs = list())
  for (branch in c("hgla", "MR", "fdam")) {
    pattern <- c(hgla = "Hgla", MR = "Hgla|Fdam", fdam = "Fdam")[[branch]]
    dd <- data.frame(condition = factor(grepl(pattern, colnames(y)) + 0))
    rownames(dd) <- colnames(y)
    design <- model.matrix(~ condition, dd)
    for (model in c("BM", "OUfixedRoot")) {
      fit <- phyloDE::phylolmFit(y, design = design, phy = tree, model = model,
                                 measurement_error = TRUE, use_consensus = TRUE, ncores = 4)
      eb <- eBayes(fit, trend = TRUE)
      V <- vcv(fit$consensus_tree$tree)[colnames(y), colnames(y)]
      params <- fit$consensus_tree$params
      save_fixture(paste0("phylo_", tolower(tissue), "_", branch, "_", model),
        inputs = list(design = unname(design), V = unname(V), df_residual = fit$df.residual),
        outputs = list(consensus = params[setdiff(names(params), grep("^atanh", names(params), value = TRUE))],
                       atanh = params[grep("^atanh", names(params), value = TRUE)],
                       eBayes_trend = unclass(eb)[intersect(fields, names(eb))]))
      cat(tissue, branch, model, "\n")
    }
  }
}
