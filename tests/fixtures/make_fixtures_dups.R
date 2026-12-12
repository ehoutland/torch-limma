# Duplicate-spot fixtures (ndups/spacing) for duplicateCorrelation + gls.series.
# Run from the repo root: Rscript tests/fixtures/make_fixtures_dups.R
suppressPackageStartupMessages({
  library(limma)
  library(jsonlite)
})

outdir <- file.path("tests", "fixtures", "data")
save_fixture <- function(name, inputs, outputs) {
  json <- toJSON(list(inputs = inputs, outputs = outputs), digits = I(17), na = "string",
                 auto_unbox = TRUE, matrix = "rowmajor", dataframe = "columns")
  con <- gzfile(file.path(outdir, paste0(name, ".json.gz")), "w")
  writeLines(json, con)
  close(con)
}
fit_fields <- c("coefficients", "stdev.unscaled", "sigma", "df.residual", "Amean",
                "cov.coefficients", "rank", "pivot", "correlation",
                "df.prior", "s2.prior", "var.prior", "proportion", "s2.post", "df.total",
                "t", "p.value", "lods", "F", "F.p.value")
fit_out <- function(fit) unclass(fit)[intersect(fit_fields, names(fit))]

set.seed(4242)
ng <- 120                                       # genes, each printed twice
n <- 8
design <- model.matrix(~ factor(rep(c("a", "b"), each = 4)))
rho_d <- 0.6
s2 <- 0.1 * 4 / rchisq(ng, df = 4)
mu <- rnorm(ng, 8, 1) + outer(rep(0, ng), rep(0, n))
mu[1:20, 5:8] <- mu[1:20, 5:8] + rnorm(20, 0, 1)
shared <- matrix(rnorm(ng * n), ng, n) * sqrt(s2 * rho_d)
spot <- function() mu + shared + matrix(rnorm(ng * n), ng, n) * sqrt(s2 * (1 - rho_d))
# spacing = 1: duplicates in adjacent rows; spacing = ng: top/bottom halves
y1 <- matrix(NA_real_, 2 * ng, n); y1[seq(1, 2 * ng, 2), ] <- spot(); y1[seq(2, 2 * ng, 2), ] <- spot()
y2 <- rbind(spot(), spot())
y1_na <- y1; y1_na[matrix(runif(2 * ng * n) < 0.05, 2 * ng, n)] <- NA
w <- matrix(rgamma(2 * ng * n, shape = 4, rate = 4), 2 * ng, n)

dups_case <- function(name, y, spacing, ...) {
  dc <- duplicateCorrelation(y, design, ndups = 2, spacing = spacing, ...)
  fit <- lmFit(y, design, ndups = 2, spacing = spacing, correlation = dc$consensus.correlation, ...)
  save_fixture(name,
    inputs = list(y = y, design = design, ndups = 2, spacing = spacing, ...),
    outputs = list(duplicateCorrelation = dc, lmFit = fit_out(fit), eBayes = fit_out(eBayes(fit))))
}
dups_case("dups_spacing1", y1, 1)
dups_case("dups_spacing_half", y2, ng)
dups_case("dups_na_weights", y1_na, 1, weights = w)
