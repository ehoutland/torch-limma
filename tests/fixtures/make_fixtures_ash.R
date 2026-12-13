# ashr::ash (normal mixture with a point mass at zero, nullweight 10, gridmult sqrt(2)) on
# simulated normal means: the reference for the effect prior in phylo_eb_shrink.
# Run from the repo root: Rscript tests/fixtures/make_fixtures_ash.R
suppressPackageStartupMessages({
  library(ashr)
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
set.seed(7)
n <- 3000
s <- sqrt(rchisq(n, 6) / 6) * 0.5
beta <- ifelse(runif(n) < 0.8, 0, rnorm(n, 0, 1.5))
bhat <- beta + rnorm(n, 0, s)
a <- ash(bhat, s, mixcompdist = "normal", gridmult = sqrt(2),
         control = list(convtol.sqp = 1e-10))
g <- get_fitted_g(a)
save_fixture("ash_normal", list(betahat = bhat, sebetahat = s),
             list(pi = g$pi, sd = g$sd, lfsr = get_lfsr(a), svalue = get_svalue(a),
                  posterior_mean = get_pm(a), loglik = get_loglik(a)))
