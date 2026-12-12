# Generates R/limma reference fixtures for torch-limma.
# Run from the repo root: Rscript tests/fixtures/make_fixtures.R
# Each fixture is tests/fixtures/data/<name>.json.gz = {"inputs": ..., "outputs": ...}.
# Numbers are written with 17 significant digits (lossless float64); non-finite
# values are the strings "NA", "NaN", "Inf", "-Inf". Matrices are row-major.

suppressPackageStartupMessages({
  library(limma)
  library(nlme)
  library(jsonlite)
})

outdir <- file.path("tests", "fixtures", "data")
dir.create(outdir, recursive = TRUE, showWarnings = FALSE)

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

tt_out <- function(tt) cbind(ID = rownames(tt), tt)

ebayes_variants <- function(fit) list(
  default = fit_out(eBayes(fit)),
  trend = fit_out(eBayes(fit, trend = TRUE)),
  robust = fit_out(eBayes(fit, robust = TRUE)),
  trend_robust = fit_out(eBayes(fit, trend = TRUE, robust = TRUE)),
  proportion_0.1 = fit_out(eBayes(fit, proportion = 0.1, stdev.coef.lim = c(0.5, 2))),
  legacy_TRUE = fit_out(eBayes(fit, legacy = TRUE)),
  legacy_FALSE = fit_out(eBayes(fit, legacy = FALSE))
)

# ---------------------------------------------------------------------------
# Simulated microarray-like data: 3 groups x 4 samples, plus a covariate
# ---------------------------------------------------------------------------
set.seed(20261212)
G <- 200
n <- 12
group <- factor(rep(c("A", "B", "C"), each = 4))
x <- round(rnorm(n), 3)
design <- model.matrix(~ group + x)

s2 <- 0.05 * 4 / rchisq(G, df = 4)            # scaled inv-chisq gene variances
s2[1:6] <- s2[1:6] * 30                        # variance outliers for robust
beta <- cbind(rnorm(G, 8, 2), 0, 0, rnorm(G, 0, 0.1))
de <- 7:36
beta[de, 2] <- rnorm(length(de), 0, 1.5)
beta[de[1:15], 3] <- rnorm(15, 0, 1.5)
y <- beta %*% t(design) + matrix(rnorm(G * n), G, n) * sqrt(s2)
rownames(y) <- sprintf("g%03d", 1:G)

# NA pattern: ~5% scattered, one gene missing group C entirely (partial NA
# coefficients), one gene with residual df 2
y_na <- y
y_na[matrix(runif(G * n) < 0.05, G, n)] <- NA
y_na[G - 1, -(1:5)] <- NA
y_na[G, -c(1, 2, 5, 6, 9, 10)] <- NA

# observation weights (gene x sample) and array weights (per sample)
w_obs <- matrix(rgamma(G * n, shape = 4, rate = 4), G, n)
w_arr <- round(runif(n, 0.3, 2), 3)

contr <- cbind(BvsA = c(0, 1, 0, 0), CvsA = c(0, 0, 1, 0), CvsB = c(0, -1, 1, 0))

# --- squeezeVar / fitFDist directly --------------------------------------
fit0 <- lmFit(y, design)
sv_var <- fit0$sigma^2
sv_df <- fit0$df.residual
sv_cov <- fit0$Amean
fitna0 <- lmFit(y_na, design)
save_fixture("squeezevar",
  inputs = list(var = sv_var, df = sv_df, covariate = sv_cov,
                var_unequal_df = fitna0$sigma^2, df_unequal = fitna0$df.residual),
  outputs = list(
    fitFDist = fitFDist(sv_var, sv_df),
    fitFDist_covariate = fitFDist(sv_var, sv_df, covariate = sv_cov),
    fitFDistRobustly = fitFDistRobustly(sv_var, sv_df),
    fitFDistRobustly_covariate = fitFDistRobustly(sv_var, sv_df, covariate = sv_cov),
    squeezeVar = squeezeVar(sv_var, sv_df),
    squeezeVar_covariate = squeezeVar(sv_var, sv_df, covariate = sv_cov),
    squeezeVar_robust = squeezeVar(sv_var, sv_df, robust = TRUE),
    squeezeVar_covariate_robust = squeezeVar(sv_var, sv_df, covariate = sv_cov, robust = TRUE),
    squeezeVar_unequal_df = squeezeVar(fitna0$sigma^2, fitna0$df.residual),
    squeezeVar_unequal_df_robust = squeezeVar(fitna0$sigma^2, fitna0$df.residual, robust = TRUE),
    squeezeVar_legacy_FALSE = squeezeVar(sv_var, sv_df, legacy = FALSE),
    squeezeVar_unequal_df_legacy_TRUE = squeezeVar(fitna0$sigma^2, fitna0$df.residual, legacy = TRUE),
    squeezeVar_unequal_df_legacy_TRUE_robust = squeezeVar(fitna0$sigma^2, fitna0$df.residual, robust = TRUE, legacy = TRUE)
  ))

# --- OLS lmFit + eBayes + contrasts + topTable -----------------------------
ols_case <- function(name, y, ...) {
  fit <- lmFit(y, design, ...)
  fitc <- contrasts.fit(fit, contr)
  efit <- eBayes(fit)
  efitc <- eBayes(fitc)
  save_fixture(name,
    inputs = list(y = y, design = design, contrasts = contr, ...),
    outputs = list(
      lmFit = fit_out(fit),
      eBayes = ebayes_variants(fit),
      contrasts.fit = fit_out(fitc),
      contrasts_eBayes = ebayes_variants(fitc),
      topTable_coef2 = tt_out(topTable(efit, coef = 2, number = Inf, sort.by = "none")),
      topTable_coef2_confint = tt_out(topTable(efit, coef = 2, number = Inf, sort.by = "none", confint = 0.9)),
      topTable_F_contrasts = tt_out(topTable(efitc, number = Inf, sort.by = "none"))
    ))
}
ols_case("ols", y)
ols_case("ols_na", y_na)
ols_case("ols_weights", y, weights = w_obs)
ols_case("ols_array_weights", y, weights = w_arr)
ols_case("ols_na_weights", y_na, weights = w_obs)

# topTable sorting / adjustment / filtering options on the complete-data fit
efit <- eBayes(lmFit(y, design))
efitc <- eBayes(contrasts.fit(lmFit(y, design), contr))
save_fixture("toptable",
  inputs = list(y = y, design = design, contrasts = contr),
  outputs = list(
    sort_B = tt_out(topTable(efit, coef = 2, number = Inf, sort.by = "B")),
    sort_P = tt_out(topTable(efit, coef = 2, number = Inf, sort.by = "P")),
    sort_logFC = tt_out(topTable(efit, coef = 2, number = Inf, sort.by = "logFC")),
    sort_t = tt_out(topTable(efit, coef = 2, number = Inf, sort.by = "t")),
    sort_AveExpr = tt_out(topTable(efit, coef = 2, number = Inf, sort.by = "AveExpr")),
    top10 = tt_out(topTable(efit, coef = 2, number = 10)),
    adjust_bonferroni = tt_out(topTable(efit, coef = 2, number = Inf, sort.by = "none", adjust.method = "bonferroni")),
    adjust_holm = tt_out(topTable(efit, coef = 2, number = Inf, sort.by = "none", adjust.method = "holm")),
    adjust_BY = tt_out(topTable(efit, coef = 2, number = Inf, sort.by = "none", adjust.method = "BY")),
    adjust_none = tt_out(topTable(efit, coef = 2, number = Inf, sort.by = "none", adjust.method = "none")),
    pvalue_0.05_lfc_1 = tt_out(topTable(efit, coef = 2, number = Inf, p.value = 0.05, lfc = 1)),
    F_sort_F = tt_out(topTable(efitc, number = Inf, sort.by = "F")),
    F_pvalue_0.05_lfc_1 = tt_out(topTable(efitc, number = Inf, p.value = 0.05, lfc = 1))
  ))

# rank-deficient design: last column duplicates group B indicator
design_rd <- cbind(design, Bdup = design[, "groupB"])
fit_rd <- suppressMessages(lmFit(y, design_rd))
save_fixture("ols_rank_deficient",
  inputs = list(y = y, design = design_rd),
  outputs = list(lmFit = fit_out(fit_rd), eBayes = fit_out(eBayes(fit_rd))))

# ---------------------------------------------------------------------------
# voom: negative binomial counts, 2 groups x 4 samples
# ---------------------------------------------------------------------------
set.seed(1212)
Gc <- 500
nc <- 8
cgroup <- factor(rep(c("ctl", "trt"), each = 4))
cdesign <- model.matrix(~ cgroup)
base_mu <- exp(rnorm(Gc, 4, 2))
lfc <- c(rnorm(50, 0, 1.5), rep(0, Gc - 50))
lib_scale <- runif(nc, 0.5, 2)
mu <- base_mu * outer(rep(1, Gc), lib_scale) * exp(outer(lfc, as.numeric(cgroup == "trt")))
counts <- matrix(rnbinom(Gc * nc, mu = mu, size = 1 / 0.1), Gc, nc)
rownames(counts) <- sprintf("c%03d", 1:Gc)
counts <- counts[rowSums(counts) > 10, ]
lib_size <- colSums(counts) * round(runif(nc, 0.9, 1.1), 3)

voom_out <- function(v) list(E = v$E, weights = v$weights, lib.size = v$targets$lib.size, span = v$span,
                             voom.xy = v$voom.xy, voom.line = v$voom.line)
v <- voom(counts, cdesign, save.plot = TRUE)
v_lib <- voom(counts, cdesign, lib.size = lib_size, span = 0.3, adaptive.span = FALSE, save.plot = TRUE)
efit_v <- eBayes(lmFit(v, cdesign))
save_fixture("voom",
  inputs = list(counts = counts, design = cdesign, lib_size = lib_size),
  outputs = list(
    voom = voom_out(v),
    voom_libsize_span0.3_nonadaptive = voom_out(v_lib),
    lmFit_eBayes = fit_out(efit_v),
    topTable_coef2 = tt_out(topTable(efit_v, coef = 2, number = Inf, sort.by = "none"))
  ))

# lowess on its own (voom's trend fit), with and without ties in x
set.seed(7)
lx <- c(rnorm(200), rep(0.5, 5))
ly <- sin(lx) + rnorm(205, 0, 0.3)
save_fixture("lowess",
  inputs = list(x = lx, y = ly),
  outputs = list(f0.5 = lowess(lx, ly, f = 0.5), f0.3_iter0 = lowess(lx, ly, f = 0.3, iter = 0),
                 default = lowess(lx, ly)))

# ---------------------------------------------------------------------------
# Block design: duplicateCorrelation + gls.series
# 8 subjects x 2 conditions, subject random effect
# ---------------------------------------------------------------------------
set.seed(31)
nb <- 16
subject <- rep(1:8, each = 2)
cond <- factor(rep(c("pre", "post"), 8), levels = c("pre", "post"))
trtgrp <- factor(rep(c("X", "Y"), each = 8))
bdesign <- model.matrix(~ trtgrp * cond)
sb2 <- 0.1 * 4 / rchisq(G, df = 4)
rho_true <- 0.5
bbeta <- cbind(rnorm(G, 8, 2), 0, 0, 0)
bbeta[1:30, 3] <- rnorm(30, 0, 1)
bbeta[1:15, 4] <- rnorm(15, 0, 1)
subj_eff <- matrix(rnorm(G * 8), G, 8)[, subject] * sqrt(sb2 * rho_true)
yb <- bbeta %*% t(bdesign) + subj_eff + matrix(rnorm(G * nb), G, nb) * sqrt(sb2 * (1 - rho_true))
rownames(yb) <- sprintf("g%03d", 1:G)
yb_na <- yb
yb_na[matrix(runif(G * nb) < 0.05, G, nb)] <- NA
wb <- matrix(rgamma(G * nb, shape = 4, rate = 4), G, nb)
bcontr <- cbind(post_in_X = c(0, 0, 1, 0), post_in_Y = c(0, 0, 1, 1), interaction = c(0, 0, 0, 1))

block_case <- function(name, y, ...) {
  dc <- duplicateCorrelation(y, bdesign, block = subject, ...)
  fit <- lmFit(y, bdesign, block = subject, correlation = dc$consensus.correlation, ...)
  fitc <- contrasts.fit(fit, bcontr)
  save_fixture(name,
    inputs = list(y = y, design = bdesign, block = subject, contrasts = bcontr, ...),
    outputs = list(
      duplicateCorrelation = dc,
      lmFit = fit_out(fit),
      lmFit_correlation_0.3 = fit_out(lmFit(y, bdesign, block = subject, correlation = 0.3, ...)),
      eBayes = ebayes_variants(fit),
      contrasts.fit = fit_out(fitc),
      contrasts_eBayes = fit_out(eBayes(fitc)),
      topTable_F_contrasts = tt_out(topTable(eBayes(fitc), number = Inf, sort.by = "none"))
    ))
}
block_case("block", yb)
block_case("block_na", yb_na)
block_case("block_weights", yb, weights = wb)
block_case("block_na_weights", yb_na, weights = wb)

# ---------------------------------------------------------------------------
# General-covariance GLS references from nlme::gls (REML), per gene
# ---------------------------------------------------------------------------
set.seed(99)
Gs <- 40
nt <- 10
time <- 0:(nt - 1)
tdesign <- model.matrix(~ time + I(time^2))
ar_rho <- 0.6
R_ar1 <- ar_rho^abs(outer(time, time, "-"))
A <- matrix(rnorm(nt * nt), nt, nt)
S <- crossprod(A) + diag(nt)
R_gen <- cov2cor(S)                            # arbitrary SPD correlation matrix
L <- t(chol(R_ar1))
yt <- t(tdesign %*% rbind(rnorm(Gs, 5, 1), rnorm(Gs, 0, 0.3), rnorm(Gs, 0, 0.03)) +
          L %*% matrix(rnorm(nt * Gs), nt, Gs) * rep(sqrt(0.2 * 4 / rchisq(Gs, 4)), each = nt))
rownames(yt) <- sprintf("t%03d", 1:Gs)

gls_gene <- function(yi, corstr) {
  d <- data.frame(yi = yi, time = time, idx = seq_along(time), one = 1)
  g <- gls(yi ~ time + I(time^2), data = d, correlation = corstr, method = "REML")
  list(coefficients = unname(coef(g)), varBeta = unname(vcov(g)), sigma = g$sigma,
       logLik = as.numeric(logLik(g)),
       corStruct = unname(coef(g$modelStruct$corStruct, unconstrained = FALSE)))
}
gls_all <- function(make_cor) lapply(seq_len(Gs), function(i) gls_gene(yt[i, ], make_cor()))

save_fixture("gls_general",
  inputs = list(y = yt, design = tdesign, time = time, ar1_rho = ar_rho, R_general = R_gen),
  outputs = list(
    ar1_fixed = gls_all(function() corAR1(ar_rho, form = ~ idx | one, fixed = TRUE)),
    general_fixed = gls_all(function() corSymm(R_gen[lower.tri(R_gen)], form = ~ idx | one, fixed = TRUE)),
    ar1_estimated = gls_all(function() corAR1(0.3, form = ~ idx | one))
  ))

# ---------------------------------------------------------------------------
save_fixture("versions", inputs = list(),
  outputs = list(R = R.version.string, limma = as.character(packageVersion("limma")),
                 statmod = as.character(packageVersion("statmod")),
                 nlme = as.character(packageVersion("nlme")),
                 jsonlite = as.character(packageVersion("jsonlite")),
                 platform = R.version$platform,
                 blas = extSoftVersion()[["BLAS"]], lapack = La_library()))
