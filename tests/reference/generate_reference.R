# Generate reference outputs from R's evir for the evip test-suite.
#
#   Rscript tests/reference/generate_reference.R tests/reference/fixtures
#
# Each fixture is a JSON file. Numbers are written as strings in C99 hex-float
# notation (sprintf("%a")), which is bit-exact; NA is written as null, and
# Inf / -Inf / NaN as "Inf" / "-Inf" / "NaN" (Python: float.fromhex accepts
# all of these). Numeric vectors are always JSON arrays, even of length 1.
# No packages beyond evir are needed.

suppressPackageStartupMessages(library(evir))
# Calendar blocks in evir depend on the session time zone (as.POSIXlt) and on
# string collation (tapply over pasted keys); pin both so fixtures are stable.
Sys.setenv(TZ = "UTC")
invisible(Sys.setlocale("LC_COLLATE", "C"))
args <- commandArgs(trailingOnly = TRUE)
out_dir <- if (length(args)) args[1] else "fixtures"
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)

# ---- minimal JSON writer ---------------------------------------------------
json_str <- function(s) paste0('"', gsub('"', '\\\\"', s), '"')
to_json <- function(x, indent = "") {
  nxt <- paste0(indent, "  ")
  if (is.null(x)) return("null")
  if (is.list(x)) {
    nms <- names(x)
    if (is.null(nms)) {
      items <- vapply(x, to_json, "", indent = nxt)
      return(paste0("[\n", nxt, paste(items, collapse = paste0(",\n", nxt)),
                    "\n", indent, "]"))
    }
    items <- mapply(function(k, v) paste0(json_str(k), ": ", to_json(v, nxt)),
                    nms, x)
    return(paste0("{\n", nxt, paste(items, collapse = paste0(",\n", nxt)),
                  "\n", indent, "}"))
  }
  if (is.character(x)) {
    if (length(x) == 1) return(json_str(x))
    return(paste0("[", paste(json_str(x), collapse = ", "), "]"))
  }
  if (is.logical(x) && all(is.na(x) == FALSE) && length(x) == 1)
    return(if (x) "true" else "false")
  x <- as.numeric(x)
  s <- ifelse(is.na(x) & !is.nan(x), "null", json_str(sprintf("%a", x)))
  paste0("[", paste(s, collapse = ", "), "]")
}
save_fixture <- function(obj, name) {
  writeLines(to_json(obj), file.path(out_dir, paste0(name, ".json")))
  cat("wrote", name, "\n")
}
# Evaluate an expression, turning warnings into nothing and errors into NULL.
quiet <- function(expr) tryCatch(suppressWarnings(expr), error = function(e) NULL)

# ---- Phase 1: distributions -------------------------------------------------
# Grids include points outside the support, where evir's formulas are not
# meaningful; evip's legacy=True must reproduce them exactly, while the
# default (fixed) behaviour is compared only inside the support.
xis    <- c(-0.7, -0.25, -1e-4, 0, 1e-4, 0.3, 1, 2.5)
locs   <- c(0, 1.5)
scales <- c(1, 2.7)
x      <- c(-6, -3.3, -1, -0.5, 0, 0.25, 0.5, 1, 2, 3.7, 7.5, 20, 100)
p      <- c(0, 1e-10, 0.001, 0.05, 0.25, 0.5, 0.75, 0.9, 0.99, 0.999999, 1)
cases <- list()
for (xi in xis) for (loc in locs) for (sc in scales) {
  cases[[length(cases) + 1]] <- list(
    xi = xi, loc = loc, scale = sc, x = x, p = p,
    dgev = dgev(x, xi, loc, sc), pgev = pgev(x, xi, loc, sc),
    qgev = qgev(p, xi, loc, sc),
    dgpd = dgpd(x, xi, loc, sc), pgpd = pgpd(x, xi, loc, sc),
    qgpd = qgpd(p, xi, loc, sc))
}
save_fixture(list(evir_version = as.character(packageVersion("evir")),
                  cases = cases), "distributions")

# ---- Phase 1: findthresh ----------------------------------------------------
data(danish)
data(bmw)
ties <- c(5, 3, 3, 3, 2, 2, 1, 1, 1, 1, 0.5, 7, 7)
save_fixture(list(
  danish_ne = c(1:30, 50, 100, 250, 500, 1000, 2000, 2166, 2167),
  danish = findthresh(danish, c(1:30, 50, 100, 250, 500, 1000, 2000, 2166, 2167)),
  bmw_ne = c(1, 10, 100, 500, 1000, 3000, 6146),
  bmw = findthresh(bmw, c(1, 10, 100, 500, 1000, 3000, 6146)),
  ties_data = ties, ties_ne = seq_along(ties),
  ties = findthresh(ties, seq_along(ties))), "findthresh")

# ---- Phase 1: decluster -----------------------------------------------------
exceed <- function(series, u)
  structure(as.numeric(series)[series > u], times = attributes(series)$times[series > u])
dc <- list()
for (cfg in list(list("danish", danish, 10, 1), list("danish", danish, 10, 5),
                 list("danish", danish, 5, 20), list("bmw", -bmw, 0.03, 3),
                 list("bmw", -bmw, 0.025, 10))) {
  ex <- exceed(cfg[[2]], cfg[[3]])
  d <- decluster(ex, run = cfg[[4]], picture = FALSE)
  dc[[length(dc) + 1]] <- list(
    dataset = cfg[[1]], negate = cfg[[1]] == "bmw", threshold = cfg[[3]],
    run = cfg[[4]], values = as.numeric(d),
    days = as.numeric(attributes(d)$times) / 86400)
}
# numeric times (what pot() uses when the data have no dates)
set.seed(1)
y <- rexp(400)
ynum <- structure(y[y > 2], times = (1:400)[y > 2])
d <- decluster(ynum, run = 4, picture = FALSE)
dc[[length(dc) + 1]] <- list(dataset = "numeric", y = y, threshold = 2, run = 4,
                             values = as.numeric(d), times = attributes(d)$times)
too_large <- is.null(quiet(decluster(exceed(danish, 10), run = 5000, picture = FALSE)))
save_fixture(list(cases = dc, run_too_large_errors = too_large), "decluster")

# ---- Phase 1: R helpers ------------------------------------------------------
sp <- list()
set.seed(42)
for (n in c(2, 3, 4, 5, 9, 25)) {
  xs <- sort(runif(n, 0, 10)); ys <- sin(xs) + rnorm(n, sd = 0.1)
  s <- spline(xs, ys, n = 200)
  sp[[length(sp) + 1]] <- list(x = xs, y = ys, n = 200, sx = s$x, sy = s$y)
}
# unsorted input with ties (regularize.values with ties = mean)
xs <- c(3, 1, 2, 2, 5, 4, 4, 4); ys <- c(1, 0, 2, 4, 3, 1, 2, 6)
s <- spline(xs, ys, n = 37)
sp[[length(sp) + 1]] <- list(x = xs, y = ys, n = 37, sx = s$x, sy = s$y)
# decreasing x, n = 3 * length(x) default
xs <- c(9, 7, 4, 2, 1); ys <- c(1, 3, 2, 5, 4)
s <- spline(xs, ys)
sp[[length(sp) + 1]] <- list(x = xs, y = ys, n = 15, sx = s$x, sy = s$y)

pp <- lapply(c(1:12, 50, 2167), function(n) list(n = n, p = ppoints(n)))

seqs <- lapply(list(c(500, 15, 30), c(2167, 15, 30), c(1, 263.25, 50),
                    c(0, 1, 1000), c(10, 10, 5), c(3, 7, 2)),
               function(a) list(from = a[1], to = a[2], n = a[3],
                                seq = seq(from = a[1], to = a[2], length = a[3]),
                                trunc = trunc(seq(from = a[1], to = a[2], length = a[3]))))

# optimHess, both on a smooth test function and on evir's own GPD likelihood
rosen <- function(th) 100 * (th[2] - th[1]^2)^2 + (1 - th[1])^2 + exp(th[3] * th[1])
gpd_nll <- function(theta, tmp) {
  xi <- theta[1]; beta <- theta[2]
  if (beta <= 0 || ((xi <= 0) && (max(tmp) > -beta / xi))) return(1e6)
  y <- log(1 + (xi * tmp) / beta) / xi
  length(tmp) * log(beta) + (1 + xi) * sum(y)
}
exc <- as.numeric(danish[danish > 10]) - 10
fit <- optim(c(0.5, 7), gpd_nll, hessian = TRUE, tmp = exc)
oh <- list(
  rosen_par = c(0.3, -1.2, 0.5), rosen_hess = optimHess(c(0.3, -1.2, 0.5), rosen),
  gpd_excess = exc, gpd_par = fit$par, gpd_hess = fit$hessian,
  gpd_par2 = c(0.4, 8), gpd_hess2 = optimHess(c(0.4, 8), gpd_nll, tmp = exc))
save_fixture(list(spline = sp, ppoints = pp, seq = seqs, optimhess = oh), "rcompat")

# ---- Phase 2: gpd, riskmeasures, gev, gumbel ---------------------------------
data(nidd.annual)
data(nidd.thresh)
data(siemens)
data(spto87)
tight <- list(reltol = 1e-14, maxit = 1e5)
fitinfo <- function(f) list(par_ests = f$par.ests, par_ses = f$par.ses,
                            varcov = as.numeric(f$varcov),
                            nllh_final = f$nllh.final,
                            converged = if (is.na(f$converged)) NULL else f$converged)
set.seed(7)
bdata <- rbeta(3000, 2, 3)   # bounded tail: xi < 0
gpd_cases <- list(
  list(name = "danish_u10",   data = "danish",      threshold = 10),
  list(name = "danish_ne200", data = "danish",      nextremes = 200),
  list(name = "nidd_u70",     data = "nidd.thresh", threshold = 70),
  list(name = "bmwloss_ne150", data = "-bmw",       nextremes = 150),
  list(name = "beta_u06",     data = "beta",        threshold = 0.6))
getdata <- function(nm) switch(nm, danish = danish, nidd.thresh = nidd.thresh,
                               "-bmw" = -bmw, beta = bdata, NULL)
`%||%` <- function(a, b) if (is.null(a)) b else a
gpd_out <- list()
for (cs in gpd_cases) {
  x <- as.numeric(getdata(cs$data))
  u <- if (is.null(cs$threshold)) NA else cs$threshold
  ne <- if (is.null(cs$nextremes)) NA else cs$nextremes
  r <- list(name = cs$name, data = cs$data, threshold_arg = u, nextremes_arg = ne)
  if (cs$data == "beta") r$values <- x
  for (cfg in list(list("ml_observed", "ml", "observed", list()),
                   list("ml_expected", "ml", "expected", list()),
                   list("ml_observed_tight", "ml", "observed", tight),
                   list("pwm", "pwm", "observed", list()))) {
    f <- suppressWarnings(if (length(cfg[[4]]))
      gpd(x, threshold = u, nextremes = ne, method = cfg[[2]],
          information = cfg[[3]], control = cfg[[4]])
    else gpd(x, threshold = u, nextremes = ne, method = cfg[[2]], information = cfg[[3]]))
    r[[cfg[[1]]]] <- c(fitinfo(f), list(threshold = f$threshold,
                       n_exceed = f$n.exceed, p_less_thresh = f$p.less.thresh))
  }
  gpd_out[[length(gpd_out) + 1]] <- r
}
fd <- gpd(danish, threshold = 10)
rm_p <- c(0.95, 0.99, 0.995, 0.999, 0.9999)
rmeas <- riskmeasures(fd, rm_p)

gev_cases <- list(
  list(name = "nidd_annual",      data = "nidd.annual", block = NA),
  list(name = "bmw_semester",     data = "bmw",   block = "semester"),
  list(name = "bmwloss_quarter",  data = "-bmw",  block = "quarter"),
  list(name = "danish_month",     data = "danish", block = "month"),
  list(name = "spto87loss_year",  data = "-spto87", block = "year"),
  list(name = "siemensloss_b100", data = "-siemens", block = 100),
  list(name = "bmw_b50",          data = "bmw",   block = 50))
getdata2 <- function(nm) switch(nm, nidd.annual = nidd.annual, bmw = bmw,
  "-bmw" = structure(-as.numeric(bmw), times = attributes(bmw)$times),
  danish = danish,
  "-spto87" = structure(-as.numeric(spto87), times = attributes(spto87)$times),
  "-siemens" = -siemens, NULL)
gev_out <- list()
for (cs in gev_cases) {
  x <- getdata2(cs$data)
  r <- list(name = cs$name, data = cs$data, block = cs$block)
  f <- suppressWarnings(gev(x, block = cs$block))
  r$default <- c(fitinfo(f), list(maxima = f$data, n = f$n, n_all = f$n.all))
  f <- suppressWarnings(gev(x, block = cs$block, control = tight))
  r$tight <- c(fitinfo(f), list(maxima = f$data))
  if (!is.character(cs$block)) {
    g <- suppressWarnings(gumbel(x, block = cs$block))
    r$gumbel <- c(fitinfo(g), list(maxima = g$data))
    g <- suppressWarnings(gumbel(x, block = cs$block, control = tight))
    r$gumbel_tight <- fitinfo(g)
  }
  gev_out[[length(gev_out) + 1]] <- r
}
save_fixture(list(gpd = gpd_out,
                  riskmeasures = list(p = rm_p, quantile = rmeas[, "quantile"],
                                      sfall = rmeas[, "sfall"]),
                  gev = gev_out), "fits")

# ---- Phase 3: exploratory data analysis -------------------------------------
pdf(NULL)  # evir's EDA functions always plot; discard the graphics
qcat <- function(expr) { capture.output(r <- expr); r }  # silence cat() notes
eda <- list()
eda$emplot <- lapply(list("danish", "nidd.thresh"), function(nm) {
  r <- emplot(getdata(nm) %||% get(nm)); list(data = nm, x = r$x, y = r$y) })
ties2 <- c(1, 2, 2, 3, 3, 3, 4, 5, 5, 6, 7, 7, 7, 7, 8, 9, 10, 10)
eda$meplot <- lapply(list(list("danish", 3), list("-bmw", 3), list("danish", 0),
                          list("ties", 2)), function(cs) {
  x <- if (cs[[1]] == "ties") ties2 else getdata(cs[[1]])
  r <- meplot(x, omit = cs[[2]]); list(data = cs[[1]], omit = cs[[2]], x = r$x, y = r$y) })
eda$qplot <- lapply(list(list("danish", 0, NA, NA), list("danish", 0.5, NA, 10),
                         list("danish", 0, 50, 5), list("-bmw", 0.2, NA, 0.02)),
  function(cs) {
    x <- getdata(cs[[1]])
    r <- qplot(x, xi = cs[[2]], trim = cs[[3]], threshold = cs[[4]])
    list(data = cs[[1]], xi = cs[[2]], trim = cs[[3]], threshold = cs[[4]],
         x = r$x, y = r$y, coef = lsfit(r$x, r$y)$coef) })
hill_out <- list()
for (cs in list(list("danish", "alpha", 15, NA, NA), list("danish", "xi", 15, 500, NA),
                list("danish", "quantile", 15, NA, 0.999),
                list("-bmw", "xi", 20, NA, NA), list("-bmw", "quantile", 20, 800, 0.999),
                list("danish", "alpha", 5, 100, NA))) {
  x <- getdata(cs[[1]])
  r <- qcat(hill(x, option = cs[[2]], start = cs[[3]], end = cs[[4]], p = cs[[5]]))
  hill_out[[length(hill_out) + 1]] <- list(data = cs[[1]], option = cs[[2]],
    start = cs[[3]], end = cs[[4]], p = cs[[5]], x = r$x, y = r$y)
}
eda$hill <- hill_out
eda$records <- lapply(list("danish", "-bmw", "nidd.thresh"), function(nm) {
  r <- records(getdata(nm) %||% get(nm), do.plot = FALSE)
  list(data = nm, number = r$number, record = r$record, trial = r$trial,
       expected = r$expected, se = r$se) })
ex_out <- list()
for (cs in list(list("-bmw", "semester", 5, NA), list("-bmw", "quarter", 5, NA),
                list("-bmw", "month", 5, NA), list("-bmw", 100, 5, NA),
                list("danish", "month", 5, NA), list("-spto87", "year", 2, NA),
                list("-bmw", 50, 10, 60))) {
  x <- getdata2(cs[[1]])
  r <- exindex(x, block = cs[[2]], start = cs[[3]], end = cs[[4]])
  ex_out[[length(ex_out) + 1]] <- list(data = cs[[1]], block = cs[[2]],
    start = cs[[3]], end = cs[[4]], N = r[, "N"], K = r[, "K"], un = r[, "un"],
    theta2 = r[, "theta2"], theta = r[, "theta"])
}
eda$exindex <- ex_out
invisible(dev.off())
save_fixture(eda, "eda")

# ---- Phase 4: shape, quant, gpd.q, gpd.sfall, rlevel.gev ---------------------
pdf(NULL)
ph4 <- list()
ph4$shape <- lapply(list(list("danish", 30, 15, 500), list("-bmw", 20, 30, 800)),
  function(cs) {
    m <- shape(getdata(cs[[1]]), models = cs[[2]], start = cs[[3]], end = cs[[4]])
    list(data = cs[[1]], models = cs[[2]], start = cs[[3]], end = cs[[4]],
         threshold = m["threshold", ], shape = m["shape", ], se = m["se", ],
         exceedances = m["exceedances", ]) })
ph4$quant <- lapply(list(list("danish", 0.999, 30, 15, 500), list("-bmw", 0.995, 20, 40, 800)),
  function(cs) {
    m <- qcat(quant(getdata(cs[[1]]), p = cs[[2]], models = cs[[3]], start = cs[[4]],
                    end = cs[[5]]))
    list(data = cs[[1]], p = cs[[2]], models = cs[[3]], start = cs[[4]], end = cs[[5]],
         threshold = m["threshold", ], qest = m["qest", ], exceedances = m["exceedances", ],
         lower = m["lower", ], upper = m["upper", ]) })
gq <- list()
for (cs in list(list("danish", 10, NA, 0.999), list("danish", 10, NA, 0.99),
                list("danish", NA, 200, 0.995), list("-bmw", NA, 150, 0.999),
                list("nidd.thresh", 70, NA, 0.99))) {
  f <- gpd(getdata(cs[[1]]), threshold = cs[[2]], nextremes = cs[[3]])
  tp <- tailplot(f)
  r <- list(data = cs[[1]], threshold_arg = cs[[2]], nextremes_arg = cs[[3]], p = cs[[4]],
            par_ests = f$par.ests, plotmax = tp$plotmax,
            q_lik = gpd.q(tp, cs[[4]]), q_wald = gpd.q(tp, cs[[4]], ci.type = "wald"),
            sfall = gpd.sfall(tp, cs[[4]]),
            q_lik99 = gpd.q(tp, cs[[4]], ci.p = 0.99, like.num = 80))
  # the excess-distribution ("eplot") curve that plot.gpd's first panel returns
  ep <- list(lastfit = f, type = "eplot", dist = "gpd", plotmin = f$threshold,
             plotmax = max(f$data) * 1.5, alog = "x")
  plot(1)
  r$q_eplot <- gpd.q(ep, 0.99)
  gq[[length(gq) + 1]] <- r
}
ph4$gpdq <- gq
rl <- list()
for (cs in list(list("nidd.annual", NA, 20), list("nidd.annual", NA, 100),
                list("-bmw", "semester", 10), list("-siemens", 100, 50))) {
  f <- gev(getdata2(cs[[1]]), block = cs[[2]])
  rl[[length(rl) + 1]] <- list(data = cs[[1]], block = cs[[2]], k_blocks = cs[[3]],
    par_ests = f$par.ests, nllh_final = f$nllh.final,
    rlevel = rlevel.gev(f, k.blocks = cs[[3]]))
}
ph4$rlevel <- rl
invisible(dev.off())
save_fixture(ph4, "phase4")

# ---- Phase 5: pot (point-process POT) -----------------------------------------
pdf(NULL)
potinfo <- function(f) c(fitinfo(f), list(
  threshold = f$threshold, n = f$n, n_exceed = f$n.exceed, span = f$span,
  p_less_thresh = f$p.less.thresh, intensity = f$intensity,
  values = as.numeric(f$data),
  days = if (inherits(attributes(f$data)$times, "POSIXt"))
           as.numeric(attributes(f$data)$times) / 86400 else attributes(f$data)$times))
pot_out <- list()
for (cs in list(list("danish", 10, NA, NA), list("danish", NA, 150, NA),
                list("danish", 10, NA, 20), list("-bmw", 0.025, NA, 5),
                list("-bmw", NA, 200, NA), list("nidd.thresh", 75, NA, NA),
                list("-siemens", 0.03, NA, 10))) {
  x <- getdata2(cs[[1]]) %||% getdata(cs[[1]])
  f <- qcat(pot(x, threshold = cs[[2]], nextremes = cs[[3]], run = cs[[4]],
                picture = FALSE))
  ft <- qcat(pot(x, threshold = cs[[2]], nextremes = cs[[3]], run = cs[[4]],
                 picture = FALSE, control = tight))
  lc <- list(lastfit = f, type = "tail", dist = "gpd", plotmin = f$threshold,
             plotmax = max(as.numeric(f$data)) * 1.5, alog = "xy")
  plot(1)
  pot_out[[length(pot_out) + 1]] <- list(
    data = cs[[1]], threshold_arg = cs[[2]], nextremes_arg = cs[[3]], run = cs[[4]],
    default = potinfo(f), tight = potinfo(ft),
    gpdq = gpd.q(lc, 0.999), sfall = gpd.sfall(lc, 0.999),
    risk = as.numeric(riskmeasures(f, c(0.99, 0.999))[, c("quantile", "sfall")]))
}
invisible(dev.off())
save_fixture(list(pot = pot_out), "pot")

# ---- Phase 6: gpdbiv, interpret.gpdbiv ----------------------------------------
bvinfo <- function(f) list(
  u1 = f$u1, u2 = f$u2, ne1 = f$ne1, ne2 = f$ne2, lambda1 = f$lambda1,
  lambda2 = f$lambda2, alpha = f$alpha, alpha_se = f$alpha.se,
  par_ests1 = f$par.ests1, par_ses1 = f$par.ses1, par_ests2 = f$par.ests2,
  par_ses2 = f$par.ses2, converged = f$convergence %||% f$converged,
  nllh_final = f$nllh.final, data1 = f$data1, delta1 = as.numeric(f$delta1),
  data2 = f$data2, delta2 = as.numeric(f$delta2))
bv_out <- list()
pts <- list(c(0.05, 0.05), c(0.04, 0.06), c(0.1, 0.1))
for (cs in list(list(100, 100, NA, NA, FALSE), list(100, 100, NA, NA, TRUE),
                list(NA, NA, 0.03, 0.025, FALSE), list(NA, 150, 0.03, NA, TRUE))) {
  args <- list(-bmw, -siemens, u1 = cs[[3]], u2 = cs[[4]], ne1 = cs[[1]],
               ne2 = cs[[2]], global = cs[[5]])
  f <- suppressWarnings(do.call(gpdbiv, args))
  ft <- suppressWarnings(do.call(gpdbiv, c(args, list(method = "Nelder-Mead",
                                 control = list(reltol = 1e-14, maxit = 1e5)))))
  f0 <- suppressWarnings(do.call(gpdbiv, c(args, list(control = list(maxit = 0)))))
  bv_out[[length(bv_out) + 1]] <- list(
    ne1 = cs[[1]], ne2 = cs[[2]], u1_arg = cs[[3]], u2_arg = cs[[4]], global = cs[[5]],
    default = bvinfo(f), tight = bvinfo(ft), nllh_start = f0$nllh.final,
    interpret = lapply(pts, function(p) list(x = p[1], y = p[2],
      probs = qcat(interpret.gpdbiv(f, p[1], p[2])))))
}
save_fixture(list(gpdbiv = bv_out), "bvpot")

# ---- Phase 7: plotting helpers (lowess, acf) ---------------------------------
gd <- gpd(danish, 10); res_d <- log(1 + gd$par.ests[1] * (gd$data - 10) / gd$par.ests[2]) / gd$par.ests[1]
pb <- qcat(pot(-bmw, 0.025, run = 5, picture = FALSE))
gaps_b <- as.numeric(diff(as.POSIXct(attributes(pb$data)$times)), units = "days") * pb$intensity
tx <- round(nidd.thresh / 5); ty <- as.numeric(seq_along(nidd.thresh)) %% 7
lw <- list(
  list(x = seq_along(res_d), y = as.numeric(res_d), f = 2/3, iter = 3),
  list(x = seq_along(gaps_b), y = gaps_b, f = 2/3, iter = 3),
  list(x = as.numeric(tx), y = ty, f = 0.3, iter = 0),
  list(x = as.numeric(tx), y = ty, f = 2/3, iter = 3))
for (i in seq_along(lw)) {
  l <- lowess(lw[[i]]$x, lw[[i]]$y, f = lw[[i]]$f, iter = lw[[i]]$iter)
  lw[[i]]$fit_x <- l$x; lw[[i]]$fit_y <- l$y
}
save_fixture(list(lowess = lw,
                  acf = list(x = gaps_b, acf = as.numeric(acf(gaps_b, lag.max = 20, plot = FALSE)$acf),
                             acf_default = as.numeric(acf(res_d, plot = FALSE)$acf))),
             "plothelpers")

cat("R", R.version.string, "evir", as.character(packageVersion("evir")), "\n",
    file = file.path(out_dir, "VERSION"))
