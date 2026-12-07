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

cat("R", R.version.string, "evir", as.character(packageVersion("evir")), "\n",
    file = file.path(out_dir, "VERSION"))
