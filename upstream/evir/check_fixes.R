# Checks of the evir fixes against independent calculations.
#
#   Rscript check_fixes.R [library]
#
# loads evir from `library` (default: the usual library path). With evir
# 1.7-4 from CRAN most checks fail; with the patched evir all pass.

lib <- commandArgs(TRUE)[1]
suppressMessages(library(evir, lib.loc = if(is.na(lib)) NULL else lib))
Sys.setenv(TZ = "UTC")  # the datasets' times are midnight UTC
pdf(NULL)
data(danish); data(bmw); data(siemens); data(nidd.annual); data(nidd.thresh)

results <- list()
check <- function(id, what, ok, got = "") {
    ok <- isTRUE(ok)
    results[[length(results) + 1]] <<- ok
    cat(sprintf("%-4s %-4s %s%s\n", id, if(ok) "ok" else "FAIL", what,
                if(nzchar(got)) paste0(" [", got, "]") else ""))
}
quiet <- function(expr) {
    v <- NULL
    invisible(capture.output(suppressWarnings(v <- expr)))
    v
}
warns <- function(expr, pattern) {
    w <- character()
    withCallingHandlers(expr, warning = function(e) {
        w <<- c(w, conditionMessage(e)); invokeRestart("muffleWarning")
    })
    any(grepl(pattern, w))
}
section <- function(id, expr)  # an error is a failed check
    tryCatch(suppressWarnings(expr),
             error = function(e) check(id, paste("error:", conditionMessage(e)), FALSE))
fmt <- function(x) paste(format(signif(x, 6)), collapse = ", ")

# B1: Wald interval = the delta method g' V g
section("B1", {
    fit <- gpd(danish, 10)
    w <- gpd.q(tailplot(fit), 0.999, ci.type = "wald")
    xi <- fit$par.ests[["xi"]]; beta <- fit$par.ests[["beta"]]
    a <- (1 - 0.999)/(1 - fit$p.less.thresh)
    g <- c(beta * (-(a^-xi - 1)/xi^2 - a^-xi * log(a)/xi), (a^-xi - 1)/xi)
    se <- sqrt(drop(t(g) %*% fit$varcov %*% g))
    check("B1", "gpd.q Wald standard error = delta method", abs(w[[3]] - se) < 1e-9 * se,
          sprintf("%.4f vs %.4f", w[[3]], se))

})

# B2: xi = 0 and the support
section("B2", {
    x <- c(-3, -0.5, 0, 0.7, 2, 8)
    check("B2", "pgev(x, 0) = Gumbel", isTRUE(all.equal(pgev(x, 0), exp(-exp(-x)))))
    check("B2", "qgpd(p, 0) = exponential", isTRUE(all.equal(qgpd(c(0.1, 0.9), 0), qexp(c(0.1, 0.9)))))
    check("B2", "dgpd below the threshold = 0", identical(dgpd(-1, 0.5), 0), fmt(dgpd(-1, 0.5)))
    check("B2", "pgpd below the threshold = 0", identical(pgpd(-1, 0.5), 0), fmt(pgpd(-1, 0.5)))
    check("B2", "pgev below the lower end point = 0", identical(pgev(-3, 0.5), 0), fmt(pgev(-3, 0.5)))

})

# B3: short final block
section("B3", {
    check("B3", "gev(block = 10) warns about a short final block",
          warns(gev(nidd.thresh, block = 10), "final group"))

})

# B4: calendar blocks in time order
section("B4", {
    fit <- gev(bmw, "month")
    key <- format(as.POSIXct(attributes(bmw)$times), "%Y-%m")
    check("B4", "gev(block = \"month\")$data in time order",
          identical(fit$data, as.numeric(tapply(as.numeric(bmw), key, max))))
    tm <- seq(as.POSIXct("1990-10-25"), as.POSIXct("1991-12-31"), by = "day")
    set.seed(1)
    x <- structure(rexp(length(tm)), times = tm)  # daily data, 25 Oct 1990 to 1991
    lens <- as.numeric(table(format(tm, "%Y-%m")))
    r <- round(mean(lens[-c(1, length(lens))]))  # 30, without October 1990 and December 1991
    out <- exindex(x, "month", start = 2, end = 10)
    k <- round(length(x)/r)
    check("B4", "exindex leaves out the first and last months",
          isTRUE(all.equal(out[, "theta"], log(1 - out[, "K"]/k)/(r * log(1 - out[, "N"]/length(x))),
                           check.attributes = FALSE)), sprintf("r = %d", r))

})

# B5, B12: hill with non-positive data
section("B5", {
    check("B5", "hill(-bmw, end = 10^5) has no NA", !anyNA(hill(-bmw, end = 1e5)$y))
    h <- hill(-bmw, option = "quantile", p = 0.999, start = 50, end = 50)$y
    loss <- sort(-as.numeric(bmw), decreasing = TRUE)
    lk <- log(loss[loss > 0])
    xik <- mean(lk[1:50]) - lk[50]
    check("B12", "hill quantile uses the sample size", abs(h - loss[50] * (length(bmw) * 0.001/50)^-xik) < 1e-12,
          sprintf("%.4f; empirical %.4f", h, quantile(-as.numeric(bmw), 0.999)))

})

# B13: meplot(omit = )
section("B13", {
    nd <- length(unique(danish)) - 1
    check("B13", "meplot(omit = 0) has all points, no NA",
          length(meplot(danish, omit = 0)$x) == nd && !anyNA(meplot(danish, omit = 0)$y))
    check("B13", "meplot(omit = 3) drops 3 points", length(meplot(danish, omit = 3)$x) == nd - 3)

})

# B14: quant with ties
section("B14", {
    rd <- round(danish)
    qn <- quiet(quant(rd, p = 0.999, models = 1, start = 37, end = 37, ci = FALSE))
    f100 <- gpd(rd, nextremes = 37)  # ties: 45 exceedances
    check("B14", "quant = riskmeasures on the same fit (ties)",
          isTRUE(all.equal(qn["qest", 1], riskmeasures(f100, 0.999)[, "quantile"], check.attributes = FALSE)),
          sprintf("%d exceedances fitted", f100$n.exceed))

})

# B6: profile intervals solve lp(z) = cut, checked with an independent 1-D profile
section("B6", {
    gpdnll <- function(xi, beta, y) if(beta <= 0 || any(1 + xi * y/beta <= 0)) Inf else
        length(y) * log(beta) + (1 + 1/xi) * sum(log1p(xi * y/beta))
    fit <- gpd(danish, 10); y <- fit$data - 10
    a <- (1 - 0.999)/(1 - fit$p.less.thresh)
    lp.s <- function(s) -optimize(function(xi) gpdnll(xi, (1 - xi) * (s - 10)/((a^-xi - 1)/xi + 1), y),
                                  c(0.01, 0.99), tol = 1e-12)$objective
    sf <- gpd.sfall(tailplot(fit), 0.999)
    cut <- lp.s(sf[[2]]) - qchisq(0.95, 1)/2
    check("B6", "gpd.sfall interval: profile at both ends = cut-off",
          abs(lp.s(sf[[1]]) - cut) < 1e-5 && abs(lp.s(sf[[3]]) - cut) < 1e-5, fmt(sf))

})

# B7: rlevel.gev, checked with a brute-force profile (several starts)
section("B7", {
    gfit <- gev(nidd.annual)
    rl <- rlevel.gev(gfit, k.blocks = 100)
    z <- nidd.annual; yp <- -log(1 - 1/100)
    gevnll <- function(th, r) {
        xi <- th[1]; s <- th[2]; mu <- r - s * (yp^-xi - 1)/xi
        t <- 1 + xi * (z - mu)/s
        if(s <= 0 || any(t <= 0)) Inf else length(z) * log(s) + (1 + 1/xi) * sum(log(t)) + sum(t^(-1/xi))
    }
    lp.r <- function(r) -min(sapply(list(c(0.1, 50), c(-0.2, 80), c(0.4, 30), gfit$par.ests[1:2]),
        function(st) tryCatch(optim(st, gevnll, r = r, control = list(reltol = 1e-14, maxit = 1e4))$value,
                              error = function(e) Inf)))
    cut <- max(lp.r(rl[2]), -gfit$nllh.final) - qchisq(0.95, 1)/2
    check("B7", "rlevel.gev interval: profile at both ends = cut-off",
          abs(lp.r(rl[1]) - cut) < 1e-3 && abs(lp.r(rl[3]) - cut) < 1e-3, fmt(rl))

})

# B10: PWM warning text
section("B10", {
    check("B10", "PWM warning reads 'for PWM'",
          warns(gpd(danish, 5, method = "pwm"), "available for PWM"))

})

# B16, B17, B21: gpdbiv
section("B16", {
    check("B16", "gpdbiv refuses series of unequal length",
          inherits(try(gpdbiv(-bmw, -siemens[-1], ne1 = 100, ne2 = 100), silent = TRUE), "try-error"))
    s2 <- -as.numeric(siemens); s2[10] <- NA
    bv <- quiet(gpdbiv(-as.numeric(bmw), s2, ne1 = 100, ne2 = 100))
    check("B16", "gpdbiv ignores a pair with an NA", is.finite(bv$nllh.final))
    bv <- quiet(gpdbiv(-bmw, -siemens, ne1 = 100, ne2 = 100))
    ip <- quiet(interpret.gpdbiv(bv, 0.2, 0.2))
    Z <- function(v, u, lam, xi, s) (1 + xi * (v - u)/s)^(1/xi)/lam
    z1 <- Z(0.2, bv$u1, bv$lambda1, bv$par.ests1[[1]], bv$par.ests1[[2]])
    z2 <- Z(0.2, bv$u2, bv$lambda2, bv$par.ests2[[1]], bv$par.ests2[[2]])
    p12 <- 1/z1 + 1/z2 - exp(bv$alpha * log(z1^(-1/bv$alpha) + z2^(-1/bv$alpha)))
    check("B17", "P(X > x, Y > y) without cancellation", abs(ip[3] - p12) < 1e-9 * p12,
          sprintf("%.6g vs %.6g", ip[3], p12))
    bv$alpha <- 0.005
    ip <- quiet(interpret.gpdbiv(bv, 0.05, 0.05))
    check("B21", "alpha = 0.005: conditional probabilities <= 1", all(ip[5:6] <= 1), fmt(ip[5:6]))

})

# B18: pot on data out of time order
section("B18", {
    x <- -bmw
    set.seed(2)
    o <- sample(length(x))
    xs <- structure(as.numeric(x)[o], times = attributes(x)$times[o])
    p1 <- quiet(pot(x, threshold = 0.025, picture = FALSE))
    p2 <- quiet(pot(xs, threshold = 0.025, picture = FALSE))
    check("B18", "pot does not depend on the row order",
          isTRUE(all.equal(p1$par.ests, p2$par.ests)), fmt(p2$par.ests - p1$par.ests))

})

# B19: pot far from 0
section("B19", {
    a1 <- quiet(pot(danish, threshold = 5))
    a2 <- quiet(pot(danish + 1000, threshold = 1005))
    check("B19", "pot(danish + 1000, 1005) finds the xi of pot(danish, 5)",
          abs(a1$par.ests[["xi"]] - a2$par.ests[["xi"]]) < 1e-3,
          sprintf("%.4f vs %.4f", a2$par.ests[["xi"]], a1$par.ests[["xi"]]))

})

# B22: irregular fits
section("B22", {
    set.seed(1)
    check("B22", "gpd warns when xi < -0.5", warns(gpd(rbeta(2000, 1, 1.5), 0.3), "not regular"))

})

# riskmeasures: no expected shortfall for xi >= 1
section("ES", {
    fit <- gpd(danish, 10); fit$par.ests[["xi"]] <- 1.2
    check("ES", "riskmeasures: expected shortfall Inf for xi >= 1",
          riskmeasures(fit, 0.99)[, "sfall"] == Inf, fmt(riskmeasures(fit, 0.99)[, "sfall"]))
})

ok <- unlist(results)
cat(sprintf("\n%d of %d checks pass\n", sum(ok), length(ok)))
