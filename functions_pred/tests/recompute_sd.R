# Optional check: Rscript tests/recompute_sd.R. Base R only, no random draws.
local({
  args <- grep("^--file=", commandArgs(FALSE), value = TRUE)
  root <- if (length(args) && basename(sub("^--file=", "", args[1L])) == "recompute_sd.R") {
    dirname(dirname(normalizePath(sub("^--file=", "", args[1L]))))
  } else if (file.exists("R/benchmarks.R")) "." else ".."
  source(file.path(root, "R", "benchmarks.R"), local = TRUE)

  # Golub-Welsch nodes and weights for Gauss-Legendre quadrature on [0,1].
  n <- 48L
  j <- seq_len(n - 1L)
  J <- matrix(0, n, n)
  J[cbind(j, j + 1L)] <- j / sqrt(4 * j^2 - 1)
  eig <- eigen(J + t(J), symmetric = TRUE)

  recompute <- function(name) {
    z <- (eig$values + 1) / 2
    w <- eig$vectors[1L, ]^2
    if (name == "Park") {
      # The substitution x = z^2 on every axis resolves the square root
      # near the origin. The Jacobian is included in each axis weight.
      w <- 2 * z * w
      z <- z^2
    }
    d <- benchmark_dim(name)
    # Hold one coordinate fixed per slice to avoid storing the full 4D grid.
    idx <- as.matrix(expand.grid(rep(list(seq_len(n)), d - 1L)))
    X <- matrix(z[idx], nrow = nrow(idx))
    weights <- Reduce("*", lapply(seq_len(d - 1L), function(k) w[idx[, k]]))
    m1 <- m2 <- 0
    for (i in seq_len(n)) {
      signal <- benchmark_eval(name, cbind(X, z[i]))
      m1 <- m1 + w[i] * sum(weights * signal)
      m2 <- m2 + w[i] * sum(weights * signal^2)
    }
    sqrt(m2 - m1^2)
  }

  for (name in c("Branin", "DetPep", "Park")) {
    value <- recompute(name)
    cat(sprintf("%-7s  %.12f\n", name, value))
    stopifnot(abs(value - benchmark_sd(name)) < 1e-10)
  }
})
