# Mengyang Gu, GNet (arXiv:2607.10735v3), Section 5.1 and Supplement
# Section S9.2, pp. 58-59. https://arxiv.org/src/2607.10735v3/anc/GNet_arXiv_SI.pdf
# Rows are design points. The models see unit-cube inputs.
# Only the Branin evaluator transforms coordinates to the native domain.
# No noise, centering or scaling is applied to the returned signal.

benchmark_dim <- function(name) {
  dims <- c(Branin = 2L, DetPep = 3L, Park = 4L)
  if (!is.character(name) || length(name) != 1L || is.na(name) ||
      !(name %in% names(dims))) {
    stop("Choose one benchmark from Branin, DetPep and Park.", call. = FALSE)
  }
  dims[[name]]
}

# Population SD of the noise-free response for independent uniform inputs.
# Reproduce these constants with Rscript tests/recompute_sd.R. Multiplying by
# 0.1 gives the noise SD in Section 5.1 without estimating it from test data.
benchmark_sd <- function(name) {
  benchmark_dim(name)  # validate the label
  c(Branin = 51.251217667641, DetPep = 7.225009650350, Park = 4.749738712305)[[name]]
}

benchmark_eval <- function(name, X) {
  p <- benchmark_dim(name)
  if (!is.matrix(X) || !is.numeric(X) || ncol(X) != p || nrow(X) < 1L ||
      any(!is.finite(X)) || any(X < 0 | X > 1)) {
    stop(sprintf("%s needs a nonempty numeric matrix with %d columns in [0, 1].",
                 name, p), call. = FALSE)
  }

  x1 <- X[, 1L]
  x2 <- X[, 2L]
  if (name == "Branin") {
    x1 <- 15 * x1 - 5
    x2 <- 15 * x2
    f <- (x2 - (5.1 / (4 * pi^2)) * x1^2 + (5 / pi) * x1 - 6)^2 +
      10 * (1 - 1 / (8 * pi)) * cos(x1) + 10
  } else if (name == "DetPep") {
    # Three-dimensional curved Dette-Pepelyshev function.
    x3 <- X[, 3L]
    f <- 4 * (x1 - 2 + 8 * x2 - 8 * x2^2)^2 +
      (3 - 4 * x2)^2 + 16 * sqrt(1 + x3) * (2 * x3 - 1)^2
  } else {
    # Park in S9.2. This form is finite even when x1 is zero.
    x3 <- X[, 3L]
    x4 <- X[, 4L]
    f <- 0.5 * (sqrt(x1^2 + (x2 + x3^2) * x4) - x1) +
      (x1 + 3 * x4) * exp(1 + sin(x3))
  }
  as.numeric(f)
}
