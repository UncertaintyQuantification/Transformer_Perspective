# One response coordinate: the PPGP predictive mean reduces to a scalar GP.
# Attach RobustGaSP in the runner so its S4 predict method is available.
fit_gp <- function(X, y, Xtest, chunk = 256L) {
  if (!is.matrix(X) || !is.numeric(X) || nrow(X) < 2L || ncol(X) < 1L ||
      !is.matrix(Xtest) || !is.numeric(Xtest) || nrow(Xtest) < 1L ||
      ncol(Xtest) != ncol(X) || !is.numeric(y) || length(y) != nrow(X) ||
      any(!is.finite(X)) || any(!is.finite(Xtest)) || any(!is.finite(y))) {
    stop("GP requires finite, conformable training and test matrices and one response per row.")
  }
  if (!is.numeric(chunk) || length(chunk) != 1L || !is.finite(chunk) ||
      chunk < 1 || chunk != floor(chunk)) {
    stop("GP prediction chunk must be a positive integer.")
  }
  chunk <- as.integer(min(chunk, nrow(Xtest)))

  # The raw response and input coordinates are used directly. Keep the package
  # log from all optimization starts, including its printed convergence flags.
  start <- proc.time()[["elapsed"]]
  fit_log <- utils::capture.output({
    fit <- RobustGaSP::rgasp(
      design = X, response = matrix(y, ncol = 1L),
      zero.mean = "Yes", nugget.est = TRUE,
      kernel_type = "matern_5_2", isotropic = FALSE, method = "post_mode"
    )
  })
  train_sec <- proc.time()[["elapsed"]] - start
  beta <- as.numeric(fit@beta_hat)
  nugget <- as.numeric(fit@nugget)
  sigma2 <- as.numeric(fit@sigma2_hat)
  if (length(beta) != ncol(X) || any(!is.finite(beta)) || any(beta <= 0) ||
      length(nugget) != 1L || !is.finite(nugget) || nugget < 0 ||
      length(sigma2) != 1L || !is.finite(sigma2) || sigma2 <= 0) {
    stop("RobustGaSP returned invalid fitted parameters.\n", paste(fit_log, collapse = "\n"))
  }

  # Bound distance and cross-covariance storage by predicting blocks of rows.
  start <- proc.time()[["elapsed"]]
  pred <- numeric(nrow(Xtest))
  for (first in seq.int(1L, nrow(Xtest), by = chunk)) {
    ix <- seq.int(first, min(first + chunk - 1L, nrow(Xtest)))
    mu <- predict(fit, testing_input = Xtest[ix, , drop = FALSE],
                  interval_data = FALSE, outasS3 = TRUE)$mean
    if (length(mu) != length(ix) || any(!is.finite(mu))) {
      stop("RobustGaSP returned invalid predictions at test row ", first, ".")
    }
    pred[ix] <- as.numeric(mu)
  }
  predict_sec <- proc.time()[["elapsed"]] - start
  list(pred = pred, nugget = nugget, beta = beta, sigma2 = sigma2,
       train_sec = train_sec, predict_sec = predict_sec, log = fit_log)
}
