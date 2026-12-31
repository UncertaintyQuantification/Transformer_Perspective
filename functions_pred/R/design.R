# One seed per repetition. Seed values determine the random draws, while
# rep_id is just the position in the list and the index used in filenames.
run_seeds <- function(cfg) {
  ids <- cfg$seeds
  if (is.null(ids)) {
    n <- cfg$repetitions
    if (!is.numeric(n) || length(n)!=1L || !is.finite(n) || n!=floor(n) ||
        n<1 || n>999) stop("Provide a repetition count from 1 to 999.")
    return(seq_len(n))
  }
  if (!is.numeric(ids) || !is.null(dim(ids)) || !length(ids) || length(ids)>999L ||
      any(!is.finite(ids)) || any(ids<0 | ids!=floor(ids) | ids>.Machine$integer.max) ||
      anyDuplicated(ids))
    stop("Choose 1 to 999 distinct nonnegative integer seeds within the R integer range.")
  as.integer(ids)
}

# Keep the original streams for seeds 1, 2 and 3. Each group of 1,000
# seed values reserves separate blocks for the three benchmarks, so a
# larger seed such as 1001 cannot alias seed 1 of the next benchmark.
design_stream <- function(name,rep_id,cfg) {
  ids <- run_seeds(cfg)
  idx <- match(name,c("Branin","DetPep","Park"))
  if (anyNA(idx) || !all(rep_id %in% seq_along(ids))) stop("Unknown benchmark or repetition.")
  s <- as.double(ids[rep_id])
  block <- 3000*floor(s/1000) + 1000*idx + s%%1000
  # Work in doubles before reducing to an R integer, leaving room for
  # the training, test, validation and sampling offsets (+1 through +7).
  as.integer((cfg$seed + 10000*block) %% 2147483629)
}

# Separate deterministic RNG streams. Training designs are nested in n.
# All methods use the same observed training rows and held-out queries.
make_design <- function(name, rep_id, n, cfg) {
  p <- benchmark_dim(name)
  stream <- design_stream(name,rep_id,cfg)
  design <- function(k, seed) {
    set.seed(seed)
    matrix(runif(k * p), nrow = k, ncol = p, byrow = TRUE)
  }
  X <- design(n, stream + 1L)
  if (name=="Branin") {
    side <- sqrt(cfg$test_size)
    if (!is.finite(side) || side<2L || side!=floor(side))
      stop("Branin test_size must be a perfect square of at least four.")
    # x1 varies fastest. On the original scale these coordinates are
    # [-5,10] x [0,15]. benchmark_eval performs the coordinate transform.
    axis <- seq(0,1,length.out=side)
    Xtest <- cbind(rep(axis,times=side),rep(axis,each=side))
  } else {
    Xtest <- design(cfg$test_size, stream + 2L)
  }
  y <- benchmark_eval(name, X)
  if (cfg$noise_variance_ratio > 0) {
    set.seed(stream + 3L)
    y <- y + rnorm(n, sd = sqrt(cfg$noise_variance_ratio) * benchmark_sd(name))
  }
  set.seed(stream + 4L)
  validation <- integer(n)
  validation[sample.int(n, max(1L, as.integer(round(n * cfg$validation_fraction))))] <- 1L
  list(X = X, y = y, Xtest = Xtest, signal = benchmark_eval(name, Xtest),
       validation = validation, stream = stream, run_seed = run_seeds(cfg)[rep_id],
       test_design=if (name=="Branin") "grid" else "uniform",
       test_seed=if (name=="Branin") NA_integer_ else stream+2L)
}

score_predictions <- function(pred, signal, y) {
  stopifnot(is.numeric(pred), length(pred) == length(signal),
            all(is.finite(pred)), all(is.finite(signal)), all(is.finite(y)))
  mse <- mean((as.numeric(pred) - signal)^2)
  # GNet Eq. (55): test signal about the training-response mean.
  denom <- mean((signal - mean(y))^2)
  if (!is.finite(denom) || denom <= 0 || !is.finite(mse)) stop("Undefined NRMSE.")
  c(rmse = sqrt(mse), nrmse = sqrt(mse / denom), mae = mean(abs(pred - signal)))
}
