# Exercise all six methods offline using temporary files and synthetic tokens.
# Run from the project directory with Rscript R/check_openwebtext.R.
local({
  paths <- Filter(Negate(is.null), lapply(sys.frames(), function(f) f$ofile))
  path <- if (length(paths)) tail(paths, 1)[[1L]] else
    gsub("~+~", " ", sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[1L]), fixed = TRUE)
  here <- dirname(normalizePath(path, mustWork = TRUE))
  previous <- options(tinygpt.source_only = TRUE)
  on.exit(options(previous), add = TRUE)
  source(file.path(dirname(here), "run_experiment_openwebtext.R"), local = TRUE)
  source(file.path(here, "run_evaluate_openwebtext.R"), local = TRUE)
  RESULTS_ROOT <- tempfile("OpenWebText check ")
  on.exit(unlink(RESULTS_ROOT, recursive = TRUE), add = TRUE)
  benchmark <- "--benchmark" %in% commandArgs(trailingOnly = TRUE)
  ATTENTIONS <- c("softmax", "softmax_alibi", "softmax_rope", "ppgp", "ppgp_alibi", "ppgp_rope")
  stopifnot(setequal(ATTENTIONS, openwebtext_attentions))
  SEEDS <- 2L
  OPTIMIZERS <- "muon"
  QUIET <- TRUE
  FULL_EVAL_SPLITS <- NULL
  WALL_BUDGET_SECONDS <- Inf
  if (benchmark) {
    # Keep the timing comparison to six runs per thread setting.
    kernel <- kernel[[1L]]
    product_kernel <- product_kernel[[1L]]
    BASELINE_STEPS <- PPGP_STEPS <- 10L
    BLOCK_SIZES <- BLOCK_SIZES[1L]
    tokens <- SyntheticTokenData(50257L, c(train = 200000L, val = 30000L, test = 30000L), 2357L)
  } else {
    kernel <- c("Gaussian", "matern_5_2", "matern_3_2", "exp")
    product_kernel <- c(TRUE, FALSE)
    N_LAYER <- N_HEAD <- BATCH_SIZE <- 2L
    n_cores <- 4L
    N_EMBD <- 16L
    D_K <- D_V <- 8L
    PPGP_INV_GAMMA_INIT <- 1 / sqrt(D_K)
    PPGP_BETA_INIT <- NULL  # the tiny model has its own coordinate width
    BLOCK_SIZES <- 17L
    EVAL_EVERY <- WARMUP_STEPS <- EVAL_BATCHES <- GRAD_ACCUM_STEPS <- 1L
    TRAIN_EVAL_EVERY <- 2L
    BASELINE_STEPS <- PPGP_STEPS <- 3L
    tokens <- SyntheticTokenData(89L, c(train = 4000L, val = 900L, test = 900L))
  }
  # Each softmax method appears once and each PPGP method gets every pair.
  nk <- length(kernel) * length(product_kernel)
  n_gp <- length(openwebtext_ppgp_methods)
  expected_methods <- rep(ATTENTIONS, ifelse(ATTENTIONS %in% openwebtext_ppgp_methods, nk, 1L))
  expected_kernel <- c(rep(NA_character_, 3L), rep(rep(kernel, each = length(product_kernel)), n_gp))
  expected_mode <- c(rep(NA, 3L), rep(product_kernel, n_gp * length(kernel)))
  OpenWebTextData <- function(...) tokens
  cat("Checking six methods with synthetic tokens. The first build can take a minute.\n")
  openwebtext_cpp_load()
  # One token gives c(q,k)/(1+nugget) for a unit value.
  # Raw q=(3,4), k=(0,-2) give normalized absolute differences (0.6,1.8).
  # This distinguishes Euclidean distance from squared distance.
  check_kernel <- function(method, family, product) {
    b <- if (product) c(0.3, 0.7) else 0.4
    pg <- PPGPConfig(kernel = family, product_kernel = product, beta_init = b)
    stopifnot(isTRUE(pg$qk_norm))
    cfg <- OpenWebTextTrainConfig(attention = method, ppgp = pg, block_size = 1L,
      n_layer = 1L, n_head = 1L, n_embd = 3L, d_k = 2L, d_v = 1L, threads = 1L)
    cpp <- .openwebtext_cpp
    m <- openwebtext_model(cfg, 3L)
    on.exit(cpp$owt_free(m$engine), add = TRUE)
    p <- openwebtext_get_parameters(m)
    p$transformer.wte.weight <- diag(3)
    if (openwebtext_has_positions(method)) p$transformer.wpe.weight[] <- 0
    p$transformer.h.0.attn.c_attn.weight[] <- 0
    p$transformer.h.0.attn.c_attn.bias <- c(3, 4, 0, -2, 1)
    p$transformer.h.0.attn.c_proj.weight <- c(0, 1, 0)
    p$transformer.h.0.mlp.c_proj.weight[] <- 0
    theta <- openwebtext_parameter_vector(p, m$table)
    cpp$owt_set_theta(m$engine, theta)
    d <- c(0.6, 1.8)
    if (!product) d <- sqrt(sum(d^2))
    r <- b * d
    corr <- switch(family, Gaussian = exp(-b * d^2), exp = exp(-r),
      matern_3_2 = (1 + sqrt(3) * r) * exp(-sqrt(3) * r),
      matern_5_2 = (1 + sqrt(5) * r + 5 * r^2 / 3) * exp(-sqrt(5) * r))
    x <- c(1, prod(corr) / (1 + pg$nugget_init), 0)
    x <- x - mean(x)
    expected <- x / sqrt(mean(x^2) + 1e-5)
    stopifnot(max(abs(cpp$owt_next_logits(m$engine, 1L) - expected)) < 1e-11)
    inputs <- matrix(1L, 1L)
    targets <- matrix(2L, 1L)
    cpp$owt_forward_backward(m$engine, inputs, targets)
    row <- which(endsWith(m$table$name, ".attn.ppgp_log_hyper"))
    idx <- m$table$offset[row] + seq_len(m$table$rows[row]) - 1L
    analytic <- cpp$owt_get_grad(m$engine)[idx]
    loss <- function(i, change) {
      cpp$owt_set_theta(m$engine, replace(theta, i, theta[i] + change))
      cpp$owt_loss(m$engine, inputs, targets)
    }
    numeric_grad <- vapply(idx, function(i) (loss(i, 1e-5) - loss(i, -1e-5)) / 2e-5, numeric(1))
    stopifnot(max(abs(analytic - numeric_grad)) < 1e-8)
  }
  if (!benchmark) {
    for (method in openwebtext_ppgp_methods)
      for (family in ppgp_kernels)
        for (product in c(FALSE, TRUE)) {
          check_kernel(method, family, product)
        }
    cat("All 24 normalized PPGP method and kernel checks passed.\n")
  }
  # Use distinct log scales to catch accidental sharing across heads or layers.
  check_rope <- function(method) {
    cfg <- openwebtext_run_config(method, "muon", 2L, BLOCK_SIZES[1L], tokens, threads = 1L)
    cfg$rope_train_scale <- TRUE
    cfg$output_tile_tokens <- 32L
    cpp <- .openwebtext_cpp
    model <- openwebtext_model(cfg, tokens$vocab_size)
    ptr <- model$engine
    on.exit(cpp$owt_free(ptr), add = TRUE)
    offsets <- model$table$offset[model$table$group == "rope_log_scale"]
    idx <- as.vector(outer(seq_len(N_HEAD) - 1L, offsets, "+"))
    theta <- cpp$owt_get_theta(ptr)
    stopifnot(length(idx) == N_HEAD * N_LAYER, all(theta[idx] == 0))
    batch <- tokens$batch("train", BATCH_SIZE, cfg$block_size, openwebtext_rng_stream(19L))
    loss <- function(p) {
      cpp$owt_set_theta(ptr, p)
      cpp$owt_loss(ptr, batch$x, batch$y)
    }
    fixed_cfg <- cfg
    fixed_cfg$rope_train_scale <- FALSE
    fixed <- openwebtext_model(fixed_cfg, tokens$vocab_size)
    on.exit(cpp$owt_free(fixed$engine), add = TRUE)
    stopifnot(identical(cpp$owt_get_theta(fixed$engine), theta[-idx]),
              abs(loss(theta) - cpp$owt_loss(fixed$engine, batch$x, batch$y)) < 1e-12)
    theta[idx] <- seq(-0.4, 0.3, length.out = length(idx))
    cpp$owt_set_theta(ptr, theta)
    cpp$owt_forward_backward(ptr, batch$x, batch$y)
    factors <- switch(method, softmax_rope = 0L, ppgp_rope = N_HEAD)
    stopifnot(cpp$owt_cholesky_count(ptr) == BATCH_SIZE * N_LAYER * factors)
    analytic <- cpp$owt_get_grad(ptr)[idx]
    h <- 1e-5
    numerical <- vapply(idx, function(i) {
      (loss(replace(theta, i, theta[i] + h)) - loss(replace(theta, i, theta[i] - h))) / (2 * h)
    }, numeric(1))
    stopifnot(max(abs(analytic)) > 1e-8, max(abs(analytic - numerical)) < 1e-7)
    cat(sprintf("%s passed fixed RoPE and per-head gradient checks.\n", method))
  }
  # Compare each head directly with r_h^T (R_h + eta_h I)^(-1) V_h on every
  # prefix. Distinct ranges, nuggets, slopes and angles detect mixing of heads.
  check_heads <- function(method) {
    cpp <- .openwebtext_cpp
    H <- 4L
    dk <- 4L
    dv <- 3L
    ids <- c(1L, 3L, 7L, 2L, 3L, 10L, 4L, 11L, 9L)
    n <- length(ids)
    cfg <- OpenWebTextTrainConfig(attention = method, n_layer = 1L, n_head = H,
      n_embd = 8L, d_k = dk, d_v = dv, block_size = n, threads = 1L, output_backend = "eigen",
      rope_train_scale = TRUE, ppgp = PPGPConfig(kernel = "Gaussian"))
    model <- openwebtext_model(cfg, 13L)
    ptr <- model$engine
    on.exit(cpp$owt_free(ptr), add = TRUE)
    p <- openwebtext_get_parameters(model)
    p$transformer.wte.weight <- p$transformer.wte.weight * 6
    p$transformer.h.0.attn.c_proj.weight <- p$transformer.h.0.attn.c_proj.weight * 9
    p$transformer.h.0.mlp.c_proj.weight[] <- 0
    rate <- c(0.24, 0.57, 0.81, 1.37)
    nugget <- c(0.09, 0.18, 0.31, 0.76)
    beta <- c(0.39, 0.16, 0.06, 0.02)
    scale <- c(-0.27, 0.21, -0.43, 0.16)
    timed <- method == "ppgp_alibi"
    rope <- method == "ppgp_rope"
    hyper <- log(rbind(rate, if (timed) beta, nugget))
    stopifnot(identical(dim(p$transformer.h.0.attn.ppgp_log_hyper), dim(hyper)))
    p$transformer.h.0.attn.ppgp_log_hyper <- hyper
    if (rope) p$transformer.h.0.attn.rope_log_scale <- scale
    cpp$owt_set_theta(ptr, openwebtext_parameter_vector(p, model$table))
    ln <- function(x) {
      x <- x - rowMeans(x)
      x / sqrt(rowMeans(x^2) + 1e-5)
    }
    normalize <- function(z, h) {
      if (rope) for (j in seq(1L, dk, 2L)) {
        angle <- (seq_len(n) - 1L) * exp(scale[h]) * cfg$rope_base^(-(j - 1L) / dk)
        pair <- complex(real = z[, j], imaginary = z[, j + 1L]) * exp(1i * angle)
        z[, j] <- Re(pair)
        z[, j + 1L] <- Im(pair)
      }
      z / pmax(sqrt(rowSums(z^2)), cfg$ppgp$norm_eps)
    }
    x <- p$transformer.wte.weight[ids, ]
    if (method == "ppgp") x <- x + p$transformer.wpe.weight[seq_len(n), ]
    qkv <- ln(x) %*% t(p$transformer.h.0.attn.c_attn.weight)
    out <- matrix(0, n, H * dv)
    for (h in seq_len(H)) {
      cols <- (h - 1L) * dk + seq_len(dk)
      q <- normalize(qkv[, cols], h)
      k <- normalize(qkv[, H * dk + cols], h)
      dest <- (h - 1L) * dv + seq_len(dv)
      v <- qkv[, 2L * H * dk + dest, drop = FALSE]
      lag <- if (timed) beta[h] * abs(outer(seq_len(n), seq_len(n), "-")) else 0
      C <- exp(-rate[h] * as.matrix(dist(k))^2 - lag) + diag(nugget[h], n)
      d2 <- as.matrix(dist(rbind(q, k)))^2
      r <- exp(-rate[h] * d2[seq_len(n), n + seq_len(n)] - lag)
      for (i in seq_len(n)) {
        s <- seq_len(i)
        out[i, dest] <- r[i, s] %*% solve(C[s, s, drop = FALSE], v[s, , drop = FALSE])
      }
    }
    expected <- ln(x + out %*% t(p$transformer.h.0.attn.c_proj.weight)) %*%
      t(p$transformer.wte.weight)
    for (i in seq_len(n))
      stopifnot(max(abs(cpp$owt_next_logits(ptr, ids[seq_len(i)]) - expected[i, ])) < 1e-10)
    y <- rev(ids)
    loss <- mean(log(rowSums(exp(expected))) - expected[cbind(seq_len(n), y)])
    actual <- cpp$owt_forward_backward(ptr, matrix(ids, 1L), matrix(y, 1L))
    stopifnot(abs(actual - loss) < 1e-10, cpp$owt_cholesky_count(ptr) == H)
    cat(sprintf("%s passed direct per-head prefix solves.\n", method))
  }
  if (!benchmark) {
    for (method in ATTENTIONS[openwebtext_uses_rope(ATTENTIONS)]) check_rope(method)
    for (method in openwebtext_ppgp_methods) check_heads(method)
  }
  folder <- file.path(RESULTS_ROOT, "openwebtext")
  measure <- function(summary_file) {
    expected_threads <- suppressWarnings(openwebtext_threads(run_parallel, n_cores))
    sockets <- function() sum(grepl("sock", showConnections(all = TRUE)[, "class"]))
    before <- sockets()
    start <- now_seconds()
    if (benchmark) runs <- main_openwebtext() else invisible(capture.output(runs <- main_openwebtext()))
    elapsed <- now_seconds() - start
    stopifnot(sockets() == before)
    tab <- read.csv(file.path(folder, summary_file), stringsAsFactors = FALSE, na.strings = c("", "NA"))
    stopifnot(identical(tab$attention, expected_methods), identical(tab$kernel, expected_kernel),
              identical(tab$product_kernel, expected_mode), !anyDuplicated(tab$metrics_file),
              length(runs) == nrow(tab), all(tab$completed_steps == BASELINE_STEPS))
    lapply(seq_along(runs), function(i) {
      s <- runs[[i]]
      path <- file.path(s$output_dir, "final_stage_best.rds")
      metrics <- file.path(folder, tab$metrics_file[i])
      history <- read.csv(metrics)
      expected <- function(interval) unique(c(seq(0L, BASELINE_STEPS, by = interval), BASELINE_STEPS))
      stopifnot(s$cpp_threads == expected_threads, basename(metrics) == sprintf("metrics_%s_seed_%d.csv", s$attention, s$seed),
                identical(history$step, 0:BASELINE_STEPS),
                all(is.finite(history$train_batch_loss[-1L])),
                identical(history$step[is.finite(history$val_loss)], as.integer(expected(EVAL_EVERY))),
                identical(history$step[is.finite(history$train_eval_loss)], as.integer(expected(TRAIN_EVAL_EVERY))),
                abs(min(history$val_loss, na.rm = TRUE) - s$best_val_loss) < 1e-10)
      if (!benchmark) {
        fitted <- evaluate_openwebtext_checkpoint(path, splits = "val")
        stopifnot(abs(fitted$val - s$best_val_loss) < 1e-10)
        if (s$attention %in% openwebtext_ppgp_methods) {
          stopifnot(length(s$ppgp_kernel_hyper) == N_LAYER)
          for (h in s$ppgp_kernel_hyper)
            stopifnot(length(h$nugget) == N_HEAD, all(is.finite(h$nugget)), all(h$nugget > 0))
        }
        if (openwebtext_uses_rope(s$attention) && ROPE_TRAIN_SCALE) {
          ckpt <- openwebtext_read_checkpoint(path)
          a <- unlist(s$rope_log_scale)
          stopifnot(length(a) == N_LAYER * N_HEAD, all(is.finite(a)), any(a != 0),
                    identical(s$rope_frequency_multiplier, lapply(s$rope_log_scale, exp)),
                    identical(s$best_rope, openwebtext_rope_scales(ckpt$parameters, ckpt$training_config)))
        } else stopifnot(is.null(s$rope_log_scale))
      }
      history[c("step_seconds", "elapsed_seconds")] <- NULL
      list(history = history, path = path, backend = s$output_backend, elapsed = elapsed)
    })
  }
  run_parallel <- FALSE
  serial <- measure("summary.csv")
  run_parallel <- TRUE
  threaded <- measure("summary_2.csv")
  for (i in seq_along(serial)) {
    a <- serial[[i]]
    b <- threaded[[i]]
    if (a$backend != b$backend) message("Comparing ", a$backend, " and ", b$backend, " for ", expected_methods[i])
    stopifnot(isTRUE(all.equal(a$history, b$history, tolerance = 1e-8)))
    if (!benchmark) stopifnot(isTRUE(all.equal(readRDS(a$path)$parameters, readRDS(b$path)$parameters,
                                                tolerance = 1e-8)))
  }
  if (benchmark) {
    t1 <- serial[[1L]]$elapsed
    t2 <- threaded[[1L]]$elapsed
    cat(sprintf("Six methods, one at a time. One thread %.2f s, selected thread count %.2f s, %.2fx speedup (%+.1f%% time saved).\n",
                t1, t2, t1 / t2, 100 * (1 - t2 / t1)))
  }
  cat("All six within-model threading checks passed.\n")
})
