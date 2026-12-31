# Run from the project root with Rscript R/check_alibi_rates.R. No corpus needed.
local({
  source("R/init_openwebtext.R", local = TRUE)
  openwebtext_cpp_load()
  cpp <- .openwebtext_cpp
  slopes <- c(.23, .07, .015)
  H <- length(slopes)
  Dk <- 4L
  time_lr <- .037
  time_wd <- .14
  general <- .17
  gp <- .29
  temporal <- .61

  update <- function(method, product, opt, factor) {
    cfg <- OpenWebTextTrainConfig(
      attention = method, optimizer = opt,
      n_layer = 2L, n_head = H, n_embd = 12L, d_k = Dk, d_v = 4L,
      block_size = 4L, threads = 1L, output_backend = "eigen",
      adamw_lr = .018, weight_decay = .09, muon_lr = .041,
      ppgp = PPGPConfig(product_kernel = product, time_beta_init = slopes),
      ppgp_lr = .053, ppgp_weight_decay = .21,
      time_kernel = TIME_KERNELConfig(beta_init = slopes),
      time_kernel_beta_lr = time_lr, time_kernel_weight_decay = time_wd)
    m <- openwebtext_model(cfg, 13L)
    ptr <- m$engine
    on.exit(cpp$owt_free(ptr))
    tab <- m$table
    # The GP slope follows the spatial rows within every column (head).
    # The last row of each head holds its log nugget.
    soft <- method == "softmax_alibi"
    suffix <- if (soft) ".time_kernel_log_beta" else ".ppgp_log_hyper"
    rows <- which(endsWith(tab$name, suffix))
    spatial <- if (product) Dk else 1L
    idx <- unlist(lapply(rows, function(i) {
      offset <- tab$offset[i]
      if (soft) offset + 0:(H - 1L) else offset + spatial + tab$rows[i] * 0:(H - 1L)
    }))
    before <- cpp$owt_get_theta(ptr)
    stopifnot(identical(before[idx], rep(log(slopes), cfg$n_layer)))
    grad <- rep(.001, length(before))
    # The first head isolates weight decay. The others have opposite gradients.
    grad[idx] <- rep(c(0, .012, -.016), cfg$n_layer)
    cpp$owt_set_grad(ptr, grad)
    if (is.null(factor)) cpp$owt_clip_and_step(ptr, general, gp) else
      cpp$owt_clip_and_step(ptr, general, gp, factor)
    after <- cpp$owt_get_theta(ptr)
    list(delta = after[idx] - before[idx], other = after[-idx])
  }

  expected <- function(lr, wd) {
    g <- c(0, .012, -.016)
    rep(-lr * (wd * log(slopes) + g / (abs(g) + 1e-8)), 2L)
  }
  for (opt in c("muon", "adamw")) {
    ref <- update("softmax_alibi", FALSE, opt, temporal)
    for (method in c("softmax_alibi", "ppgp_alibi"))
      for (product in if (method == "softmax_alibi") FALSE else c(FALSE, TRUE)) {
        old <- update(method, product, opt, NULL)
        frozen <- update(method, product, opt, 0)
        matched <- update(method, product, opt, temporal)
        previous <- if (method == "softmax_alibi") expected(time_lr * general, time_wd) else
          expected(.053 * gp, .21)
        # Allow for single-precision Adam bias corrections in the engine.
        stopifnot(max(abs(old$delta - previous)) < 1e-7, all(frozen$delta == 0),
                  max(abs(matched$delta - expected(time_lr * temporal, time_wd))) < 1e-7,
                  max(abs(matched$delta - ref$delta)) < 1e-12,
                  identical(old$other, frozen$other), identical(old$other, matched$other))
      }
  }
  cat("Shared ALiBi rates and decay passed for both optimizers and both kernel layouts.\n")
})

# Exercise the same runner and metrics path used for OpenWebText, with tiny inputs.
local({
  previous <- options(tinygpt.source_only = TRUE)
  tryCatch(source("run_experiment_openwebtext.R", local = TRUE), finally = options(previous))
  tokens <- SyntheticTokenData(31L, c(train = 512L, val = 128L, test = 128L))
  N_LAYER <- 1L
  N_HEAD <- 2L
  D_K <- D_V <- 4L
  N_EMBD <- 8L
  BATCH_SIZE <- 2L
  EVAL_BATCHES <- 1L
  EVAL_EVERY <- TRAIN_EVAL_EVERY <- 1000L
  BASELINE_STEPS <- PPGP_STEPS <- 1000L
  WARMUP_STEPS <- 20L
  QUIET <- TRUE
  FULL_EVAL_SPLITS <- character()
  RESULTS_ROOT <- tempfile()
  TIME_KERNEL_TRAIN_BETA <- TRUE
  MATCH_ALIBI_OPTIMIZER <- TRUE
  TIME_KERNEL_BETA_LR <- .037
  TIME_KERNEL_MIN_LR_RATIO <- .6
  TIME_KERNEL_WEIGHT_DECAY <- .07
  PPGP_LR <- .05
  PPGP_MIN_LR_RATIO <- .3
  PPGP_WEIGHT_DECAY <- 0
  GRAD_ACCUM_STEPS <- 2L
  run <- function(method) {
    cfg <- openwebtext_run_config(method, "muon", 1L, 8L, data = tokens, threads = 1L)
    s <- train_openwebtext(cfg)
    df <- read.csv(file.path(s$output_dir, s$metrics_file))
    stopifnot(s$alibi_optimizer$weight_decay == .07, nrow(df) == 1001L,
              is.na(df$time_kernel_beta_lr[1]))
    if (method == "ppgp_alibi")
      stopifnot(abs(tail(df$ppgp_lr, 1) - .015) < 1e-13)
    df$time_kernel_beta_lr[-1L]
  }
  soft <- run("softmax_alibi")
  gp <- run("ppgp_alibi")
  k <- 1:1000
  expected <- .037 * ifelse(k <= 20, k / 20, .6 + .2 * (1 + cos(pi * (k - 20) / 980)))
  stopifnot(identical(soft, gp), max(abs(soft - expected)) < 1e-13)
  MATCH_ALIBI_OPTIMIZER <- FALSE
  unmatched <- openwebtext_alibi_optimizer(openwebtext_run_config(
    "ppgp_alibi", "muon", 1L, 8L, data = tokens, threads = 1L))
  stopifnot(unmatched$peak_lr == .05, unmatched$min_lr_ratio == .3, unmatched$weight_decay == 0)
  cat("Both ALiBi schedules matched for all 1,000 updates with gradient accumulation.\n")
})
