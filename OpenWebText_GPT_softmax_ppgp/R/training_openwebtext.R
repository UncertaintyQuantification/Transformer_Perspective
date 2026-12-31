# Training loop of the torch-free OpenWebText project. Every run writes only:
#   metrics_<method>_seed_<seed>.csv   one row per update plus step 0
#   final_stage_best.rds   parameters with the best validation loss and settings
#   summary.json           settings, losses, full validation/test losses, timing, learned dynamics
# Source after model_openwebtext.R.
openwebtext_metric_columns <- c("step", "stage", "stage_step", "event", "train_batch_loss", "train_eval_loss",
  "val_loss", "step_seconds", "grad_norm", "elapsed_seconds", "adamw_lr", "muon_lr",
  "ppgp_lr", "time_kernel_beta_lr", "rope_scale_lr")
openwebtext_write_metrics <- function(rows, path) {
  df <- as.data.frame(lapply(setNames(openwebtext_metric_columns, openwebtext_metric_columns), function(key)
    vapply(rows, function(r) if (is.null(r[[key]])) NA else r[[key]], if (key == "event") "" else numeric(1))),
    stringsAsFactors = FALSE)
  tmp <- paste0(path, ".tmp")
  on.exit(unlink(tmp), add = TRUE)
  write.csv(df, tmp, row.names = FALSE, na = "")
  if (!suppressWarnings(file.rename(tmp, path))) {
    unlink(path)
    if (!file.rename(tmp, path)) stop("Could not write ", path)
  }
}

# Tokens of a split used by the full evaluation (full_eval_max_tokens caps them).
openwebtext_full_eval_tokens <- function(data, split, cfg)
  min(length(data[[split]]), cfg$full_eval_max_tokens %||% Inf)

train_openwebtext <- function(cfg) {
  openwebtext_validate_train(cfg)
  cfg$train_eval_every <- cfg$train_eval_every %||% cfg$eval_every
  compile_seconds <- openwebtext_cpp_load()
  started <- now_seconds()
  timing <- new.env(parent = emptyenv())
  for (key in c("setup", "batch_and_schedule", "forward", "backward", "optimizer", "evaluation", "full_evaluation", "saving"))
    timing[[key]] <- 0
  record_time <- function(key, tick) timing[[key]] <- timing[[key]] + now_seconds() - tick
  cpp <- .openwebtext_cpp
  data <- cfg$data %||% OpenWebTextData(cfg$data_root)
  cfg$data <- NULL  # the data object never enters the saved settings
  uses_ppgp <- cfg$attention %in% openwebtext_ppgp_methods
  cfg$ppgp_min_lr_ratio <- if (uses_ppgp) cfg$ppgp_min_lr_ratio %||% cfg$min_lr_ratio else NULL
  cfg$ppgp_weight_decay <- if (uses_ppgp) cfg$ppgp_weight_decay %||% 0 else NULL
  beta_opt <- openwebtext_alibi_optimizer(cfg)
  use_time_factor <- !is.null(beta_opt) && !is.null(cfg$time_kernel_min_lr_ratio)
  if (!is.null(beta_opt))
    beta_opt$final_lr <- beta_opt$peak_lr * openwebtext_lr_factor(cfg$max_steps, cfg, beta_opt$min_lr_ratio)
  if (uses_ppgp && !openwebtext_ppgp_alibi(cfg$attention)) cfg$ppgp$time_beta_init <- NULL
  if (!openwebtext_uses_rope(cfg$attention))
    cfg[c("rope_base", "rope_train_scale", "rope_scale_lr")] <- NULL
  if (!isTRUE(cfg$rope_train_scale)) cfg$rope_scale_lr <- NULL
  V <- as.integer(data$vocab_size)
  cfg$vocab_size <- V
  A <- as.integer(cfg$grad_accum_steps)
  dims <- openwebtext_dims(cfg)
  if (uses_ppgp) initial_rates <- ppgp_initial_rates(cfg$ppgp, dims$Dk, dims$H)
  model <- openwebtext_model(cfg, V)
  on.exit(cpp$owt_free(model$engine), add = TRUE)  # releases the C++ workspace after the run
  eval_set <- openwebtext_eval_set(data, cfg)
  batch_rng <- openwebtext_rng_stream(cfg$seed + 1L)
  protocol <- "baseline"
  run_name <- sprintf("%s_%s_%s_seed%d", cfg$attention, cfg$optimizer, protocol, cfg$seed)
  if (uses_ppgp)
    run_name <- paste(run_name, cfg$ppgp$kernel, if (cfg$ppgp$product_kernel) "product" else "isotropic", sep = "_")
  output <- file.path(path.expand(cfg$output_root), run_name)
  dir.create(dirname(output), recursive = TRUE, showWarnings = FALSE)
  # Claim the leaf directory atomically, even if another R session is running.
  while (!dir.create(output, showWarnings = FALSE)) {
    if (!dir.exists(output)) stop("Cannot create the results directory ", output)
    output <- paste0(output, "_new")
  }
  output <- normalizePath(output, mustWork = TRUE)
  metrics_file <- sprintf("metrics_%s_seed_%d.csv", cfg$attention, cfg$seed)
  metrics_path <- file.path(output, metrics_file)
  completed <- 0L; rows <- list(); reason <- "max_steps"; max_update <- 0
  best <- Inf; best_step <- 0L; best_theta <- NULL
  elapsed <- function() now_seconds() - started
  # The wall budget covers the training loop: updates and fixed-window evaluations. Before
  # every update the loop keeps back the time of one more update, one more fixed-window
  # evaluation and saving, using the measured seconds per evaluation batch. With
  # budget_covers_full_eval = TRUE it also keeps back the final full-split evaluation.
  full_batches <- sum(vapply(cfg$full_eval_splits, function(split)
    ceiling(((openwebtext_full_eval_tokens(data, split, cfg) - 1L) %/% cfg$block_size) / cfg$batch_size) + 1, numeric(1)))
  # Reserve both splits for a possible early stop, using only batches actually timed.
  eval_batches_done <- c(train = 0, val = 0)
  reserve <- function() {
    n <- sum(eval_batches_done)
    per_batch <- if (n > 0) timing$evaluation / n else 0
    5 + max(1, 1.5 * max_update) +
      per_batch * (2 * cfg$eval_batches + if (cfg$budget_covers_full_eval) 1.25 * full_batches else 0)
  }
  # A missing metric is left blank. Only validation can change the selected checkpoint.
  observe <- function(row, splits) {
    tick <- now_seconds()
    losses <- openwebtext_evaluate(model, eval_set[splits])
    if (!is.null(losses$train)) row$train_eval_loss <- losses$train
    if (!is.null(losses$val)) row$val_loss <- losses$val
    if (!is.null(losses$val) && losses$val < best) {
      best_theta <<- cpp$owt_get_theta(model$engine)
      best <<- losses$val; best_step <<- row$step
    }
    record_time("evaluation", tick)
    eval_batches_done[splits] <<- eval_batches_done[splits] + cfg$eval_batches
    row$elapsed_seconds <- elapsed()
    row
  }
  save_metrics <- function() {
    tick <- now_seconds(); openwebtext_write_metrics(rows, metrics_path); record_time("saving", tick)
  }
  record_time("setup", started)
  rows[[1]] <- observe(list(step = 0L, stage = 1L, stage_step = 0L, event = "initial"), c("train", "val"))
  save_metrics()
  initial <- rows[[1]]
  if (!cfg$quiet) {
    cat(sprintf(paste0("Output: %s\n%s (V = %d) | %s + %s | %d heads, d_k %d, d_v %d | seed %d | block %d | ",
                       "%d x %d windows per update | %d updates | %d C++ threads\n"),
                output, data$label, V, cfg$attention, cfg$optimizer, dims$H, dims$Dk, dims$Dv, cfg$seed, cfg$block_size,
                A, cfg$batch_size, cfg$max_steps, cfg$threads))
    cat(sprintf("Output backend %s | validation every %d updates | fixed train every %d updates\n",
                model$output_backend, cfg$eval_every, cfg$train_eval_every))
    if (!is.null(beta_opt))
      cat(sprintf("ALiBi log beta | peak %g | final ratio %g | last update %g | weight decay %g\n",
                  beta_opt$peak_lr, beta_opt$min_lr_ratio, beta_opt$final_lr, beta_opt$weight_decay))
    if (uses_ppgp)
      cat(sprintf("GP learning rate | peak %g | final ratio %g | last update %g | weight decay %g\n",
                  cfg$ppgp_lr, cfg$ppgp_min_lr_ratio,
                  cfg$ppgp_lr * openwebtext_ppgp_lr_factor(cfg$max_steps, cfg), cfg$ppgp_weight_decay))
    if (uses_ppgp) {
      cat(sprintf("PPGP kernel %s | %s | %d input coefficient(s) per head | Q/K normalization %s\n",
                  cfg$ppgp$kernel, if (cfg$ppgp$product_kernel) "product" else "isotropic",
                  if (cfg$ppgp$product_kernel) dims$Dk else 1L,
                  if (cfg$ppgp$qk_norm) "on" else "off"))
      cat(sprintf("%s | %d rows x %d heads | range %.7g to %.7g\n",
                  if (cfg$ppgp$kernel == "Gaussian") "Initial inverse gamma" else "Initial inverse range",
                  nrow(initial_rates), ncol(initial_rates), min(initial_rates), max(initial_rates)))
    }
    if (openwebtext_uses_rope(cfg$attention)) {
      mode <- if (cfg$rope_train_scale)
        sprintf("%d learned log scales | AdamW LR %g", cfg$n_layer * dims$H, cfg$rope_scale_lr) else
        "fixed frequencies"
      cat(sprintf("RoPE base %g | %d coordinate pairs per head | %s\n",
                  cfg$rope_base, dims$Dk %/% 2L, mode))
    }
    cat(sprintf("step %d/%d | train %.4f | val %.4f (ppl %.1f)\n", 0L, cfg$max_steps, initial$train_eval_loss,
                initial$val_loss, exp(initial$val_loss)))
  }
  tryCatch({
    while (completed < cfg$max_steps) {
      if (elapsed() + reserve() >= cfg$wall_budget_seconds) { reason <- "wall_budget"; break }
      tick <- now_seconds()
      step <- completed + 1L
      factor <- openwebtext_lr_factor(step, cfg)
      gp_factor <- if (uses_ppgp) openwebtext_ppgp_lr_factor(step, cfg) else factor
      time_factor <- if (use_time_factor) openwebtext_lr_factor(step, cfg, beta_opt$min_lr_ratio) else -1
      # A = 1 uses a single batch. A > 1 uses A micro-batches drawn in turn
      # from the same stream, whose mean gradient makes one update.
      batches <- lapply(seq_len(A), function(a) data$batch("train", cfg$batch_size, cfg$block_size, batch_rng))
      record_time("batch_and_schedule", tick)
      result <- if (A == 1L)
        cpp$owt_train_step(model$engine, batches[[1]]$x, batches[[1]]$y, factor, gp_factor, time_factor) else
        cpp$owt_train_step_accum(model$engine, lapply(batches, `[[`, "x"), lapply(batches, `[[`, "y"),
                                 factor, gp_factor, time_factor)
      timing$forward <- timing$forward + result[3]
      timing$backward <- timing$backward + result[4]
      timing$optimizer <- timing$optimizer + result[5]
      if (!is.finite(result[1])) stop("Non-finite loss at update ", step)
      if (!is.finite(result[2])) stop("Non-finite gradient norm at update ", step)
      completed <- step
      duration <- now_seconds() - tick
      max_update <- max(max_update, duration)
      row <- list(step = completed, stage = 1L, stage_step = completed, event = "update", train_batch_loss = result[1],
                  step_seconds = duration, grad_norm = result[2], elapsed_seconds = elapsed())
      row$adamw_lr <- cfg$adamw_lr * factor
      if (cfg$optimizer == "muon") row$muon_lr <- cfg$muon_lr * factor
      if (uses_ppgp) row$ppgp_lr <- cfg$ppgp_lr * gp_factor
      if (!is.null(beta_opt)) {
        beta_factor <- if (use_time_factor) time_factor else if (uses_ppgp) gp_factor else factor
        row$time_kernel_beta_lr <- beta_opt$peak_lr * beta_factor
      }
      if (isTRUE(cfg$rope_train_scale)) row$rope_scale_lr <- cfg$rope_scale_lr * factor
      # Keep the completed update even if interrupted while evaluating it.
      rows[[completed + 1L]] <- row
      final_step <- completed == cfg$max_steps
      splits <- c(if (final_step || completed %% cfg$train_eval_every == 0L) "train",
                  if (final_step || completed %% cfg$eval_every == 0L) "val")
      if (length(splits)) {
        row <- observe(row, splits)
        rows[[completed + 1L]] <- row
        save_metrics()
      }
      if (!cfg$quiet && (completed %% cfg$log_every == 0L || final_step)) {
        fields <- c(sprintf("step %d/%d", completed, cfg$max_steps),
                    if (!is.null(row$train_eval_loss)) sprintf("train %.4f", row$train_eval_loss),
                    if (!is.null(row$val_loss)) sprintf("val %.4f (ppl %.1f)", row$val_loss, exp(row$val_loss)),
                    sprintf("batch %.4f | %.3fs/update | elapsed %.1fs", result[1], duration, elapsed()))
        cat(paste(fields, collapse = " | "), "\n", sep = "")
      }
    }
  }, interrupt = function(e) {
    reason <<- "user_stop"
    message("Saving after the last complete update...")
  })
  last <- rows[[length(rows)]]
  # Early stop can coincide with one split's schedule. Fill just the missing values.
  missing_splits <- c(if (is.null(last$train_eval_loss)) "train", if (is.null(last$val_loss)) "val")
  if (length(missing_splits)) {
    last$event <- "final"
    rows[[length(rows)]] <- observe(last, missing_splits)
  }
  save_metrics()
  training_seconds <- elapsed()  # updates, fixed-window evaluations and metrics (the budgeted part)
  final <- rows[[length(rows)]]
  cache_bytes <- cpp$owt_ppgp_cache_bytes(model$engine)
  # Keep only the learned dynamics, not a second copy of all model parameters.
  final_dynamics <- openwebtext_learned_dynamics(openwebtext_get_parameters(model), cfg)
  # Full validation / test losses of the selected (best validation) parameters.
  tick <- now_seconds()
  cpp$owt_set_theta(model$engine, best_theta)
  if (!cfg$quiet && length(cfg$full_eval_splits))
    cat(sprintf("Full evaluation of the best model (step %d) on %s ...\n", best_step, paste(sprintf("%s (%d tokens)",
        cfg$full_eval_splits, vapply(cfg$full_eval_splits, function(s) openwebtext_full_eval_tokens(data, s, cfg), 0)),
        collapse = ", ")))
  full <- lapply(setNames(cfg$full_eval_splits, cfg$full_eval_splits), function(split)
    openwebtext_full_loss(model, data[[split]], cfg$block_size, cfg$batch_size, cfg$full_eval_max_tokens))
  record_time("full_evaluation", tick)
  tick <- now_seconds()
  best_parameters <- openwebtext_parameter_list(best_theta, model$table)
  model_config <- list(vocab_size = V, block_size = cfg$block_size, n_layer = cfg$n_layer, n_head = dims$H,
                       n_embd = cfg$n_embd, d_k = dims$Dk, d_v = dims$Dv, bias = cfg$bias, attention = cfg$attention)
  model_config$absolute_position_embedding <- openwebtext_has_positions(cfg$attention)
  if (uses_ppgp) {
    best_hyper <- openwebtext_learned_dynamics(best_parameters, cfg)$ppgp_kernel_hyper
    model_config$kernel <- cfg$ppgp$kernel
    model_config$product_kernel <- cfg$ppgp$product_kernel
    model_config$inv_gamma_init <- initial_rates
  }
  if (openwebtext_uses_rope(cfg$attention)) {
    model_config$rope_base <- cfg$rope_base
    model_config$rope_train_scale <- cfg$rope_train_scale
  }
  schema <- if (uses_ppgp) 5L else if (isTRUE(cfg$rope_train_scale)) 4L else 3L
  saveRDS(list(schema_version = schema, implementation = "R-OPENWEBTEXT-CPP", selection = "final_stage_best_validation",
               selected_step = best_step, val_loss = best, full_losses = full, model_config = model_config,
               training_config = cfg, parameters = best_parameters, tokenizer = "gpt2", dataset = data$dataset,
               data_sha256 = data$sha256),
          file.path(output, "final_stage_best.rds"))
  record_time("saving", tick)
  identity_cfg <- cfg
  if (use_time_factor) identity_cfg$alibi_optimizer <- beta_opt
  # Settings of a mixer enter the identity only for its own runs.
  if (!uses_ppgp) identity_cfg[c("ppgp_cache_mb", "ppgp_skip_zeros")] <- NULL
  own <- if (uses_ppgp) c("ppgp", "ppgp_lr") else if (cfg$attention == "softmax_alibi")
    c("time_kernel", "time_kernel_beta_lr", "time_kernel_weight_decay") else character(0)
  identity_cfg[c("seed", "output_root", "quiet", "data_root", "wall_budget_seconds", "threads", "log_every",
                 setdiff(c("time_kernel", "time_kernel_beta_lr", "time_kernel_weight_decay",
                           "ppgp", "ppgp_lr"), own))] <- NULL
  summary <- list(schema_version = schema, attention = cfg$attention, optimizer = cfg$optimizer, seed = cfg$seed, protocol = protocol,
    alibi_optimizer = beta_opt,
    absolute_position_embedding = model_config$absolute_position_embedding,
    dataset = data$dataset, vocab_size = V, block_size = cfg$block_size, batch_size = cfg$batch_size,
    grad_accum_steps = A, tokens_per_update = A * cfg$batch_size * cfg$block_size,
    n_head = dims$H, d_k = dims$Dk, d_v = dims$Dv,
    configuration_id = digest::digest(identity_cfg, algo = "sha256"),
    stage_steps = cfg$max_steps, requested_steps = cfg$max_steps, start_step = 0L, completed_steps = completed,
    updates_this_run = completed, stop_reason = reason, training_seconds = training_seconds,
    full_evaluation_seconds = timing$full_evaluation, elapsed_seconds_this_run = elapsed(),
    fixed_eval_batches = as.list(eval_batches_done),
    output_backend = model$output_backend, ppgp_cache_bytes = cache_bytes,
    output_blas_library = if (model$output_backend == "blas") openwebtext_blas_library() else NULL,
    elapsed_seconds_total = elapsed(), cpp_load_seconds = compile_seconds, cpp_threads = cfg$threads,
    cpp_compiler_flags = cpp$cxxflags %||% "",
    initial_train_loss = initial$train_eval_loss, initial_val_loss = initial$val_loss,
    final_train_loss = final$train_eval_loss, final_val_loss = final$val_loss, best_val_loss = best,
    best_val_perplexity = exp(best), best_step = best_step,
    final_stage_best_val_loss = best, final_stage_best_step = best_step,
    parameters = length(best_theta), output_dir = output, metrics_file = metrics_file,
    implementation = "R-OPENWEBTEXT-CPP (double precision)",
    R = R.version.string, data_tokens = as.list(data$sizes), data_bytes = as.list(data$bytes),
    full_eval_tokens = lapply(setNames(cfg$full_eval_splits, cfg$full_eval_splits), function(s)
      openwebtext_full_eval_tokens(data, s, cfg)),
    data_sha256 = as.list(data$sha256), training_config = cfg)
  for (split in names(full)) {
    summary[[sprintf("final_stage_best_full_%s_loss", split)]] <- full[[split]]
    summary[[sprintf("final_stage_best_full_%s_perplexity", split)]] <- exp(full[[split]])
  }
  if (uses_ppgp) {
    summary$kernel <- cfg$ppgp$kernel
    summary$product_kernel <- cfg$ppgp$product_kernel
    summary$inv_gamma_init <- initial_rates
    summary$best_ppgp_kernel_hyper <- best_hyper
  }
  if (openwebtext_uses_rope(cfg$attention)) {
    summary$rope_base <- cfg$rope_base
    summary$rope_train_scale <- cfg$rope_train_scale
    if (cfg$rope_train_scale)
      summary$best_rope <- openwebtext_rope_scales(best_parameters, cfg)
  }
  summary <- c(summary, final_dynamics)
  summary$phase_seconds <- as.list(timing)
  summary$phase_seconds$unclassified <- summary$elapsed_seconds_this_run - sum(unlist(as.list(timing)))
  json_write(summary, file.path(output, "summary.json"))
  if (!cfg$quiet) {
    cat("Time breakdown (seconds; compilation excluded):\n")
    print(round(unlist(summary$phase_seconds), 3))
    for (split in names(full))
      cat(sprintf("Best model (step %d), full %s set: loss %.4f, perplexity %.1f\n", best_step, split,
                  full[[split]], exp(full[[split]])))
    if (cfg$attention == "softmax_alibi")
      for (l in seq_along(summary$time_kernel_ranges))
        cat(sprintf("Layer %d time-kernel ranges 1/beta (tokens): %s\n", l,
                    paste(sprintf("%.2f", summary$time_kernel_ranges[[l]]), collapse = " ")))
    if (isTRUE(cfg$rope_train_scale))
      for (l in seq_along(summary$best_rope$rope_frequency_multiplier))
        cat(sprintf("Best step %d | layer %d | RoPE frequency multipliers by head %s\n", best_step, l,
                    paste(sprintf("%.6f", summary$best_rope$rope_frequency_multiplier[[l]]), collapse = " ")))
    cat(sprintf("Finished: %s | %d updates | training %.1fs + full evaluation %.1fs | final val %.4f | best val %.4f (ppl %.1f, step %d)\n",
                reason, completed, training_seconds, timing$full_evaluation, final$val_loss, best, exp(best), best_step))
  }
  if (reason == "wall_budget")
    warning(sprintf("%s %s seed %d stopped by WALL_BUDGET_SECONDS after %d of %d updates", cfg$attention,
                    cfg$optimizer, cfg$seed, completed, cfg$max_steps), call. = FALSE)
  invisible(summary)
}

# The engine's persistent pool includes the calling thread. Use the same
# pool size for attention, projection, backpropagation and parameter updates.
openwebtext_threads <- function(enabled, requested) {
  if (!flag(enabled)) stop("run_parallel must be TRUE or FALSE")
  if (!enabled) return(1L)
  if (!positive_int(requested) || requested > .Machine$integer.max)
    stop("n_cores must be a positive integer")
  available <- tryCatch(parallel::detectCores(logical = TRUE), error = function(e) NA_integer_)
  if (positive_int(available) && requested > available) {
    warning(sprintf("Requested %d threads. Using the %d detected logical CPUs.", requested, available),
            call. = FALSE)
    requested <- available
  }
  as.integer(requested)
}

# Construct a single model. Direct callers default to the first listed pair.
openwebtext_run_config <- function(attention, optimizer, seed, block_size, data = NULL,
                                   threads = openwebtext_threads(run_parallel, n_cores),
                                   kernel_name = kernel[[1L]], is_product = product_kernel[[1L]]) {
  # A coordinate-specific initialization has no unique scalar equivalent.
  # In a mixed sweep the isotropic models retain PPGP_INV_GAMMA_INIT.
  init <- PPGP_BETA_INIT
  if (!flag(MATCH_ALIBI_OPTIMIZER)) stop("MATCH_ALIBI_OPTIMIZER must be TRUE or FALSE")
  use_time <- attention == "softmax_alibi" || (openwebtext_ppgp_alibi(attention) && MATCH_ALIBI_OPTIMIZER)
  if (use_time && !finite_number(TIME_KERNEL_MIN_LR_RATIO))
    stop("TIME_KERNEL_MIN_LR_RATIO must be a finite number in [0, 1]")
  if (attention %in% openwebtext_ppgp_methods && identical(is_product, FALSE) &&
      length(init) > 1L && TRUE %in% product_kernel) init <- NULL
  OpenWebTextTrainConfig(attention = attention, optimizer = optimizer,
    max_steps = if (attention %in% openwebtext_ppgp_methods) PPGP_STEPS else BASELINE_STEPS,
    batch_size = BATCH_SIZE, block_size = block_size, grad_accum_steps = GRAD_ACCUM_STEPS, n_layer = N_LAYER,
    n_head = N_HEAD, n_embd = N_EMBD,
    d_k = D_K, d_v = D_V, rope_base = ROPE_BASE, rope_train_scale = ROPE_TRAIN_SCALE,
    rope_scale_lr = ROPE_SCALE_LR, bias = BIAS, seed = seed, threads = threads,
    output_tile_tokens = OUTPUT_TILE_TOKENS, output_backend = OUTPUT_BACKEND,
    ppgp_cache_mb = PPGP_CACHE_MB, ppgp_skip_zeros = PPGP_SKIP_ZEROS,
    adamw_lr = ADAMW_LR, beta1 = ADAMW_BETA1, beta2 = ADAMW_BETA2,
    adamw_eps = ADAMW_EPS, weight_decay = WEIGHT_DECAY, muon_lr = MUON_LR, muon_momentum = MUON_MOMENTUM,
    muon_ns_steps = MUON_NS_STEPS, muon_ns_dtype = MUON_NS_DTYPE, grad_clip = GRAD_CLIP,
    warmup_steps = WARMUP_STEPS, min_lr_ratio = MIN_LR_RATIO, eval_every = EVAL_EVERY, eval_batches = EVAL_BATCHES,
    train_eval_every = TRAIN_EVAL_EVERY,
    log_every = LOG_EVERY, wall_budget_seconds = WALL_BUDGET_SECONDS, budget_covers_full_eval = BUDGET_COVERS_FULL_EVAL,
    full_eval_splits = FULL_EVAL_SPLITS, full_eval_max_tokens = FULL_EVAL_MAX_TOKENS,
    quiet = QUIET, data_root = resolve_path(DATA_ROOT), data = data,
    output_root = resolve_path(file.path(RESULTS_ROOT, "openwebtext", sprintf("T%d", block_size))),
    time_kernel = TIME_KERNELConfig(beta_init = TIME_KERNEL_BETA_INIT, train_beta = TIME_KERNEL_TRAIN_BETA),
    time_kernel_beta_lr = TIME_KERNEL_BETA_LR, time_kernel_weight_decay = TIME_KERNEL_WEIGHT_DECAY,
    time_kernel_min_lr_ratio = if (use_time) TIME_KERNEL_MIN_LR_RATIO else NULL,
    ppgp = if (attention %in% openwebtext_ppgp_methods)
      PPGPConfig(kernel = kernel_name, product_kernel = is_product, beta_init = init,
                 gamma_init = PPGP_INV_GAMMA_INIT, nugget_init = PPGP_NUGGET_INIT,
                 time_beta_init = if (openwebtext_ppgp_alibi(attention)) PPGP_ALIBI_BETA_INIT else NULL,
                 qk_norm = PPGP_QK_NORM, norm_eps = PPGP_NORM_EPS) else PPGPConfig(),
    ppgp_lr = PPGP_LR,
    ppgp_weight_decay = if (attention %in% openwebtext_ppgp_methods) PPGP_WEIGHT_DECAY else 0,
    ppgp_min_lr_ratio = if (attention %in% openwebtext_ppgp_methods) PPGP_MIN_LR_RATIO else NULL)
}

# One CSV for this invocation only. Leave earlier batches and single runs intact.
openwebtext_summary_path <- function() {
  root <- resolve_path(file.path(RESULTS_ROOT, "openwebtext"))
  path <- file.path(root, "summary.csv")
  number <- 1L
  while (file.exists(path)) {
    number <- number + 1L
    path <- file.path(root, sprintf("summary_%d.csv", number))
  }
  path
}

openwebtext_append_summary <- function(s, path, first) {
  # Use unrounded values from the run. Unrequested full evaluations stay blank.
  row <- data.frame(
    attention = s$attention, seed = s$seed, optimizer = s$optimizer, block_size = s$block_size,
    alibi_peak_lr = s$alibi_optimizer$peak_lr %||% NA_real_,
    alibi_min_lr_ratio = s$alibi_optimizer$min_lr_ratio %||% NA_real_,
    alibi_final_lr = s$alibi_optimizer$final_lr %||% NA_real_,
    alibi_weight_decay = s$alibi_optimizer$weight_decay %||% NA_real_,
    kernel = s$kernel %||% NA_character_, product_kernel = s$product_kernel %||% NA,
    requested_steps = s$requested_steps, completed_steps = s$completed_steps, stop_reason = s$stop_reason,
    parameters = s$parameters, output_backend = s$output_backend,
    final_train_loss = s$final_train_loss, final_val_loss = s$final_val_loss,
    best_step = s$best_step, best_val_loss = s$best_val_loss, best_val_perplexity = s$best_val_perplexity,
    full_val_loss = s$final_stage_best_full_val_loss %||% NA_real_,
    full_val_perplexity = s$final_stage_best_full_val_perplexity %||% NA_real_,
    full_test_loss = s$final_stage_best_full_test_loss %||% NA_real_,
    full_test_perplexity = s$final_stage_best_full_test_perplexity %||% NA_real_,
    training_seconds = s$training_seconds, full_evaluation_seconds = s$full_evaluation_seconds,
    elapsed_seconds_total = s$elapsed_seconds_total,
    metrics_file = file.path(sprintf("T%d", s$block_size), basename(s$output_dir), s$metrics_file),
    stringsAsFactors = FALSE)
  write.table(row, file = path, sep = ",", row.names = FALSE, na = "", qmethod = "double",
              col.names = first, append = !first)
}

# Expand PPGP rows only. For each original configuration run the modes of
# the first kernel, then the modes of the next kernel, in the supplied order.
openwebtext_experiment_grid <- function() {
  methods <- unique(ATTENTIONS)
  if (!length(methods) || any(!methods %in% openwebtext_attentions))
    stop("Choose one or more attention methods from ", paste(openwebtext_attentions, collapse = ", "))
  if (!length(OPTIMIZERS) || any(!OPTIMIZERS %in% c("adamw", "muon")))
    stop("OPTIMIZERS must contain muon, adamw or both")
  if (!length(SEEDS) || !all(vapply(SEEDS, positive_int, logical(1))))
    stop("SEEDS must contain positive integers")
  if (!length(BLOCK_SIZES)) stop("Choose at least one block size")
  # Preserve the original order, with seed varying fastest.
  grid <- expand.grid(seed = unique(as.integer(SEEDS)), optimizer = unique(OPTIMIZERS),
                      method = methods, block = unique(BLOCK_SIZES),
                      KEEP.OUT.ATTRS = FALSE, stringsAsFactors = FALSE)
  grid$kernel <- NA_character_
  grid$product_kernel <- NA
  gp <- grid$method %in% openwebtext_ppgp_methods
  if (!any(gp)) return(grid)
  if (!is.character(kernel) || !is.null(dim(kernel)) || !length(kernel) ||
      anyNA(kernel) || any(!kernel %in% ppgp_kernels))
    stop("Choose one or more kernels from ", paste(ppgp_kernels, collapse = ", "))
  if (!is.logical(product_kernel) || !is.null(dim(product_kernel)) ||
      !length(product_kernel) || anyNA(product_kernel))
    stop("product_kernel must be TRUE, FALSE or a nonempty logical vector without missing values")
  pairs <- expand.grid(product_kernel = unique(product_kernel), kernel = unique(kernel),
                       KEEP.OUT.ATTRS = FALSE, stringsAsFactors = FALSE)
  grid <- grid[rep(seq_len(nrow(grid)), ifelse(gp, nrow(pairs), 1L)), , drop = FALSE]
  rows <- which(grid$method %in% openwebtext_ppgp_methods)
  grid[rows, c("product_kernel", "kernel")] <- pairs[rep(seq_len(nrow(pairs)), sum(gp)), , drop = FALSE]
  rownames(grid) <- NULL
  grid
}

main_openwebtext <- function() {
  grid <- openwebtext_experiment_grid()
  threads <- openwebtext_threads(run_parallel, n_cores)
  configs <- lapply(seq_len(nrow(grid)), function(i) {
    cfg <- openwebtext_run_config(grid$method[i], grid$optimizer[i], grid$seed[i], grid$block[i],
                                 threads = threads, kernel_name = grid$kernel[i],
                                 is_product = grid$product_kernel[i])
    openwebtext_validate_train(cfg)
    cfg
  })
  data <- OpenWebTextData(resolve_path(DATA_ROOT), train_mb = TRAIN_MB, val_mb = VAL_MB, test_mb = TEST_MB,
                          seed = DATA_SEED)  # prepares the data once
  if (identical(data$dataset, "synthetic")) {
    cat(sprintf("Synthetic tokens (V = %d) | train %d, val %d, test %d\n",
                data$vocab_size, data$sizes[["train"]], data$sizes[["val"]], data$sizes[["test"]]))
  } else {
    cat(sprintf("%s (GPT-2 BPE, V = %d): tokens train %d, val %d, test %d | MB of text %.1f, %.1f, %.1f\n",
                data$label, data$vocab_size, data$sizes[["train"]], data$sizes[["val"]], data$sizes[["test"]],
                data$bytes[["train"]] / 1e6, data$bytes[["val"]] / 1e6, data$bytes[["test"]] / 1e6))
  }
  compile_seconds <- openwebtext_cpp_load()
  cat(sprintf("C++ engine ready (%.1fs, extra compiler flags: %s)\n", compile_seconds,
              if (nzchar(.openwebtext_cpp$cxxflags)) .openwebtext_cpp$cxxflags else "none"))
  cat(sprintf("One model at a time | %d C++ thread(s) per model | %d configuration(s)\n",
              threads, length(configs)))
  started <- now_seconds()
  summaries <- vector("list", length(configs))
  for (i in seq_along(configs)) {
    cfg <- configs[[i]]
    cfg$data <- data
    label <- cfg$attention
    if (cfg$attention %in% openwebtext_ppgp_methods)
      label <- paste(label, cfg$ppgp$kernel, if (cfg$ppgp$product_kernel) "product" else "isotropic", sep = " | ")
    cat(sprintf("[%d/%d] %s | seed %d | %s | T%d | %d heads | d_k %d | d_v %d\n",
                i, length(configs), label, cfg$seed, cfg$optimizer, cfg$block_size,
                cfg$n_head, cfg$d_k %||% (cfg$n_embd %/% cfg$n_head), cfg$d_v %||% (cfg$n_embd %/% cfg$n_head)))
    # train_openwebtext releases its native engine and joins all of its
    # threads before this call returns, including on errors and interrupts.
    summaries[[i]] <- train_openwebtext(cfg)
    if (length(configs) > 1L) {
      if (i == 1L) summary_path <- openwebtext_summary_path()
      openwebtext_append_summary(summaries[[i]], summary_path, first = i == 1L)
      if (i == 1L) cat("Combined summary:", summary_path, "\n")
      if (i < length(configs)) invisible(gc(verbose = FALSE))
    }
  }
  cat(sprintf("Batch wall time %.2f s (data preparation and initial build excluded)\n",
              now_seconds() - started))
  results <- do.call(rbind, lapply(summaries, function(s) {
    full_val <- s$final_stage_best_full_val_perplexity %||% NA_real_
    full_test <- s$final_stage_best_full_test_perplexity %||% NA_real_
    data.frame(T = s$block_size, attention = s$attention, optimizer = s$optimizer, seed = s$seed,
      kernel = s$kernel %||% NA_character_, product_kernel = s$product_kernel %||% NA,
      parameters = s$parameters, updates = s$completed_steps, stop = s$stop_reason,
      train_seconds = round(s$training_seconds, 1), full_eval_seconds = round(s$full_evaluation_seconds, 1),
      best_val = round(s$best_val_loss, 4),
      full_val_ppl = round(full_val, 1), full_test_ppl = round(full_test, 1), stringsAsFactors = FALSE)
  }))
  print(results, row.names = FALSE)
  if (any(results$stop != "max_steps"))
    warning("Some runs stopped early. See the stop column.", call. = FALSE)
  invisible(summaries)
}
