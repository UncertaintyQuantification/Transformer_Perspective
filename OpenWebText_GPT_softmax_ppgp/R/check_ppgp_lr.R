# Run from the project root with Rscript R/check_ppgp_lr.R. No corpus needed.
local({
  source("R/init_openwebtext.R", local = TRUE)
  openwebtext_cpp_load()
  cpp <- .openwebtext_cpp

  # Both schedules warm up together and use the same cosine phase.
  schedule <- OpenWebTextTrainConfig(attention = "ppgp_alibi", max_steps = 1000L,
    warmup_steps = 20L, min_lr_ratio = .1, ppgp_min_lr_ratio = .3)
  steps <- c(1L, 20L, 510L, 1000L)
  shared <- vapply(steps, openwebtext_lr_factor, numeric(1), cfg = schedule)
  gp <- vapply(steps, openwebtext_ppgp_lr_factor, numeric(1), cfg = schedule)
  stopifnot(max(abs(shared - c(.05, 1, .55, .1))) < 1e-14,
            max(abs(gp - c(.05, 1, .65, .3))) < 1e-14)
  for (ratio in list(0, 1, NULL)) {
    schedule$ppgp_min_lr_ratio <- ratio
    openwebtext_validate_train(schedule)
    stopifnot(openwebtext_ppgp_lr_factor(1000L, schedule) == (ratio %||% .1))
  }
  for (bad in list(-.1, 1.1, Inf, NA_real_, NaN, "0.3", c(.1, .3))) {
    schedule$ppgp_min_lr_ratio <- bad
    stopifnot(inherits(try(openwebtext_validate_train(schedule), silent = TRUE), "try-error"))
  }
  schedule$ppgp_min_lr_ratio <- .3
  for (bad in list(-.1, Inf, NA_real_, NaN, "0.2", c(.1, .3))) {
    schedule$ppgp_weight_decay <- bad
    stopifnot(inherits(try(openwebtext_validate_train(schedule), silent = TRUE), "try-error"))
  }

  # Use fresh optimizer states and identical gradients to isolate the two rates.
  update <- function(method, gp = .3, opt = "muon", wd = 0, train = TRUE, g = .01, gp_wd = 0) {
    cfg <- OpenWebTextTrainConfig(
      attention = method, optimizer = opt, n_layer = 1L, n_embd = 8L, n_head = 2L,
      d_k = 4L, d_v = 4L, block_size = 4L, threads = 1L, output_backend = "eigen",
      ppgp_lr = .05, ppgp_weight_decay = gp_wd, rope_scale_lr = .02,
      time_kernel = TIME_KERNELConfig(train_beta = train),
      time_kernel_beta_lr = .04, time_kernel_weight_decay = wd)
    model <- openwebtext_model(cfg, 11L)
    ptr <- model$engine
    on.exit(cpp$owt_free(ptr))
    tab <- model$table
    before <- cpp$owt_get_theta(ptr)
    cpp$owt_set_grad(ptr, rep(g, length(before)))
    if (is.null(gp)) cpp$owt_clip_and_step(ptr, .1) else cpp$owt_clip_and_step(ptr, .1, gp)
    list(name = rep(tab$name, tab$rows * tab$cols), before = before,
         delta = cpp$owt_get_theta(ptr) - before)
  }

  for (opt in c("adamw", "muon")) for (method in openwebtext_ppgp_methods) {
    old <- update(method, NULL, opt)
    shared <- update(method, .1, opt)
    split <- update(method, .3, opt)
    gp <- grepl("[.]attn[.]ppgp_log_", split$name)
    # All GP coefficients move, including the ALiBi row and per-head nuggets.
    # Allow for the optimizer's single-precision bias correction.
    stopifnot(identical(old, shared), identical(shared$before, split$before),
              any(gp), all(abs(shared$delta[gp]) > 1e-5),
              max(abs(split$delta[gp] - 3 * shared$delta[gp])) < 1e-7,
              identical(split$delta[!gp], shared$delta[!gp]))
    # Subtract identical gradient updates to isolate the exact AdamW decay.
    decay <- update(method, .3, opt, gp_wd = .2)
    stopifnot(identical(decay$delta[!gp], split$delta[!gp]),
              max(abs(decay$delta[gp] - split$delta[gp] + .05 * .3 * .2 * split$before[gp])) < 1e-12,
              identical(update(method, .3, opt, wd = .2), split))
    if (openwebtext_uses_rope(method)) {
      rope <- endsWith(split$name, ".attn.rope_log_scale")
      stopifnot(sum(rope) == 2L, all(abs(split$delta[rope]) > 1e-5))
    }
  }

  # Decoupled decay multiplies log beta by 1 - (.04 * .1) * wd.
  beta <- function(...) {
    u <- update("softmax_alibi", opt = "adamw", ...)
    i <- endsWith(u$name, ".attn.time_kernel_log_beta")
    stopifnot(sum(i) == 2L)
    u$delta[i] / u$before[i]
  }
  stopifnot(all(beta(g = 0, wd = 0) == 0),
            all(beta(g = 0, gp_wd = .2) == 0),
            max(abs(beta(g = 0, wd = .2) + .04 * .1 * .2)) < 1e-12,
            all(beta(train = FALSE, wd = .2) == 0),
            all(beta() != 0), identical(beta(gp = .1), beta(gp = .3)))
  # Freeze one group at a time in both training entry points. A repeated
  # micro-batch should give the same update as the single-batch path.
  batch_update <- function(accumulate, general, gp) {
    cfg <- OpenWebTextTrainConfig(attention = "ppgp_alibi",
      n_layer = 1L, n_embd = 8L, n_head = 2L, d_k = 4L, d_v = 4L, threads = 1L,
      block_size = 4L, output_backend = "eigen")
    model <- openwebtext_model(cfg, 11L)
    ptr <- model$engine
    on.exit(cpp$owt_free(ptr))
    x <- matrix(1:4, 1L)
    y <- matrix(2:5, 1L)
    before <- cpp$owt_get_theta(ptr)
    if (accumulate) cpp$owt_train_step_accum(ptr, list(x, x), list(y, y), general, gp) else
      cpp$owt_train_step(ptr, x, y, general, gp)
    tab <- model$table
    is_gp <- grepl("[.]attn[.]ppgp_log_", rep(tab$name, tab$rows * tab$cols))
    delta <- cpp$owt_get_theta(ptr) - before
    stopifnot(any(delta[is_gp] != 0) == (gp > 0), any(delta[!is_gp] != 0) == (general > 0))
    delta
  }
  for (g in c(0, .3))
    stopifnot(identical(batch_update(FALSE, .3 - g, g), batch_update(TRUE, .3 - g, g)))
  cat("GP-specific rates and decay, legacy updates, RoPE and softmax ALiBi decay checks passed.\n")
})
