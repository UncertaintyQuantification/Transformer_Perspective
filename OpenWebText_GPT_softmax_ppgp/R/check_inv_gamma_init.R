# Offline check. From the project root run Rscript R/check_inv_gamma_init.R.
local({
  previous <- options(tinygpt.source_only = TRUE)
  on.exit(options(previous))
  source("run_experiment_openwebtext.R", local = TRUE)
  N_HEAD <- 3L
  N_LAYER <- 2L
  D_K <- 6L
  D_V <- 4L
  N_EMBD <- 12L
  PPGP_BETA_INIT <- NULL
  PPGP_ALIBI_BETA_INIT <- TIME_KERNEL_BETA_INIT <- "geometric"
  product_kernel <- TRUE
  set.seed(3L)
  PPGP_INV_GAMMA_INIT <- 1 / sqrt(D_K) + 1 / sqrt(D_K) * runif(D_K)
  coordinates <- PPGP_INV_GAMMA_INIT
  heads <- c(.17, .36, .52)
  both <- outer(coordinates, heads, "*")
  config <- function(method, product) {
    cfg <- openwebtext_run_config(method, "muon", 3L, 8L, threads = 1L,
                                 kernel_name = "Gaussian", is_product = product)
    openwebtext_validate_train(cfg)
    cfg
  }
  check <- function(method, product, expected) {
    cfg <- config(method, product)
    model <- openwebtext_model(cfg, 23L)
    on.exit(.openwebtext_cpp$owt_free(model$engine))
    p <- openwebtext_get_parameters(model)
    m <- if (product) D_K else 1L
    want <- matrix(log(expected), m, N_HEAD)
    for (l in seq_len(N_LAYER)) {
      key <- sprintf("transformer.h.%d.attn.", l - 1L)
      x <- p[[paste0(key, "ppgp_log_hyper")]]
      stopifnot(identical(x[seq_len(m), , drop = FALSE], want))
      stopifnot(nrow(x) == m + 1L + as.integer(openwebtext_ppgp_alibi(method)),
                all(x[nrow(x), ] == log(PPGP_NUGGET_INIT)))
      if (openwebtext_ppgp_alibi(method))
        stopifnot(identical(x[m + 1L, ], log(2^(-8 * seq_len(N_HEAD) / N_HEAD))))
    }
  }
  for (method in openwebtext_ppgp_methods) {
    PPGP_INV_GAMMA_INIT <- coordinates
    check(method, TRUE, coordinates)
    PPGP_INV_GAMMA_INIT <- both
    check(method, TRUE, both)
    PPGP_INV_GAMMA_INIT <- heads
    check(method, FALSE, heads)
    PPGP_INV_GAMMA_INIT <- .31
    for (product in c(FALSE, TRUE)) check(method, product, .31)
    PPGP_BETA_INIT <- .73
    for (product in c(FALSE, TRUE)) check(method, product, .73)
    PPGP_BETA_INIT <- NULL
  }
  for (product in c(FALSE, TRUE)) {
    product_kernel <- product
    for (bad in list(0, -1, Inf, NaN, c(.2, .3), numeric(), "0.3",
                     replace(if (product) coordinates else heads, 2L, NA_real_), t(both))) {
      PPGP_INV_GAMMA_INIT <- bad
      stopifnot(inherits(try(config("ppgp", product), silent = TRUE), "try-error"))
    }
  }
  cat("Inverse gamma initialization checks passed for all three PPGP methods.\n")
})
