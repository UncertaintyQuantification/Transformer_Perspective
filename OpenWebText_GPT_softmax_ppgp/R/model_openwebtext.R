# Settings, C++ loader, initial weights, parameter bookkeeping and evaluation of the
# GPT with the mixers listed in openwebtext_attentions.
# Source after init_openwebtext.R and data_openwebtext.R.
openwebtext_ppgp_methods <- c("ppgp", "ppgp_alibi", "ppgp_rope")
openwebtext_attentions <- c("softmax", "softmax_alibi", "softmax_rope", openwebtext_ppgp_methods)

openwebtext_uses_rope <- function(method) method %in% c("softmax_rope", "ppgp_rope")
openwebtext_has_positions <- function(method) method %in% c("softmax", "ppgp")
openwebtext_ppgp_alibi <- function(method) method %in% "ppgp_alibi"

positive_int <- function(x) is.numeric(x) && length(x) == 1L && is.finite(x) && x >= 1 && x == floor(x)
positive_number <- function(x) is.numeric(x) && length(x) == 1L && is.finite(x) && x > 0
finite_number <- function(x) is.numeric(x) && length(x) == 1L && is.finite(x)
flag <- function(x) is.logical(x) && length(x) == 1L && !is.na(x)

# ------------------------------------------------------------------ shared shape
# Every attention has n_head heads with query/key width d_k and value width d_v per head
# (NULL: n_embd / n_head). Its n_head * d_v output features per token enter the residual
# stream through the output projection (c_proj).
openwebtext_dims <- function(cfg) {
  M <- cfg$n_embd %/% cfg$n_head
  list(H = as.integer(cfg$n_head), Dk = as.integer(cfg$d_k %||% M), Dv = as.integer(cfg$d_v %||% M))
}

# ------------------------------------------------------------------ softmax_alibi settings
# No absolute positional embedding. For query i and key j <= i the score is
# q_i.k_j / sqrt(d_k) - beta_h (i - j), with beta_h = exp(attn.time_kernel_log_beta[h]).
# beta_init "geometric": beta_h = 2^(-8h/H), h = 1, ..., H (the ALiBi slopes), so the
# ranges 1/beta_h are 4, 16, 64 and 256 tokens for H = 4. Numeric: a positive scalar shared
# by all heads, or one positive value per head. train_beta = FALSE keeps beta fixed.
TIME_KERNELConfig <- function(...) {
  defaults <- list(beta_init = "geometric", train_beta = TRUE)
  changes <- list(...)
  if (length(setdiff(names(changes), names(defaults)))) stop("Unknown time-kernel setting")
  for (key in names(changes)) defaults[key] <- changes[key]
  time_kernel_validate(defaults)
  defaults
}
time_kernel_validate <- function(cfg) {
  b <- cfg$beta_init
  if (is.character(b)) {
    if (length(b) != 1L || is.na(b) || b != "geometric") stop("Time-kernel beta_init must be geometric or positive numeric")
  } else if (!is.numeric(b) || !length(b) || any(!is.finite(b)) || any(b <= 0))
    stop("Numeric time-kernel beta_init must be strictly positive")
  if (!flag(cfg$train_beta)) stop("Invalid time-kernel train_beta")
  invisible(TRUE)
}
time_kernel_initial_beta <- function(cfg, H) {
  init <- cfg$beta_init
  if (identical(init, "geometric")) return(2^(-8 * seq_len(H) / H))
  if (length(init) == 1L) return(rep(init, H))
  if (length(init) == H) return(as.numeric(init))
  stop("Time-kernel beta_init must be geometric, a scalar, or one value per head")
}

# ------------------------------------------------------------------ causal GP/PPGP attention
# Each head computes its own zero-mean GP predictive mean at token t.
#   output[t] = r(q[t], k[1:t])' (K(k[1:t], k[1:t]) + nugget I)^-1 V[1:t].
# Each layer stores one column per head. Its first row (isotropic) or Dk rows
# (product) are log coefficients shared by K and r. Next comes the log time
# decay for ppgp_alibi only. The final row holds the log nugget for each head.
ppgp_kernels <- c("Gaussian", "matern_5_2", "matern_3_2", "exp")
PPGPConfig <- function(...) {
  cfg <- list(kernel="Gaussian", product_kernel=FALSE, beta_init=NULL,
              gamma_init=NULL, time_beta_init="geometric", nugget_init=0.1,
              qk_norm=TRUE, norm_eps=1e-8)
  updates <- list(...)
  if(length(setdiff(names(updates), names(cfg)))) stop("Unknown PPGP settings")
  for(nm in names(updates)) cfg[nm] <- updates[nm]
  ppgp_validate(cfg)
  cfg
}
# Parameter columns are heads. A product-kernel vector is in coordinate
# order and an isotropic vector is in head order, including when Dk == H.
ppgp_initial_rates <- function(pg, Dk, H) {
  x <- pg$beta_init %||% pg$gamma_init %||% (1 / (2 * sqrt(Dk)))
  if (!pg$product_kernel) {
    if (is.matrix(x) || !length(x) %in% c(1L, H))
      stop("With product_kernel = FALSE, PPGP_INV_GAMMA_INIT needs one number or N_HEAD (",
           H, ") values. For D_K coordinate values, set product_kernel = TRUE.")
    return(matrix(x, 1L, H))
  }
  if (is.matrix(x)) {
    if (nrow(x) != Dk || ncol(x) != H)
      stop("PPGP_INV_GAMMA_INIT needs a D_K by N_HEAD matrix (", Dk, " by ", H, ")")
    return(unname(x))
  }
  if (!length(x) %in% c(1L, Dk))
    stop("With product_kernel = TRUE, PPGP_INV_GAMMA_INIT needs a scalar, D_K (",
         Dk, ") coordinate values or a D_K by N_HEAD matrix.")
  matrix(x, Dk, H)
}
ppgp_validate <- function(cfg, Dk = NULL, H = NULL) {
  if (!is.character(cfg$kernel) || length(cfg$kernel) != 1L || !cfg$kernel %in% ppgp_kernels)
    stop("PPGP kernel must be one of ", paste(ppgp_kernels, collapse = ", "))
  if (!flag(cfg$product_kernel)) stop("PPGP product_kernel must be TRUE or FALSE")
  b <- cfg$beta_init
  if (!is.null(b)) {
    if (!is.numeric(b) || !is.null(dim(b)) || !length(b) || any(!is.finite(b)) || any(b <= 0))
      stop("PPGP beta_init must contain finite positive values")
    if (length(b) != 1L && (!cfg$product_kernel || (!is.null(Dk) && length(b) != Dk)))
      stop("PPGP beta_init needs a scalar or, for a product kernel, one value per query/key coordinate")
  }
  g <- cfg$gamma_init
  if (!is.null(g) && (!is.numeric(g) || !length(g) || (!is.null(dim(g)) && !is.matrix(g)) ||
                      any(!is.finite(g)) || any(g <= 0)))
    stop("PPGP_INV_GAMMA_INIT must contain finite positive inverse gammas")
  if (!is.null(Dk) && !is.null(H)) ppgp_initial_rates(cfg, Dk, H)
  if(!positive_number(cfg$nugget_init) || !positive_number(cfg$norm_eps) || !flag(cfg$qk_norm))
    stop("PPGP nugget, norm epsilon or normalization settings are invalid")
  if (!is.null(cfg$time_beta_init))
    time_kernel_validate(list(beta_init=cfg$time_beta_init, train_beta=TRUE))
  invisible(TRUE)
}

# ------------------------------------------------------------------ training settings
OpenWebTextTrainConfig <- function(...) {
  cfg <- list(attention = "softmax", optimizer = "muon", max_steps = 1000L,
    batch_size = 8L, block_size = 256L, grad_accum_steps = 1L, n_layer = 2L, n_head = 4L, n_embd = 64L,
    d_k = NULL, d_v = NULL, rope_base = 10000, rope_train_scale = TRUE, rope_scale_lr = 1e-3,
    bias = TRUE, seed = 1L, threads = 4L, output_tile_tokens = 256L,
    output_backend = tolower(Sys.getenv("OWT_OUTPUT_BACKEND", "auto")),
    ppgp_cache_mb = as.numeric(Sys.getenv("OWT_PPGP_CACHE_MB", "256")), ppgp_skip_zeros = TRUE,
    adamw_lr = 1e-2, beta1 = 0.9, beta2 = 0.99, adamw_eps = 1e-8, weight_decay = 0.1,
    muon_lr = 0.05, muon_momentum = 0.95, muon_ns_steps = 5L, muon_ns_dtype = "float32",
    grad_clip = 1, warmup_steps = 20L, min_lr_ratio = 0.1, ppgp_min_lr_ratio = NULL,
    eval_every = 10L, train_eval_every = 50L, eval_batches = 4L, log_every = 10L, wall_budget_seconds = Inf,
    budget_covers_full_eval = FALSE, full_eval_splits = c("val", "test"), full_eval_max_tokens = NULL,
    quiet = FALSE, data_root = file.path(ROOT, "data"), data = NULL, vocab_size = 50257L,
    output_root = file.path(ROOT, "results_openwebtext"),
    time_kernel = TIME_KERNELConfig(), time_kernel_beta_lr = 1e-2, time_kernel_weight_decay = 0,
    time_kernel_min_lr_ratio = NULL,
    ppgp = PPGPConfig(), ppgp_lr = 1e-3, ppgp_weight_decay = 0)
  updates <- list(...)
  unknown <- setdiff(names(updates), names(cfg))
  if (length(unknown)) stop("Unknown settings: ", paste(unknown, collapse = ", "))
  for (key in names(updates)) cfg[key] <- updates[key]
  cfg
}
openwebtext_validate_train <- function(cfg) {
  if (length(cfg$attention) != 1L || !cfg$attention %in% openwebtext_attentions) stop("Unknown attention")
  if (length(cfg$optimizer) != 1L || !cfg$optimizer %in% c("adamw", "muon")) stop("optimizer must be adamw or muon")
  for (key in c("max_steps", "batch_size", "block_size", "grad_accum_steps", "n_layer", "n_head", "n_embd", "seed",
                "threads", "output_tile_tokens", "eval_every", "eval_batches", "log_every", "muon_ns_steps", "vocab_size"))
    if (!positive_int(cfg[[key]])) stop(key, " must be a positive integer")
  for (key in c("d_k", "d_v", "train_eval_every"))
    if (!is.null(cfg[[key]]) && !positive_int(cfg[[key]])) stop(key, " must be NULL or a positive integer")
  if ((is.null(cfg$d_k) || is.null(cfg$d_v)) && cfg$n_embd %% cfg$n_head != 0)
    stop("n_embd must be divisible by n_head when d_k or d_v is NULL")
  if (!is.null(cfg$output_backend) && (length(cfg$output_backend) != 1L ||
      !cfg$output_backend %in% c("auto", "eigen", "blas")))
    stop("output_backend must be auto, eigen or blas")
  if (!is.null(cfg$ppgp_cache_mb) && (!finite_number(cfg$ppgp_cache_mb) || cfg$ppgp_cache_mb < 0))
    stop("ppgp_cache_mb must be finite and nonnegative")
  if (!flag(cfg$ppgp_skip_zeros %||% TRUE)) stop("ppgp_skip_zeros must be TRUE or FALSE")
  if (!flag(cfg$bias)) stop("bias must be TRUE or FALSE")
  if (length(cfg$muon_ns_dtype) != 1L || !cfg$muon_ns_dtype %in% c("float32", "float64"))
    stop("muon_ns_dtype must be float32 or float64")
  if (length(setdiff(cfg$full_eval_splits, c("val", "test")))) stop("full_eval_splits must be a subset of val, test")
  if (!is.null(cfg$full_eval_max_tokens) && !positive_int(cfg$full_eval_max_tokens))
    stop("full_eval_max_tokens must be NULL or a positive integer")
  if (!flag(cfg$budget_covers_full_eval)) stop("budget_covers_full_eval must be TRUE or FALSE")
  for (key in c("adamw_lr", "adamw_eps", "muon_lr", "grad_clip",
                "wall_budget_seconds", "ppgp_lr"))
    if (!is.numeric(cfg[[key]]) || length(cfg[[key]]) != 1L || is.na(cfg[[key]]) || cfg[[key]] <= 0) stop("Invalid ", key)
  for (key in c("weight_decay", "time_kernel_weight_decay", "warmup_steps"))
    if (!is.numeric(cfg[[key]]) || length(cfg[[key]]) != 1L || !is.finite(cfg[[key]]) || cfg[[key]] < 0) stop("Invalid ", key)
  for (key in c("beta1", "beta2", "muon_momentum"))
    if (!is.numeric(cfg[[key]]) || length(cfg[[key]]) != 1L || !is.finite(cfg[[key]]) || cfg[[key]] < 0 || cfg[[key]] >= 1)
      stop("Invalid ", key)
  if (!finite_number(cfg$min_lr_ratio) || cfg$min_lr_ratio < 0 || cfg$min_lr_ratio > 1)
    stop("MIN_LR_RATIO must be a finite number in [0, 1]")
  time_min <- cfg$time_kernel_min_lr_ratio
  if (!is.null(time_min) && (!finite_number(time_min) || time_min < 0 || time_min > 1))
    stop("TIME_KERNEL_MIN_LR_RATIO must be a finite number in [0, 1]")
  if (!positive_number(cfg$time_kernel_beta_lr))
    stop("TIME_KERNEL_BETA_LR must be a finite positive number")
  gp_min <- cfg$ppgp_min_lr_ratio
  if (!is.null(gp_min) && (!finite_number(gp_min) || gp_min < 0 || gp_min > 1))
    stop("PPGP_MIN_LR_RATIO must be a finite number in [0, 1]")
  gp_wd <- cfg$ppgp_weight_decay %||% 0
  if (!finite_number(gp_wd) || gp_wd < 0)
    stop("PPGP_WEIGHT_DECAY must be a finite nonnegative number")
  time_kernel_validate(cfg$time_kernel)
  b <- cfg$time_kernel$beta_init
  if (is.numeric(b) && !length(b) %in% c(1L, as.integer(cfg$n_head))) stop("Time-kernel beta_init needs 1 or n_head values")
  d <- openwebtext_dims(cfg)
  if (cfg$attention %in% openwebtext_ppgp_methods) ppgp_validate(cfg$ppgp, d$Dk, d$H)
  if (openwebtext_uses_rope(cfg$attention)) {
    if (d$Dk %% 2L != 0L) stop("RoPE requires even d_k per head")
    if (!finite_number(cfg$rope_base) || cfg$rope_base <= 1)
      stop("rope_base must be finite and greater than 1")
    if (!flag(cfg$rope_train_scale)) stop("rope_train_scale must be TRUE or FALSE")
    if (cfg$rope_train_scale && !positive_number(cfg$rope_scale_lr))
      stop("rope_scale_lr must be finite and positive")
  }
  if (openwebtext_ppgp_alibi(cfg$attention)) {
    b <- cfg$ppgp$time_beta_init
    if (is.null(b) || (is.numeric(b) && !length(b) %in% c(1L, cfg$n_head)))
      stop(cfg$attention, " needs a geometric, scalar or per-head time_beta_init")
  }
  invisible(TRUE)
}

# Shared linear warmup, then cosine decay with a group-specific final ratio.
openwebtext_lr_factor <- function(step, cfg, min_lr_ratio = cfg$min_lr_ratio) {
  if (cfg$warmup_steps > 0 && step <= cfg$warmup_steps) return(step / cfg$warmup_steps)
  span <- max(1, cfg$max_steps - cfg$warmup_steps)
  ratio <- min(1, max(0, (step - cfg$warmup_steps) / span))
  min_lr_ratio + (1 - min_lr_ratio) * 0.5 * (1 + cos(pi * ratio))
}

# Direct callers and older configurations can omit the GP-specific setting.
openwebtext_ppgp_lr_factor <- function(step, cfg)
  openwebtext_lr_factor(step, cfg, cfg$ppgp_min_lr_ratio %||% cfg$min_lr_ratio)

# Effective optimizer for the temporal slope only. Older configurations lack
# the ratio, so softmax inherits the general schedule and GP uses its GP group.
openwebtext_alibi_optimizer <- function(cfg) {
  gp <- openwebtext_ppgp_alibi(cfg$attention)
  if (!gp && !(cfg$attention == "softmax_alibi" && isTRUE(cfg$time_kernel$train_beta)))
    return(NULL)
  if (gp && is.null(cfg$time_kernel_min_lr_ratio))
    return(list(peak_lr = cfg$ppgp_lr, min_lr_ratio = cfg$ppgp_min_lr_ratio %||% cfg$min_lr_ratio,
                weight_decay = cfg$ppgp_weight_decay %||% 0))
  list(peak_lr = cfg$time_kernel_beta_lr, min_lr_ratio = cfg$time_kernel_min_lr_ratio %||% cfg$min_lr_ratio,
       weight_decay = cfg$time_kernel_weight_decay)
}

# ------------------------------------------------------------------ C++ engine
.openwebtext_cpp <- if (exists(".openwebtext_cpp", inherits = FALSE)) .openwebtext_cpp else new.env(parent = globalenv())
# Enable native Eigen vectorization on x86. Fused operations may affect rounding.
# Windows keeps "-O3" only, because MinGW does not align the stack for AVX registers.
# Set options(openwebtext.cxxflags = "") before sourcing to use R's default flags.
openwebtext_cxxflags <- function() {
  flags <- getOption("openwebtext.cxxflags")
  if (!is.null(flags)) return(as.character(flags)[1])
  x86 <- grepl("^(x86_64|amd64|i[3-6]86)", R.version$arch)
  if (.Platform$OS.type == "windows" || !x86) "-O3" else "-O3 -march=native"
}
# Temporary Makevars that keeps the user's own Makevars (if any) and appends the flags
# after R's CXXFLAGS, so that they take precedence. NULL if make cannot include the
# user's file (a path with spaces).
openwebtext_makevars <- function(flags, mac_libs = NULL) {
  user <- Sys.getenv("R_MAKEVARS_USER")
  if (!nzchar(user)) {
    home <- file.path(path.expand("~"), ".R")
    candidates <- if (.Platform$OS.type == "windows") file.path(home, c("Makevars.win64", "Makevars.win")) else
      file.path(home, c(paste0("Makevars-", R.version$platform), "Makevars"))
    user <- c(candidates[file.exists(candidates)], "")[1]
  }
  if (nzchar(user)) {
    user <- normalizePath(user, winslash = "/", mustWork = FALSE)
    if (grepl(" ", user)) return(NULL)
  }
  path <- tempfile("openwebtext_Makevars_")
  vars <- c("CXXFLAGS", "CXX11FLAGS", "CXX14FLAGS", "CXX17FLAGS", "CXX20FLAGS")
  # On macOS, isolate this model's link step even when a personal Makevars
  # supplies R's Fortran libraries. Never change the personal file.
  writeLines(c(if (nzchar(user)) paste("include", user),
               if (nzchar(flags)) paste(vars, "+=", flags),
               if (!is.null(mac_libs)) "override FLIBS :=",
               if (!is.null(mac_libs)) paste("override PKG_LIBS =", mac_libs)), path)
  path
}
# The engine calls DGEMM but contains no Fortran objects. Apple's framework
# exports the BLAS entry point itself. R's optional macOS GNU Fortran runtime
# is unnecessary, including when the user opts for the shared R BLAS.
openwebtext_link_plan <- function(system = Sys.info()[["sysname"]],
                                  accelerate = Sys.getenv("OWT_APPLE_ACCELERATE", "1"),
                                  eigen_only = isTRUE(getOption("openwebtext.eigen_only", FALSE))) {
  mac <- identical(system, "Darwin")
  apple <- mac && !eigen_only && !identical(accelerate, "0")
  libs <- if (eigen_only) "" else if (apple) "-framework Accelerate" else
    if (mac) "$(BLAS_LIBS)" else "$(BLAS_LIBS) $(FLIBS)"
  list(mac = mac, apple = apple, eigen_only = eigen_only, libs = libs)
}

# Compiles openwebtext_gpt_cpp.cpp (with its headers) once (about one minute) and
# reuses the compiled library from .openwebtext_cpp_cache afterwards (one subfolder per
# flag set and source version). If the build with the extra flags fails, R's default
# flags are used. Returns seconds.
openwebtext_cpp_load <- function(root = ROOT, rebuild = FALSE, verbose = FALSE) {
  sources <- file.path(root, "src", c("openwebtext_gpt_cpp.cpp", "ppgp_causal_core.h",
                                      "gpt2_bpe_core.h", "gpt2_unicode_tables.h"))
  file <- sources[[1L]]
  plan <- openwebtext_link_plan()
  # A prior build may have fallen back to Eigen when the Mac lacked gfortran.
  # Use a fresh cache namespace and distinguish the selected linker options.
  hashes <- vapply(sources, function(p) digest::digest(file = p, algo = "sha256"), "")
  signature <- digest::digest(list("owt-link-v2", hashes, plan), algo = "sha256")
  tick <- now_seconds()
  if (exists("source_hash", .openwebtext_cpp, inherits = FALSE)) {
    if (!identical(signature, .openwebtext_cpp$source_hash)) stop("C++ source or build settings changed. Restart R before loading the engine.")
    return(invisible(now_seconds() - tick))
  }
  # Direct R/RStudio sessions need the same thread request as the launcher.
  # Respect an explicit user setting. The launcher also sets it before R starts.
  if (plan$apple && !nzchar(Sys.getenv("VECLIB_MAXIMUM_THREADS")))
    Sys.setenv(VECLIB_MAXIMUM_THREADS = "1")
  build <- function(flags, blas = TRUE) {
    # Restore the caller's build environment after successes and failures.
    keys <- c("PKG_LIBS", "PKG_CPPFLAGS", "R_MAKEVARS_USER")
    saved <- Sys.getenv(keys, unset = NA_character_)
    makevars <- NULL
    on.exit({
      for (k in keys) {
        if (is.na(saved[[k]])) Sys.unsetenv(k) else do.call(Sys.setenv, setNames(list(saved[[k]]), k))
      }
      if (!is.null(makevars)) unlink(makevars)
    }, add = TRUE)
    mac_libs <- if (!plan$mac) NULL else if (blas) plan$libs else ""
    if (plan$mac) {
      Sys.setenv(PKG_LIBS = mac_libs)
    } else if (blas) {
      Sys.setenv(PKG_LIBS = trimws(paste(Sys.getenv("PKG_LIBS"), plan$libs)))
    }
    if (!blas)
      Sys.setenv(PKG_CPPFLAGS = trimws(paste(Sys.getenv("PKG_CPPFLAGS"), "-DOWT_EIGEN_ONLY")))
    if (nzchar(flags) || plan$mac) {
      makevars <- openwebtext_makevars(flags, mac_libs)
      if (is.null(makevars) && nzchar(flags)) stop("the user Makevars path contains spaces")
      if (!is.null(makevars)) Sys.setenv(R_MAKEVARS_USER = makevars)
    }
    tag <- paste0(if (nzchar(flags)) paste0("flags_", substr(digest::digest(flags, algo = "md5"), 1, 8)) else "default",
                  if (!blas) "_eigen_" else if (plan$apple) "_accelerate_" else "_blas_", substr(signature, 1, 8))
    cache <- file.path(root, ".openwebtext_cpp_cache", tag)
    Rcpp::sourceCpp(file, env = .openwebtext_cpp, rebuild = rebuild, verbose = verbose, showOutput = verbose,
                    cacheDir = cache)
  }
  flags <- openwebtext_cxxflags()
  # Some compiler setups have Eigen but lack the Fortran runtime for BLAS.
  # Keep an optimized Eigen-only build available on those systems.
  build_with_fallback <- function(flags) {
    if (plan$eigen_only) return(build(flags, FALSE))
    tryCatch(build(flags), error = function(e) {
      message("BLAS build failed (", conditionMessage(e), "). Retrying with Eigen only.")
      build(flags, FALSE)
    })
  }
  built <- tryCatch({ build_with_fallback(flags); TRUE }, error = function(e) {
    if (!nzchar(flags)) stop(e)
    message(sprintf("Compiling with '%s' failed (%s). Using R's default compiler flags.", flags, conditionMessage(e)))
    FALSE
  })
  if (!built) { flags <- ""; build_with_fallback(flags) }
  .openwebtext_cpp$apple <- plan$apple && .openwebtext_cpp$owt_has_blas()
  if (.openwebtext_cpp$apple)
    message("OpenWebText linked Apple Accelerate for double-precision BLAS.")
  .openwebtext_cpp$cxxflags <- flags
  .openwebtext_cpp$source_hash <- signature
  invisible(now_seconds() - tick)
}
# All mixers share the tied output projection. Its backend depends only on
# build support, the BLAS provider and the thread settings, never the mixer.
openwebtext_blas_library <- function() {
  if (isTRUE(.openwebtext_cpp$apple)) return("Apple Accelerate")
  path <- unname(extSoftVersion()["BLAS"])
  if (!length(path) || is.na(path)) "" else path
}
openwebtext_blas_thread_var <- function(path) {
  # R can report either a vendor library or a generic libblas in a
  # vendor-specific directory (e.g. openblas-pthread/libblas.so.3).
  # Ignore unrelated user/project names higher up the path.
  path <- tolower(chartr("\\", "/", path))
  name <- basename(path)
  if (grepl("^(lib|r)?blas([._-]|$)", name)) {
    if (grepl("/(accelerate|veclib)[.]framework/", path)) return("VECLIB_MAXIMUM_THREADS")
    name <- basename(dirname(path))
  }
  if (grepl("^(lib)?openblas([po]?([._ 0-9-]|$))", name)) {
    if (grepl("openmp|openblaso[.-]", name) ||
        grepl("^openblas-openmp", basename(dirname(path)))) return("OMP_NUM_THREADS")
    return("OPENBLAS_NUM_THREADS")
  }
  if (grepl("^(lib|apple )?(accelerate|veclib)([._ -]|$)", name)) return("VECLIB_MAXIMUM_THREADS")
  if (grepl("^(lib|intel )?(one)?mkl([._ 0-9-]|$)", name)) return("MKL_NUM_THREADS")
  if (grepl("^(lib)?blis([._ 0-9-]|$)", name)) return("BLIS_NUM_THREADS")
  NULL
}
openwebtext_output_backend <- function(cfg) {
  request <- cfg$output_backend %||% "auto"
  if (!is.character(request) || length(request) != 1L || !request %in% c("auto", "blas", "eigen"))
    stop("output_backend must be auto, eigen or blas")
  if (request == "eigen") return("eigen")
  if (!.openwebtext_cpp$owt_has_blas()) {
    if (request == "blas") stop("BLAS requested with an Eigen-only build. Check the compiler and linker output.")
    return("eigen")
  }
  if (request == "blas") return("blas")
  variable <- openwebtext_blas_thread_var(openwebtext_blas_library())
  if (is.null(variable) || Sys.getenv(variable) != "1") return("eigen")
  if (variable %in% c("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS") &&
      !Sys.getenv("OPENBLAS_DEFAULT_NUM_THREADS") %in% c("", "1")) return("eigen")
  "blas"
}

openwebtext_engine_settings <- function(cfg, vocab_size) {
  d <- openwebtext_dims(cfg)
  pg <- cfg$ppgp
  if (cfg$attention %in% openwebtext_ppgp_methods) ppgp_validate(pg, d$Dk, d$H)
  list(vocab_size = as.integer(vocab_size), block_size = as.integer(cfg$block_size), n_layer = as.integer(cfg$n_layer),
    n_head = d$H, n_embd = as.integer(cfg$n_embd), d_k = d$Dk, d_v = d$Dv, bias = isTRUE(cfg$bias),
    attention = cfg$attention,
    rope_base = if (openwebtext_uses_rope(cfg$attention)) cfg$rope_base else NULL,
    # Older fixed-RoPE checkpoints have no scale flag or scale weights.
    rope_train_scale = openwebtext_uses_rope(cfg$attention) && isTRUE(cfg$rope_train_scale),
    rope_scale_lr = cfg$rope_scale_lr,
    optimizer = cfg$optimizer,
    adamw_lr = cfg$adamw_lr, beta1 = cfg$beta1, beta2 = cfg$beta2, adamw_eps = cfg$adamw_eps,
    weight_decay = cfg$weight_decay, muon_lr = cfg$muon_lr, muon_momentum = cfg$muon_momentum,
    muon_ns_steps = as.integer(cfg$muon_ns_steps), muon_ns_dtype = cfg$muon_ns_dtype,
    grad_clip = cfg$grad_clip, threads = as.integer(cfg$threads),
    output_tile_tokens = as.integer(cfg$output_tile_tokens),
    use_blas = openwebtext_output_backend(cfg) == "blas",
    ppgp_cache_mb = cfg$ppgp_cache_mb %||% 256,
    ppgp_skip_zeros = cfg$ppgp_skip_zeros %||% TRUE,
    ppgp_kernel = pg$kernel %||% "Gaussian", ppgp_product_kernel = isTRUE(pg$product_kernel),
    ppgp_qk_norm=isTRUE(pg$qk_norm), ppgp_norm_eps=pg$norm_eps, ppgp_lr=cfg$ppgp_lr,
    ppgp_weight_decay = cfg$ppgp_weight_decay %||% 0,
    time_kernel_beta_lr = cfg$time_kernel_beta_lr, time_kernel_weight_decay = cfg$time_kernel_weight_decay,
    train_time_beta = isTRUE(cfg$time_kernel$train_beta))
}

# ------------------------------------------------------------------ parameters
# A parameter list holds one R matrix per weight matrix ([out, in], as in torch)
# and one numeric vector per vector parameter, named as the torch state_dict.
openwebtext_parameter_list <- function(theta, table) {
  out <- vector("list", nrow(table))
  names(out) <- table$name
  for (i in seq_len(nrow(table))) {
    x <- theta[table$offset[i] - 1 + seq_len(table$rows[i] * table$cols[i])]
    out[[i]] <- if (table$cols[i] == 1L) x else matrix(x, table$rows[i], table$cols[i])
  }
  out
}
openwebtext_parameter_vector <- function(parameters, table) {
  if ("transformer.wpe.weight" %in% names(parameters) && !"transformer.wpe.weight" %in% table$name)
    stop("Absolute position weights cannot be loaded as ALiBi or RoPE. Use the original checkpoint method.")
  scales <- names(parameters)[endsWith(names(parameters), ".attn.rope_log_scale")]
  if (any(!scales %in% table$name))
    stop("This model cannot load the supplied RoPE scales. Check the attention and rope_train_scale.")
  theta <- numeric(sum(table$rows * table$cols))
  for (i in seq_len(nrow(table))) {
    x <- parameters[[table$name[i]]]
    if (is.null(x) || length(x) != table$rows[i] * table$cols[i]) stop("Parameter ", table$name[i], " is missing or has the wrong size")
    theta[table$offset[i] - 1 + seq_len(length(x))] <- as.numeric(x)
  }
  theta
}

# Initial weights, drawn with R's generator in a fixed order that does not depend on
# the attention, so every attention of one seed starts from the same GPT:
#   wte, wpe ~ N(0, 0.02^2); per block c_attn (n_head (2 d_k + d_v) x n_embd) and
#   mlp.c_fc ~ N(0, 0.02^2), attn.c_proj (n_embd x n_head d_v) and mlp.c_proj
#   ~ N(0, 0.02^2 / (2 n_layer)); biases 0, LayerNorm 1 and 0.
# The output layer is tied to wte. Softmax ALiBi adds one log slope per head.
openwebtext_initial_parameters <- function(cfg, vocab_size, table) {
  C <- cfg$n_embd; L <- cfg$n_layer; d <- openwebtext_dims(cfg); H <- d$H; Dk <- d$Dk; Dv <- d$Dv
  normal <- function(rows, cols, sd) matrix(stats::rnorm(rows * cols, 0, sd), rows, cols)
  base <- openwebtext_with_rng(openwebtext_rng_stream(cfg$seed), {
    out <- list(wte = normal(vocab_size, C, 0.02))
    if (openwebtext_has_positions(cfg$attention)) {
      out$wpe <- normal(cfg$block_size, C, 0.02)
    } else {
      # Advance the paired RNG stream without keeping a position table. This
      # preserves all shared projections for the same seed and context length.
      invisible(stats::rnorm(cfg$block_size * C))
    }
    out$blocks <- lapply(seq_len(L), function(l) list(
      c_attn = normal(H * (2 * Dk + Dv), C, 0.02), c_proj = normal(C, H * Dv, 0.02 / sqrt(2 * L)),
      c_fc = normal(4 * C, C, 0.02), mlp_proj = normal(C, 4 * C, 0.02 / sqrt(2 * L))))
    out
  })
  p <- list(transformer.wte.weight = base$wte)
  if (!is.null(base$wpe)) p$transformer.wpe.weight <- base$wpe
  for (l in seq_len(L)) {
    pre <- sprintf("transformer.h.%d.", l - 1L)
    blk <- base$blocks[[l]]
    p[[paste0(pre, "ln_1.weight")]] <- rep(1, C)
    p[[paste0(pre, "ln_1.bias")]] <- rep(0, C)
    p[[paste0(pre, "attn.c_attn.weight")]] <- blk$c_attn
    p[[paste0(pre, "attn.c_attn.bias")]] <- rep(0, nrow(blk$c_attn))
    if (openwebtext_uses_rope(cfg$attention) && isTRUE(cfg$rope_train_scale))
      p[[paste0(pre, "attn.rope_log_scale")]] <- numeric(H)
    p[[paste0(pre, "attn.c_proj.weight")]] <- blk$c_proj
    p[[paste0(pre, "attn.c_proj.bias")]] <- rep(0, C)
    p[[paste0(pre, "ln_2.weight")]] <- rep(1, C)
    p[[paste0(pre, "ln_2.bias")]] <- rep(0, C)
    p[[paste0(pre, "mlp.c_fc.weight")]] <- blk$c_fc
    p[[paste0(pre, "mlp.c_fc.bias")]] <- rep(0, 4 * C)
    p[[paste0(pre, "mlp.c_proj.weight")]] <- blk$mlp_proj
    p[[paste0(pre, "mlp.c_proj.bias")]] <- rep(0, C)
  }
  p$transformer.ln_f.weight <- rep(1, C)
  p$transformer.ln_f.bias <- rep(0, C)
  if (cfg$attention == "softmax_alibi")
    for (l in seq_len(L))
      p[[sprintf("transformer.h.%d.attn.time_kernel_log_beta", l - 1L)]] <- log(time_kernel_initial_beta(cfg$time_kernel, H))
  if (cfg$attention %in% openwebtext_ppgp_methods) {
    pg <- cfg$ppgp
    hyper <- log(ppgp_initial_rates(pg, Dk, H))
    if (openwebtext_ppgp_alibi(cfg$attention)) {
      time_beta <- time_kernel_initial_beta(list(beta_init = pg$time_beta_init), H)
      hyper <- rbind(hyper, log(time_beta))
    }
    hyper <- rbind(hyper, rep(log(pg$nugget_init), H))
    for (l in seq_len(L))
      p[[sprintf("transformer.h.%d.attn.ppgp_log_hyper", l - 1L)]] <- hyper
  }
  openwebtext_parameter_vector(p[intersect(names(p), table$name)], table)
}

# A model is the C++ engine plus its parameter table. parameters: a parameter list
# (for example from final_stage_best.rds); NULL draws the initial weights.
openwebtext_model <- function(cfg, vocab_size, parameters = NULL) {
  if (length(cfg$attention) != 1L || !cfg$attention %in% openwebtext_attentions)
    stop("Unknown attention")
  openwebtext_cpp_load()
  settings <- openwebtext_engine_settings(cfg, vocab_size)
  engine <- .openwebtext_cpp$owt_create(settings)
  # Release worker threads and C++ buffers immediately if initialization fails.
  ready <- FALSE
  on.exit(if (!ready) .openwebtext_cpp$owt_free(engine), add = TRUE)
  table <- .openwebtext_cpp$owt_param_table(engine)
  if (("transformer.wpe.weight" %in% table$name) != openwebtext_has_positions(cfg$attention))
    stop("Position table does not match the attention method. Restart R and rebuild the engine.")
  if (sum(endsWith(table$name, ".attn.rope_log_scale")) != (if (settings$rope_train_scale) cfg$n_layer else 0L))
    stop("RoPE scale parameters do not match the requested model. Restart R and rebuild the engine.")
  theta <- if (is.null(parameters)) openwebtext_initial_parameters(cfg, vocab_size, table) else
    openwebtext_parameter_vector(parameters, table)
  .openwebtext_cpp$owt_set_theta(engine, theta)
  result <- list(engine = engine, table = table, vocab_size = vocab_size,
                 output_backend = if (settings$use_blas) "blas" else "eigen")
  ready <- TRUE
  result
}
openwebtext_get_parameters <- function(model)
  openwebtext_parameter_list(.openwebtext_cpp$owt_get_theta(model$engine), model$table)

# Fixed evaluation windows: the same eval_batches windows at every evaluation, from
# the streams seed + 2 (training split) and seed + 3 (validation split).
openwebtext_eval_set <- function(data, cfg, batches = NULL) {
  batches <- batches %||% cfg$eval_batches
  lapply(c(train = 2L, val = 3L), function(offset) {
    split <- if (offset == 2L) "train" else "val"
    stream <- openwebtext_rng_stream(cfg$seed + offset)
    lapply(seq_len(batches), function(i) data$batch(split, cfg$batch_size, cfg$block_size, stream))
  })
}
openwebtext_evaluate <- function(model, eval_set) {
  losses <- lapply(eval_set, function(batches)
    mean(vapply(batches, function(b) .openwebtext_cpp$owt_loss(model$engine, b$x, b$y), numeric(1))))
  if (any(!is.finite(unlist(losses)))) stop("Non-finite evaluation loss")
  losses
}
# Mean loss over every token of a split: the split is cut into consecutive
# non-overlapping windows of block_size tokens (the last one may be shorter), and
# each token is predicted from the earlier tokens of its window. max_tokens: use only the
# first max_tokens tokens of the split (NULL: all).
openwebtext_full_loss <- function(model, ids, block_size, batch_size, max_tokens = NULL) {
  if (!is.null(max_tokens) && max_tokens < length(ids)) ids <- ids[seq_len(max_tokens)]
  n <- length(ids) - 1L
  full <- n %/% block_size
  total <- 0
  if (full > 0) for (first in seq(1L, full, by = batch_size)) {
    rows <- first:min(full, first + batch_size - 1L)
    index <- outer((rows - 1L) * block_size + 1L, seq_len(block_size) - 1L, "+")
    x <- matrix(ids[index], length(rows), block_size)
    y <- matrix(ids[index + 1L], length(rows), block_size)
    total <- total + .openwebtext_cpp$owt_loss(model$engine, x, y) * length(x)
  }
  rest <- n - full * block_size
  if (rest > 0) {
    index <- full * block_size + seq_len(rest)
    total <- total + .openwebtext_cpp$owt_loss(model$engine, matrix(ids[index], 1L), matrix(ids[index + 1L], 1L)) * rest
  }
  total / n
}

# Validate the complete set of scales before loading or reporting a checkpoint.
openwebtext_rope_scales <- function(parameters, cfg) {
  trained <- openwebtext_uses_rope(cfg$attention) && isTRUE(cfg$rope_train_scale)
  keys <- if (trained) sprintf("transformer.h.%d.attn.rope_log_scale", seq_len(cfg$n_layer) - 1L) else character()
  found <- names(parameters)[endsWith(names(parameters), ".attn.rope_log_scale")]
  if (length(found) != length(keys) || !setequal(found, keys))
    stop("RoPE scale weights and checkpoint settings disagree")
  if (!trained) return(list())
  a <- lapply(keys, function(key) {
    x <- parameters[[key]]
    if (!is.numeric(x) || length(x) != cfg$n_head || any(!is.finite(x)) ||
        any(!is.finite(exp(x))) || any(exp(x) == 0)) stop("Invalid RoPE log scale in ", key)
    as.numeric(x)
  })
  list(rope_log_scale = a, rope_frequency_multiplier = lapply(a, exp))
}

# ALiBi ranges, PPGP kernel parameters and RoPE scales by layer and head.
openwebtext_learned_dynamics <- function(parameters, cfg) {
  L <- cfg$n_layer
  get <- function(l, name) parameters[[sprintf("transformer.h.%d.attn.%s", l - 1L, name)]]
  result <- openwebtext_rope_scales(parameters, cfg)
  if (cfg$attention %in% openwebtext_ppgp_methods) {
    d <- openwebtext_dims(cfg)
    H <- d$H
    # Keep the original isotropic Gaussian field name "gamma" for the
    # coefficient of squared distance (the inverse range in the runner).
    legacy <- cfg$ppgp$kernel == "Gaussian" && !cfg$ppgp$product_kernel
    fields <- if (cfg$ppgp$product_kernel) paste0("beta_", seq_len(d$Dk)) else if (legacy) "gamma" else "beta"
    if (openwebtext_ppgp_alibi(cfg$attention)) fields <- c(fields, if (legacy) "beta" else "time_beta")
    fields <- c(fields, "nugget")
    rows <- length(fields)
    result$ppgp_kernel_hyper <- lapply(seq_len(L), function(l) {
      raw <- get(l, "ppgp_log_hyper")
      if (!is.numeric(raw) || length(raw) != rows * H ||
          !(identical(dim(raw), c(rows, H)) || (H == 1L && is.null(dim(raw)))))
        stop(sprintf("%s layer %d: expected %d x %d kernel hyperparameters, got %d",
                     cfg$attention, l - 1L, rows, H, length(raw)))
      # The one-head parameter is deserialized as a vector.
      v <- exp(matrix(as.numeric(raw), nrow = rows, ncol = H))
      if (any(!is.finite(v)) || any(v <= 0))
        stop(sprintf("Invalid PPGP kernel parameters in layer %d", l - 1L))
      setNames(lapply(seq_len(rows), function(i) as.numeric(v[i, ])), fields)
    })
  }
  if (cfg$attention == "softmax_alibi")
    result$time_kernel_ranges <- lapply(seq_len(L), function(l) as.numeric(exp(-get(l, "time_kernel_log_beta"))))
  result
}
