compile_attention <- function(root = ".") {
  # Compiling once before any forks avoids multiple loads and compiler races.
  cache <- Sys.getenv("FP_RCPP_CACHE", unset = tempdir())
  dir.create(cache, recursive = TRUE, showWarnings = FALSE)
  Rcpp::sourceCpp(file.path(root, "src", "attention.cpp"),
                  cacheDir = normalizePath(cache, mustWork = TRUE),
                  env = environment(compile_attention), rebuild = FALSE,
                  showOutput = FALSE, verbose = FALSE)
  invisible(NULL)
}

init_attention <- function(p, dk, layers, n_context, seed, dv=dk, heads=1L) {
  for (d in list(p,dk,dv,layers,heads))
    stopifnot(is.numeric(d),length(d)==1L,is.finite(d),d>=1L,d==floor(d))
  stopifnot(layers<=16L,as.double(heads)*max(dk,dv)<=.Machine$integer.max)
  set.seed(seed)
  width <- heads*dk
  gain0 <- log(min(150, max(4, 1.5 * n_context^(2 / p))))
  pars <- lapply(seq_len(layers), function(l) {
    nin <- if (l == 1L) p else width
    W <- matrix(rnorm(nin * width, sd = (if (l == 1L) 0.8 else 0.35) / sqrt(nin)),
                nin, width)
    bias <- if (l == 1L) rnorm(width, sd = 0.55) else numeric(width)
    aux <- rbind(matrix(bias, dk, heads), rep(gain0, heads))
    if (l > 1L) aux <- rbind(aux, rep(0.20, heads))
    list(W = W, aux = aux)
  })
  # Initialize query/key layers before the value encoders to preserve their
  # draws across D_V. Start at the mean of the heads' raw-response estimates.
  lapply(pars, function(layer) {
    layer$u <- matrix(rnorm((dv-1L)*heads), dv-1L, heads)
    layer$b <- matrix(rnorm((dv-1L)*heads, sd=0.5), dv-1L, heads)
    layer$w <- rep(c(1/heads, numeric(dv-1L)), heads)
    layer$out_bias <- 0
    layer
  })
}

fit_softmax <- function(X, y, Xtest, validation, dk, layers, training,
                        seed, split_seed, chunk = 256L, dv=dk, heads=1L) {
  stopifnot(is.matrix(X), is.matrix(Xtest), ncol(X) == ncol(Xtest),
            is.numeric(y), length(y) == nrow(X), length(validation) == nrow(X),
            all(validation %in% 0:1), sum(validation) > 0L, sum(!validation) >= 3L)
  time0 <- proc.time()[["elapsed"]]
  X <- 2 * X - 1
  storage.mode(X) <- "double"
  y <- as.numeric(y)
  params <- init_attention(ncol(X), dk, layers, sum(!validation), seed, dv=dv, heads=heads)
  fit <- fp_fit(X, y, as.integer(validation), params, training, as.integer(split_seed))
  fit$heads <- as.integer(heads)
  fit$dk <- as.integer(dk)
  fit$dv <- as.integer(dv)
  train_sec <- proc.time()[["elapsed"]] - time0
  time0 <- proc.time()[["elapsed"]]
  # Validation rows can now be observed context, after parameter selection.
  # Xtest has no access to its response at any point.
  prediction <- fp_predict(X, y, 2 * Xtest - 1, fit$params, as.integer(chunk))
  predict_sec <- proc.time()[["elapsed"]] - time0
  list(pred = as.numeric(prediction), train_sec = train_sec,
       predict_sec = predict_sec, model = fit,
       n_muon = sum(vapply(params, function(m) length(m$W) >= training$muon_min, logical(1))))
}
