# Evaluate or sample a final_stage_best.rds written by run_experiment_openwebtext.R.
# After source("R/run_evaluate_openwebtext.R"):
#   p <- "results_openwebtext/openwebtext/T256/ppgp_muon_baseline_seed1_Gaussian_product/final_stage_best.rds"
#   evaluate_openwebtext_checkpoint(p)                       # fixed windows of the run
#   evaluate_openwebtext_checkpoint(p, splits = c("val", "test"), full = TRUE)  # every token of each split
#   generate_openwebtext_checkpoint(p, prompt = "The company said that", max_new_tokens = 60)
#   learned_dynamics_openwebtext_checkpoint(p)  # RoPE scales and PPGP kernel parameters
.eval_openwebtext_path <- local({
  x <- Filter(Negate(is.null), lapply(sys.frames(), function(f) f$ofile))
  if (length(x)) tail(x, 1)[[1]] else gsub("~+~", " ", sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[1]), fixed = TRUE)
})
source(file.path(dirname(normalizePath(.eval_openwebtext_path)), "init_openwebtext.R"), local = TRUE, encoding = "UTF-8")

openwebtext_read_checkpoint <- function(path) {
  ckpt <- readRDS(path)
  if (!identical(ckpt$implementation, "R-OPENWEBTEXT-CPP"))
    stop("Use a final_stage_best.rds written by run_experiment_openwebtext.R")
  method <- ckpt$training_config$attention
  if (length(method) != 1L || !method %in% openwebtext_attentions ||
      !(ckpt$schema_version %||% 1L) %in% 1:5 ||
      (identical(method, "ppgp") && (ckpt$schema_version %||% 1L) == 1L))
    stop("Unsupported checkpoint. Use the original code for this model.")
  if (method %in% openwebtext_ppgp_methods) {
    pg <- ckpt$training_config$ppgp
    model <- ckpt$model_config
    # Before schema 5 all three PPGP methods used the isotropic Gaussian.
    if ((ckpt$schema_version %||% 1L) < 5L) {
      if (!is.null(pg$kernel) || !is.null(pg$product_kernel) ||
          !is.null(model$kernel) || !is.null(model$product_kernel))
        stop("Unexpected kernel settings in a legacy PPGP checkpoint")
      pg$kernel <- "Gaussian"
      pg$product_kernel <- FALSE
      ckpt$training_config$ppgp <- pg
    } else if (!identical(pg$kernel, model$kernel) || !identical(pg$product_kernel, model$product_kernel))
      stop("PPGP checkpoint kernel settings disagree")
    d <- openwebtext_dims(ckpt$training_config)
    if (d$H != model$n_head || d$Dk != model$d_k ||
        (!is.null(model$d_v) && d$Dv != model$d_v) || ckpt$training_config$n_layer != model$n_layer)
      stop("PPGP checkpoint dimensions disagree")
    ppgp_validate(pg, d$Dk, d$H)
  }
  if (openwebtext_uses_rope(method)) {
    base <- ckpt$training_config$rope_base
    if (!finite_number(base) || base <= 1 || !identical(base, ckpt$model_config$rope_base))
      stop("RoPE checkpoint has a missing or inconsistent rope_base")
    # Checkpoints produced before per-head scaling used fixed RoPE.
    train <- ckpt$training_config$rope_train_scale %||% FALSE
    if (!flag(train) || !identical(train, ckpt$model_config$rope_train_scale %||% FALSE) ||
        (train && !positive_number(ckpt$training_config$rope_scale_lr)) ||
        (identical(ckpt$schema_version, 4L) && !train))
      stop("RoPE checkpoint has missing or inconsistent scale settings")
    ckpt$training_config$rope_train_scale <- train
  }
  openwebtext_learned_dynamics(ckpt$parameters, ckpt$training_config)
  expected <- openwebtext_has_positions(method)
  declared <- ckpt$model_config$absolute_position_embedding
  if ((!is.null(ckpt$model_config$attention) && !identical(ckpt$model_config$attention, method)) ||
      (!is.null(declared) && !identical(declared, expected)) ||
      (("transformer.wpe.weight" %in% names(ckpt$parameters)) != expected))
    stop("Checkpoint attention and absolute position weights disagree. Use the original method and checkpoint.")
  ckpt
}
openwebtext_load_checkpoint <- function(path, threads = NULL) {
  ckpt <- openwebtext_read_checkpoint(path)
  cfg <- ckpt$training_config
  if (!is.null(threads)) cfg$threads <- as.integer(threads)
  model <- openwebtext_model(cfg, ckpt$model_config$vocab_size, parameters = ckpt$parameters)
  list(model = model, checkpoint = ckpt, cfg = cfg)
}
openwebtext_checkpoint_data <- function(loaded, data_root = NULL) {
  cfg <- loaded$cfg
  data <- OpenWebTextData(data_root %||% cfg$data_root, prepare = FALSE)
  if (!identical(unname(data$sha256), unname(loaded$checkpoint$data_sha256)))
    stop("The prepared data differ from the data of the checkpoint")
  data
}
# full = FALSE: mean loss on the run's fixed train/validation windows (batches windows of
# each split; NULL uses the run's eval_batches). full = TRUE: mean loss over every token
# of each split in `splits`, in consecutive windows of block_size tokens.
evaluate_openwebtext_checkpoint <- function(path, splits = c("train", "val"), full = FALSE, batches = NULL,
                                            data_root = NULL, threads = NULL) {
  loaded <- openwebtext_load_checkpoint(path, threads)
  on.exit(.openwebtext_cpp$owt_free(loaded$model$engine), add = TRUE)
  data <- openwebtext_checkpoint_data(loaded, data_root)
  losses <- if (full) {
    lapply(setNames(splits, splits), function(split)
      openwebtext_full_loss(loaded$model, data[[split]], loaded$cfg$block_size, loaded$cfg$batch_size,
                            loaded$cfg$full_eval_max_tokens))
  } else openwebtext_evaluate(loaded$model, openwebtext_eval_set(data, loaded$cfg, batches))[intersect(splits, c("train", "val"))]
  for (split in names(losses))
    cat(sprintf("%s | selected step %d | %s %s: loss %.4f, perplexity %.1f\n", basename(dirname(path)),
                loaded$checkpoint$selected_step, if (full) "full" else "fixed-window", split, losses[[split]],
                exp(losses[[split]])))
  invisible(losses)
}
# Sampling with temperature and optional top-k. The prompt is encoded with the GPT-2 BPE
# (an empty prompt starts after the end-of-text token) and the context is cut to the last
# block_size tokens. The text is decoded from the GPT-2 byte strings of the tokens.
generate_openwebtext_checkpoint <- function(path, prompt = "The", max_new_tokens = 60L, temperature = 0.8,
                                            top_k = NULL, seed = 1L, data_root = NULL) {
  if (temperature <= 0 || max_new_tokens < 0) stop("Invalid generation settings")
  loaded <- openwebtext_load_checkpoint(path, threads = 1L)
  on.exit(.openwebtext_cpp$owt_free(loaded$model$engine), add = TRUE)
  tokenizer <- openwebtext_tokenizer(openwebtext_folder(data_root %||% loaded$cfg$data_root))
  ids <- if (nzchar(prompt)) as.integer(openwebtext_encode(tokenizer, prompt)) + 1L else OPENWEBTEXT_SOURCE$eot + 1L
  block <- loaded$cfg$block_size
  stream <- openwebtext_rng_stream(seed)
  for (i in seq_len(max_new_tokens)) {
    context <- if (length(ids) <= block) ids else tail(ids, block)
    logits <- .openwebtext_cpp$owt_next_logits(loaded$model$engine, context) / temperature
    if (!is.null(top_k)) logits[logits < sort(logits, decreasing = TRUE)[min(as.integer(top_k), length(logits))]] <- -Inf
    p <- exp(logits - max(logits))
    ids <- c(ids, openwebtext_with_rng(stream, sample.int(length(p), 1L, prob = p / sum(p))))
  }
  text <- openwebtext_decode_bytes(tokenizer$bytes, ids - 1L)
  cat(text, "\n")
  invisible(text)
}
# Inspect the RoPE scales, PPGP kernel parameters or ALiBi ranges at the best step.
learned_dynamics_openwebtext_checkpoint <- function(path) {
  ckpt <- openwebtext_read_checkpoint(path)
  learned <- openwebtext_learned_dynamics(ckpt$parameters, ckpt$training_config)
  if (!length(learned)) { cat("No learned dynamics:", ckpt$training_config$attention, "run\n"); return(invisible(learned)) }
  for (l in seq_along(learned$rope_log_scale)) {
    cat(sprintf("Selected step %d | layer %d | RoPE scales\n", ckpt$selected_step, l))
    print(data.frame(head = seq_along(learned$rope_log_scale[[l]]),
                     a_h = learned$rope_log_scale[[l]],
                     frequency_multiplier = learned$rope_frequency_multiplier[[l]]))
  }
  if (!is.null(learned$ppgp_kernel_hyper)) {
    pg <- ckpt$training_config$ppgp
    cat(sprintf("PPGP kernel %s | %s\n", pg$kernel, if (pg$product_kernel) "product" else "isotropic"))
    for (l in seq_along(learned$ppgp_kernel_hyper)) {
      values <- learned$ppgp_kernel_hyper[[l]]
      cat(sprintf("Layer %d %s kernel parameters by head\n", l, ckpt$training_config$attention))
      print(as.data.frame(values))
    }
  }
  if (!is.null(learned$time_kernel_ranges)) for (l in seq_along(learned$time_kernel_ranges))
    cat(sprintf("Layer %d time-kernel ranges 1/beta (tokens, per head): %s\n", l,
                paste(sprintf("%.2f", learned$time_kernel_ranges[[l]]), collapse = " ")))
  invisible(learned)
}
