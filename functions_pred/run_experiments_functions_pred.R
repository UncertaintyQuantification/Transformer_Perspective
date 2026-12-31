#!/usr/bin/env Rscript
# From the unzipped folder: Rscript run_experiments_functions_pred.R
# Choose seeds with --seeds=11,23,41 or the count with --reps=3.
# Edit config.R, or in R: source("run_experiments_functions_pred.R")
# cfg <- experiment_config(); run_experiments_functions_pred(cfg)
source("config.R")
source("R/dimensions.R")
source("R/benchmarks.R")
source("R/design.R")
source("R/gp.R")
source("R/attention.R")
source("R/reuse_tabpfn.R")
source("plot_functions_pred.R")

check_settings <- function(x) {
  attention_grid(x)
  ids <- run_seeds(x)
  positive <- function(z) is.numeric(z) && length(z) == 1L &&
    is.finite(z) && z > 0 && z == floor(z)
  stopifnot(length(x$benchmarks) > 0L,
            all(x$benchmarks %in% c("Branin","DetPep","Park")),
            length(x$sizes) > 0L, is.numeric(x$sizes), all(is.finite(x$sizes)),
            all(x$sizes >= 10 & x$sizes == floor(x$sizes)),
            length(x$layers) > 0L, all(x$layers %in% c(1,2,4)), is.numeric(x$layers),
            positive(x$repetitions), x$repetitions < 1000,
            positive(x$test_size), positive(x$chunk), positive(x$workers),
            positive(x$seed), x$seed < 2e9,
            is.finite(x$noise_variance_ratio), x$noise_variance_ratio >= 0,
            x$validation_fraction > 0, x$validation_fraction < 0.5,
            is.logical(x$save_predictions), length(x$save_predictions)==1L,
            !is.na(x$save_predictions), nzchar(x$results_dir))
  if ("Branin" %in% x$benchmarks &&
      (x$test_size < 4L || sqrt(x$test_size)!=floor(sqrt(x$test_size))))
    stop("For Branin, test_size must be a perfect square of at least four.")
  design <- expand.grid(name=x$benchmarks,rep_id=seq_along(ids),stringsAsFactors=FALSE)
  streams <- design_stream(design$name,design$rep_id,x)
  if (any(diff(sort(streams))<7))
    stop("These seeds give overlapping random streams. Choose different seed values.")
  for (nm in c("sizes","benchmarks","layers"))
    if (anyDuplicated(x[[nm]])) stop("Duplicate entries in ", nm)
  for (nm in c("steps","batch","check_every","muon_min"))
    if (!positive(x$training[[nm]])) stop("Invalid training option ",nm)
  invisible(TRUE)
}

safe_save <- function(x, path) {
  tmp <- tempfile("writing-", dirname(path))
  on.exit(unlink(tmp), add=TRUE)
  saveRDS(x, tmp, version = 3L)
  if (!file.rename(tmp, path)) stop("Could not commit ", path)
}

run_group <- function(name, rep_id, n, cfg, dest) {
  data <- make_design(name, rep_id, n, cfg)
  models <- rbind(data.frame(dk=NA_integer_,dv=1L,heads=NA_integer_,layers=NA_integer_),
                  attention_grid(cfg))
  rows <- vector("list",nrow(models))
  for (i in seq_len(nrow(models))) {
    d <- models$dk[i]
    v <- models$dv[i]
    h <- models$heads[i]
    l <- models$layers[i]
    gp <- is.na(d)
    label <- if (gp) "PPGP" else softmax_id(d,v,h,l)
    id <- sprintf("%s_r%03d_n%d_%s",name,rep_id,n,label)
    path <- file.path(dest,"fits",paste0(id,".rds"))
    if (file.exists(path)) {
      saved <- readRDS(path)
      if (!identical(saved$id,id) || !is.finite(saved$metrics$nrmse) ||
          !isTRUE(saved$metrics$run_seed==data$run_seed) ||
          !isTRUE(saved$metrics$design_seed==data$stream+1L))
        stop("Invalid saved fit: ",path)
      rows[[i]] <- saved$metrics
      next
    }
    # Deliberately share query/key seeds across value widths.
    seed <- as.integer((as.double(data$stream) + if (gp) 5 else 1000 * h + 100 * d + l) %% 2147483647)
    set.seed(seed)
    if (gp) {
      fit <- fit_gp(data$X, data$y, data$Xtest, cfg$chunk)
      status <- grep("Convergence:",fit$log,value=TRUE,fixed=TRUE)
      n_starts <- length(status)
      n_positive <- if (length(status)) sum(grepl("TRUE",status,fixed=TRUE)) else NA_integer_
    } else {
      fit <- fit_softmax(data$X, data$y, data$Xtest, data$validation,
                         d, l, cfg$training, seed, data$stream + 7L, cfg$chunk, dv=v, heads=h)
    }
    score <- score_predictions(fit$pred, data$signal, data$y)
    row <- data.frame(benchmark=name,n=n,rep_id=rep_id,run_seed=data$run_seed,
       method=if (gp) "PPGP" else "Softmax",dk=d,heads=h,layers=l,dv=v,
       rmse=unname(score["rmse"]),nrmse=unname(score["nrmse"]),mae=unname(score["mae"]),
       train_sec=fit$train_sec,predict_sec=fit$predict_sec,
       n_test=length(data$signal),noise_variance_ratio=cfg$noise_variance_ratio,
       design_seed=data$stream+1L,test_seed=data$test_seed,
       test_design=data$test_design,model_seed=seed,
       n_val=if (gp) 0L else sum(data$validation),
       steps_run=if (gp) NA_integer_ else fit$model$steps_run,
       best_step=if (gp) NA_integer_ else fit$model$best_step,
       val_rmse=if (gp) NA_real_ else fit$model$best_val_rmse,
       muon_matrices=if (gp) NA_integer_ else fit$n_muon,
       nugget=if (gp) fit$nugget else NA_real_,
       gp_starts=if (gp) n_starts else NA_integer_,
       gp_positive_flags=if (gp) n_positive else NA_integer_)
    if (!cfg$save_predictions && !(name=="Branin" && rep_id==1L)) fit$pred <- NULL
    safe_save(list(id=id, metrics=row, fit=fit),path)
    rows[[i]] <- row
  }
  message(sprintf("Complete: %-6s  n=%d  repetition %d/%d", name, n, rep_id, cfg$repetitions))
  do.call(rbind,rows)
}

# Every method is controlled here. The Python-backed evaluator is isolated
# in a fresh process to avoid mixing its OpenMP runtime with forked R workers.
finish_experiment <- function(dest,include_tabpfn=TRUE,make_plots=TRUE) {
  dest <- normalizePath(dest,mustWork=TRUE)
  if (include_tabpfn) {
    reuse_tabpfn(dest)
    status <- system2(file.path(R.home("bin"),"Rscript"),
                      c("--vanilla","R/add_tabpfn.R",shQuote(dest)))
    if (status!=0L)
      stop("Completed fits are safe. Check the error above and resume with Rscript resume_comparison.R ",shQuote(dest))
    unlink(file.path(dest,"pending_tabpfn"))
  }
  if (make_plots) plot_results(dest)
  invisible(read.csv(file.path(dest,"metrics.csv"),stringsAsFactors=FALSE))
}

run_experiments_functions_pred <- function(cfg=experiment_config(),include_tabpfn=TRUE,
                                           make_plots=TRUE) {
  # Setting cfg$seeds directly also determines the run count.
  cfg$seeds <- run_seeds(cfg)
  cfg$repetitions <- length(cfg$seeds)
  check_settings(cfg)
  message("Experiment seeds: ",paste(run_seeds(cfg),collapse=", "))
  required <- c("Rcpp","RcppEigen","RobustGaSP")
  present <- vapply(required,requireNamespace,logical(1),quietly=TRUE)
  if (!all(present)) stop("Missing packages: ",paste(required[!present],collapse=", "),
                          ". Run Rscript install_packages.R first.")
  suppressPackageStartupMessages(library(RobustGaSP))
  RNGkind("Mersenne-Twister","Inversion","Rejection")
  if (!dir.exists(cfg$results_dir) && !dir.create(cfg$results_dir,recursive=TRUE))
    stop("Cannot create results directory.")
  dest <- normalizePath(cfg$results_dir, mustWork=TRUE)
  dir.create(file.path(dest,"fits"), showWarnings=FALSE)
  info <- file.path(dest,"settings.rds")
  files <- c("run_experiments_functions_pred.R","R/design.R","R/dimensions.R","R/attention.R",
             "R/benchmarks.R","R/gp.R","src/attention.cpp","R/tabpfn.R","R/add_tabpfn.R")
  signature <- list(config=cfg[setdiff(names(cfg),c("results_dir","workers"))],
                    code=tools::md5sum(files),R=R.version.string,
                    packages=vapply(c(required,"nloptr"),function(x) as.character(packageVersion(x)), ""))
  if (file.exists(info)) {
    if (!identical(readRDS(info), signature))
      stop("These settings, dependencies or model files differ from the saved run. Use a new --out= directory.")
    message("Resuming saved fits in ", dest)
  } else {
    if (length(list.files(file.path(dest,"fits"))) || file.exists(file.path(dest,"metrics.csv")))
      stop("Output folder already contains results without matching settings. Choose another folder.")
    safe_save(signature,info)
    dput(cfg,file=file.path(dest,"config_used.R"))
    writeLines(capture.output(sessionInfo()),file.path(dest,"sessionInfo.txt"))
  }
  jobs <- expand.grid(benchmark=cfg$benchmarks,rep_id=seq_len(cfg$repetitions),
                      n=rev(sort(cfg$sizes)),stringsAsFactors=FALSE)
  expected <- nrow(jobs)*(1L+nrow(attention_grid(cfg)))
  message(sprintf("%d fits in %d matched comparisons. Compiling/loading C++...",expected,nrow(jobs)))
  compile_attention()
  worker <- function(i) {
    z <- jobs[i,]
    tryCatch(run_group(z$benchmark,z$rep_id,z$n,cfg,dest),
        error=function(e) list(problem=sprintf("%s rep %d n=%d: %s",
                                  z$benchmark,z$rep_id,z$n,conditionMessage(e))))
  }
  workers <- min(nrow(jobs),as.integer(cfg$workers))
  if (workers>1L && (.Platform$OS.type=="windows" || interactive())) {
    message("Using one worker in this R session. Parallel mode is available from a Unix terminal.")
    workers <- 1L
  }
  ids <- seq_len(nrow(jobs))
  rows <- if (workers>1L)
    parallel::mclapply(ids,worker,mc.cores=workers,mc.set.seed=FALSE,mc.preschedule=FALSE)
  else lapply(ids,worker)
  bad <- !vapply(rows,is.data.frame,logical(1))
  if (any(bad)) {
    why <- vapply(rows[bad],function(e)
      if (is.list(e) && length(e$problem)) e$problem else "Worker stopped unexpectedly.", "")
    stop(paste(c("Incomplete experiment. Completed fits are saved. Re-run to resume.",why),collapse="\n"))
  }
  tab <- do.call(rbind,rows)
  stopifnot(nrow(tab)==expected,all(is.finite(tab$nrmse)))
  tab <- tab[order(match(tab$benchmark,cfg$benchmarks),tab$n,tab$rep_id,tab$method,tab$dk,tab$dv,tab$heads,tab$layers),]
  row.names(tab) <- NULL
  if (include_tabpfn) writeLines("Waiting for all methods",file.path(dest,"pending_tabpfn"))
  else unlink(file.path(dest,"pending_tabpfn"))
  write.csv(tab, file.path(dest,"metrics.csv"),row.names=FALSE)
  flagged <- with(tab,method=="PPGP" & (is.na(gp_positive_flags) | gp_positive_flags==0))
  if (any(flagged)) message(sum(flagged)," GP fits had no positive optimizer flag. Inspect fits/*PPGP.rds logs.")
  message("Wrote ",nrow(tab)," fits to ",file.path(dest,"metrics.csv"))
  finish_experiment(dest,include_tabpfn,make_plots)
}

# Resuming a complete set of native fits needs no C++ compiler, even on
# a different machine. Missing native fits go back through the main runner.
resume_experiment <- function(folder,make_plots=TRUE) {
  folder <- normalizePath(folder,mustWork=TRUE)
  info <- readRDS(file.path(folder,"settings.rds"))
  cfg <- info$config
  cfg$results_dir <- folder
  cfg$workers <- 1L
  check_settings(cfg)
  if (!file.exists(file.path(folder,"metrics.csv")))
    return(run_experiments_functions_pred(cfg,make_plots=make_plots))
  if (!identical(info$code,tools::md5sum(names(info$code))))
    stop("This results folder belongs to different model code. Use a new output directory.")
  finish_experiment(folder,include_tabpfn=TRUE,make_plots=make_plots)
}

cli_config <- function(args) {
  x <- experiment_config()
  if ("--quick" %in% args) {
    x$repetitions <- 1L
    x["seeds"] <- list(NULL)
    x$test_size <- 484L
    x$training$steps <- 80L
    x$training$check_every <- 10L
    x$results_dir <- "results_quick"
  }
  if ("--smoke" %in% args) {
    x$benchmarks <- "Branin"; x$sizes <- 100L; x$test_size <- 100L
    x$training$steps <- 20L; x$training$check_every <- 5L
    x$repetitions <- 1L; x$results_dir <- "results_smoke"
    x["seeds"] <- list(NULL)
  }
  parse_widths <- function(value) {
    if (!grepl("^[0-9]+(,[0-9]+)*$",value)) stop("Supply positive integers separated by commas.")
    as.numeric(strsplit(value,",",fixed=TRUE)[[1L]])
  }
  if (sum(grepl("^--(seeds|reps)=",args))>1L)
    stop("Use either --seeds=11,23,41 or --reps=3, once.")
  for (arg in args) {
    if (arg %in% c("--quick","--smoke")) next
    if (startsWith(arg,"--out=")) x$results_dir <- substring(arg,7L)
    else if (startsWith(arg,"--heads=")) x$heads <- parse_widths(substring(arg,9L))
    else if (startsWith(arg,"--layers=")) x$layers <- parse_widths(substring(arg,10L))
    else if (startsWith(arg,"--dk=")) x$dk <- parse_widths(substring(arg,6L))
    else if (startsWith(arg,"--dv=")) {
      val <- substring(arg,6L)
      x["dv"] <- list(if (val=="dk") NULL else parse_widths(val))
    }
    else if (startsWith(arg,"--workers=")) x$workers <- as.integer(substring(arg,11L))
    else if (startsWith(arg,"--reps=")) {
      val <- substring(arg,8L)
      if (!grepl("^[0-9]+$",val)) stop("Expected an integer for --reps.")
      x["seeds"] <- list(NULL)
      x$repetitions <- as.numeric(val)
      x$repetitions <- length(run_seeds(x))
    }
    else if (startsWith(arg,"--seeds=")) {
      val <- substring(arg,9L)
      if (!grepl("^[0-9]+(,[0-9]+)*$",val)) stop("Supply comma-separated integer seeds.")
      x$seeds <- as.numeric(strsplit(val,",",fixed=TRUE)[[1L]])
      x$seeds <- run_seeds(x)
      x$repetitions <- length(x$seeds)
    }
    else if (startsWith(arg,"--steps=")) x$training$steps <- as.integer(substring(arg,9L))
    else stop("Unknown option: ", arg)
  }
  x
}
if (sys.nframe()==0L) {
  args <- commandArgs(TRUE)
  run_experiments_functions_pred(cli_config(setdiff(args,c("--baseline-only","--no-plot"))),
                                include_tabpfn=!"--baseline-only" %in% args,
                                make_plots=!"--no-plot" %in% args)
}
