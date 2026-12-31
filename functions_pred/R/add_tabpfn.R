#!/usr/bin/env Rscript
# Internal model evaluation for the unified experiment runner.
# The design and the normalization always come from the saved experiment.
source("R/benchmarks.R")
source("R/design.R")
source("R/dimensions.R")
source("R/tabpfn.R")

pfn_save <- function(x, path, csv=FALSE) {
  tmp <- tempfile("writing-",dirname(path))
  on.exit(unlink(tmp),add=TRUE)
  if (csv) write.csv(x,tmp,row.names=FALSE) else saveRDS(x,tmp,version=3L)
  if (!file.rename(tmp,path)) stop("Could not commit ",path)
}

pfn_baselines <- function(dest) {
  settings <- readRDS(file.path(dest,"settings.rds"))
  cfg <- settings$config
  code <- tools::md5sum(c("R/benchmarks.R","R/design.R",
                          intersect("R/dimensions.R",names(settings$code))))
  if (!identical(code,settings$code[names(code)]))
    stop("Benchmark, design or dimension code differs from this run. Use the matching source files.")
  tab <- read.csv(file.path(dest,"metrics.csv"),stringsAsFactors=FALSE)
  fields <- c("benchmark","n","rep_id","run_seed","method","dk","dv","heads","layers","design_seed",
              "test_seed","test_design","n_test","noise_variance_ratio","nrmse")
  if (!all(fields %in% names(tab)) || !all(tab$method %in% c("Softmax","PPGP","TabPFN")))
    stop("Unexpected columns or methods in metrics.csv.")
  grid <- attention_grid(cfg)
  has_pfn <- any(tab$method=="TabPFN")
  # Match the entire grid, not just the total number of rows.
  want <- expand.grid(benchmark=cfg$benchmarks,n=cfg$sizes,rep_id=seq_len(cfg$repetitions),
                      stringsAsFactors=FALSE)
  key <- function(z) paste(z$benchmark,z$n,z$rep_id,sep="_")
  setting <- function(z) softmax_id(z$dk,z$dv,z$heads,z$layers)
  labels <- c("PPGP",setting(grid),if (has_pfn) "TabPFN")
  group <- key(tab)
  soft <- tab$method=="Softmax"
  model <- ifelse(soft,setting(tab),tab$method)
  if (!setequal(group,key(want)) || !setequal(model,labels) ||
      any(table(group,model)!=1L)) stop("Incomplete or duplicated comparisons in metrics.csv.")
  if (!isTRUE(all(tab$dv[!soft]==1L,is.na(tab$dk[!soft]),is.na(tab$heads[!soft]),is.na(tab$layers[!soft]))))
    stop("PPGP and TabPFN must predict one scalar with no attention width or depth.")
  stream <- design_stream(tab$benchmark,tab$rep_id,cfg)
  if (!isTRUE(all(tab$run_seed==run_seeds(cfg)[tab$rep_id],
                  tab$n_test==cfg$test_size,
                  tab$design_seed==stream+1L,
                  tab$test_design==ifelse(tab$benchmark=="Branin","grid","uniform"),
                  ifelse(tab$benchmark=="Branin",is.na(tab$test_seed),tab$test_seed==stream+2L),
                  tab$noise_variance_ratio==cfg$noise_variance_ratio,
                  is.finite(tab$nrmse),tab$nrmse>=0)))
    stop("Designs, seeds, noise or test sizes are inconsistent.")
  tab <- tab[tab$method!="TabPFN",,drop=FALSE]
  tab$context_sec <- NA_real_
  tab$n_estimators <- NA_integer_
  jobs <- tab[tab$method=="PPGP",,drop=FALSE]
  jobs <- jobs[order(-jobs$n,jobs$rep_id,jobs$benchmark),,drop=FALSE]
  list(cfg=cfg,tab=tab,jobs=jobs,has_pfn=has_pfn)
}

pfn_record <- function(base, data, fit) {
  stopifnot(nrow(base)==1L,base$method=="PPGP",base$design_seed==data$stream+1L,
            base$run_seed==data$run_seed,base$test_design==data$test_design,
            isTRUE(all.equal(as.integer(base$test_seed),data$test_seed)),
            base$n==nrow(data$X),
            base$n_test==nrow(data$Xtest),length(fit$pred)==base$n_test,
            identical(fit$versions[["tabpfn"]],"2.0.9"),
            identical(fit$checkpoint_sha256,pfn_sha256),fit$parameters==11081864,
            fit$updates==0L,fit$random_state==0L,fit$n_estimators==8L,
            fit$fit_mode=="fit_preprocessors")
  score <- score_predictions(fit$pred,data$signal,data$y)
  row <- base
  row$method <- "TabPFN"
  row$dk <- row$heads <- row$layers <- NA_integer_
  row$dv <- 1L
  row$rmse <- score[["rmse"]]
  row$nrmse <- score[["nrmse"]]
  row$mae <- score[["mae"]]
  row$train_sec <- fit$train_sec
  row$context_sec <- fit$context_sec
  row$predict_sec <- fit$predict_sec
  row$model_seed <- fit$random_state
  row$n_estimators <- fit$n_estimators
  row$n_val <- 0L
  row$steps_run <- fit$updates
  row$best_step <- row$muon_matrices <- row$gp_starts <- row$gp_positive_flags <- NA_integer_
  row$nugget <- row$val_rmse <- NA_real_
  rownames(row) <- NULL
  row
}

pfn_id <- function(z) sprintf("%s_r%03d_n%d_TabPFN",z$benchmark,z$rep_id,z$n)

pfn_same_metrics <- function(a,b) {
  if (!is.data.frame(a) || !is.data.frame(b) || !setequal(names(a),names(b)))
    return(FALSE)
  # A Branin-only CSV has an entirely missing test_seed column, which
  # read.csv imports as logical. Mixed-benchmark tables use integer NA.
  if (all(is.na(a$test_seed)) && all(is.na(b$test_seed))) {
    a$test_seed <- NA_integer_
    b$test_seed <- NA_integer_
  }
  isTRUE(all.equal(a,b[,names(a),drop=FALSE],tolerance=1e-12,check.attributes=FALSE))
}

# Validate a cached vector against this case without initializing Python.
pfn_cached <- function(path,base,data) {
  obj <- readRDS(path)
  record <- pfn_record(base,data,obj$fit)
  if (!identical(obj$id,pfn_id(base)) || !pfn_same_metrics(obj$metrics,record))
    stop("Stale or corrupted TabPFN record in ",path)
  record
}

# There is one Python interpreter per worker. No fitted Python objects are
# serialized or sent over sockets. Each case is committed before the next fit.
pfn_worker <- function(jobs,cfg,dest,device,threads) {
  RNGkind("Mersenne-Twister","Inversion","Rejection")
  engine <- NULL
  out <- vector("list",nrow(jobs))
  for (i in seq_len(nrow(jobs))) {
    z <- jobs[i,,drop=FALSE]
    id <- pfn_id(z)
    path <- file.path(dest,"fits",paste0(id,".rds"))
    x <- make_design(z$benchmark,z$rep_id,z$n,cfg)
    if (file.exists(path)) {
      record <- pfn_cached(path,z,x)
    } else {
      if (is.null(engine)) engine <- pfn_control(device,threads)
      message("Running ",id," on ",nrow(x$Xtest)," test inputs")
      fit <- fit_tabpfn(x$X,x$y,x$Xtest,engine)
      record <- pfn_record(z,x,fit)
      pfn_save(list(id=id,metrics=record,fit=fit),path)
      invisible(gc())
      invisible(reticulate::import("gc")$collect())
    }
    out[[i]] <- record
  }
  do.call(rbind,out)
}

evaluate_tabpfn <- function(folder="results",device=Sys.getenv("TABPFN_DEVICE","cpu"),
                       threads=as.integer(Sys.getenv("TABPFN_THREADS","2")),
                       workers=as.integer(Sys.getenv("TABPFN_WORKERS","1"))) {
  stopifnot(length(workers)==1L,is.finite(workers),workers>=1L,
            length(threads)==1L,is.finite(threads),threads>=0L,
            device %in% c("cpu","auto","cuda","mps"))
  dest <- normalizePath(folder,mustWork=TRUE)
  base <- pfn_baselines(dest)
  jobs <- base$jobs
  workers <- min(as.integer(workers),nrow(jobs))
  dir.create(file.path(dest,"fits"),showWarnings=FALSE)
  if (workers==1L) {
    pfn <- pfn_worker(jobs,base$cfg,dest,device,threads)
  } else {
    if (device!="cpu") stop("Use one TabPFN worker for auto, CUDA or MPS.")
    cl <- parallel::makePSOCKcluster(workers,outfile="")
    on.exit(parallel::stopCluster(cl),add=TRUE)
    parallel::clusterCall(cl,function(root) {
      setwd(root)
      source("R/add_tabpfn.R")
      NULL
    },getwd())
    groups <- split(jobs,rep(seq_len(workers),length.out=nrow(jobs)))
    pfn <- do.call(rbind,parallel::parLapply(cl,groups,pfn_worker,
                       cfg=base$cfg,dest=dest,device=device,threads=threads))
  }
  tab <- rbind(base$tab,pfn)
  tab <- tab[order(match(tab$benchmark,base$cfg$benchmarks),tab$n,tab$rep_id,
                   tab$method,tab$dk,tab$dv,tab$heads,tab$layers),]
  rownames(tab) <- NULL
  stopifnot(nrow(pfn)==nrow(jobs),all(is.finite(pfn$nrmse)))
  pfn_save(tab,file.path(dest,"metrics.csv"),csv=TRUE)
  message("Saved ",nrow(tab)," matched results including ",nrow(pfn)," TabPFN cases in ",folder)
  invisible(tab)
}

if (sys.nframe()==0L) {
  args <- commandArgs(TRUE)
  if (length(args)>1L) stop("Expected one results directory.")
  evaluate_tabpfn(if (length(args)) args[1L] else "results")
}
