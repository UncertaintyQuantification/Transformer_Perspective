# Rscript tests/check_results.R results
# Audit matched data, replay attention parameters and rescore saved TabPFN means.
# Also accepts a baseline-only run, with or without an interrupted TabPFN stage.
source("run_experiments_functions_pred.R")
source("R/add_tabpfn.R")
args <- commandArgs(trailingOnly=TRUE)
folder <- if (length(args)) args[1L] else "results"
RNGkind("Mersenne-Twister","Inversion","Rejection")
base <- pfn_baselines(folder)
cfg <- base$cfg
tab <- read.csv(file.path(folder,"metrics.csv"),stringsAsFactors=FALSE)
n_models <- 1L+nrow(attention_grid(cfg))+as.integer(base$has_pfn)
expected <- nrow(base$jobs)*n_models
stopifnot(nrow(tab)==expected, all(is.finite(tab$nrmse)),
          !anyDuplicated(tab[c("benchmark","n","rep_id","method","dk","dv","heads","layers")]))
compile_attention()
max_err <- c(Softmax=0,TabPFN=0)
cached <- 0L
for (ix in split(seq_len(nrow(tab)),interaction(tab$benchmark,tab$n,tab$rep_id,drop=TRUE))) {
  sub <- tab[ix,]
  stopifnot(nrow(sub)==n_models,sum(sub$method=="PPGP")==1L,
            sum(sub$method=="TabPFN")==as.integer(base$has_pfn),
            length(unique(sub$design_seed))==1L, length(unique(sub$test_seed))==1L,
            all(sub$n_test==cfg$test_size),all(sub$noise_variance_ratio==cfg$noise_variance_ratio))
  x <- make_design(sub$benchmark[1],sub$rep_id[1],sub$n[1],cfg)
  stopifnot(all(sub$run_seed==x$run_seed),all(sub$design_seed==x$stream+1L))
  if(cfg$noise_variance_ratio==0) stopifnot(identical(x$y,benchmark_eval(sub$benchmark[1],x$X)))
  gp <- sub[sub$method=="PPGP",,drop=FALSE]
  # During a resumed run metrics.csv remains baseline-only until all PFN cases
  # are complete. Validate any saved PFN predictions separately from the scores.
  if (!base$has_pfn) {
    path <- file.path(folder,"fits",paste0(pfn_id(gp),".rds"))
    if (file.exists(path)) {
      pfn_cached(path,gp,x)
      cached <- cached+1L
    }
  }
  for (i in ix) {
    row <- tab[i,]
    label <- if (row$method=="Softmax")
      softmax_id(row$dk,row$dv,row$heads,row$layers) else row$method
    id <- sprintf("%s_r%03d_n%d_%s",row$benchmark,row$rep_id,row$n,label)
    saved <- readRDS(file.path(folder,"fits",paste0(id,".rds")))
    stopifnot(identical(saved$id,id),abs(saved$metrics$nrmse-row$nrmse)<1e-10,
              saved$metrics$run_seed==row$run_seed,saved$metrics$model_seed==row$model_seed,saved$metrics$dv==row$dv,
              saved$metrics$design_seed==row$design_seed,identical(as.integer(saved$metrics$test_seed),as.integer(row$test_seed)))
    if (row$benchmark=="Branin" && row$rep_id==1L) {
      stopifnot(length(saved$fit$pred)==nrow(x$Xtest),
                abs(sqrt(mean((saved$fit$pred-x$signal)^2))-row$rmse)<1e-9)
    }
    if (row$method=="PPGP") {
      stopifnot(length(saved$fit$log)>0,saved$fit$nugget>=0,all(saved$fit$beta>0))
      next
    }
    if (row$method=="TabPFN") {
      record <- pfn_record(gp,x,saved$fit)
      rownames(row) <- NULL
      stopifnot(pfn_same_metrics(record,row),pfn_same_metrics(record,saved$metrics),
                row$steps_run==0L,row$n_estimators==8L)
      pred <- saved$fit$pred
    } else {
      m <- saved$fit$model
      valid_layer <- function(p) {
        ncol(p$W)==row$dk*row$heads && ncol(p$aux)==row$heads &&
          all(c("u","b","w","out_bias") %in% names(p)) &&
          all(dim(p$u)==c(row$dv-1L,row$heads)) && identical(dim(p$b),dim(p$u)) &&
          length(p$w)==row$dv*row$heads && length(p$out_bias)==1L &&
          all(is.finite(unlist(p)))
      }
      stopifnot(saved$metrics$heads==row$heads, m$heads==row$heads,
                m$dk==row$dk, m$dv==row$dv,
                saved$metrics$dk==row$dk,saved$metrics$layers==row$layers,
                length(m$params)==row$layers,all(vapply(m$params,valid_layer,logical(1))),
                m$best_val_rmse==min(m$validation_rmse),m$best_step==row$best_step)
      pred <- fp_predict(2*x$X-1,x$y,2*x$Xtest-1,m$params,173L)
    }
    # Calculate directly from residuals, independently of score_predictions().
    residual <- pred-x$signal
    metrics <- c(sqrt(mean(residual^2)),sqrt(sum(residual^2)/sum((x$signal-mean(x$y))^2)),
                 mean(abs(residual)))
    stopifnot(max(abs(metrics-c(row$rmse,row$nrmse,row$mae)))<1e-9)
    max_err[row$method] <- max(max_err[row$method],abs(metrics[2]-row$nrmse))
  }
}
message(sprintf("Checked %d fits. Largest Softmax NRMSE difference %.3g.",nrow(tab),max_err[1]))
if (base$has_pfn) {
  message(sprintf("Largest TabPFN NRMSE difference %.3g.",max_err[2]))
} else {
  message(sprintf("Baseline-only metrics. Verified %d cached TabPFN cases separately.",cached))
}
