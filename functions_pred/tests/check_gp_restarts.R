# Optional sensitivity check. It does not alter the primary models or results.
# From the project directory: Rscript tests/check_gp_restarts.R results
source("run_experiments_functions_pred.R")
suppressPackageStartupMessages(library(RobustGaSP))
args <- commandArgs(trailingOnly=TRUE)
folder <- if (length(args)) args[1L] else "results"
cfg <- readRDS(file.path(folder,"settings.rds"))$config
tab <- read.csv(file.path(folder,"metrics.csv"))
jobs <- subset(tab,method=="PPGP" & (is.na(gp_positive_flags) | gp_positive_flags==0))
outdir <- file.path(folder, "gp_checks")
dir.create(outdir,showWarnings=FALSE)
check_one <- function(k) {
  m <- jobs[k,]
  dat <- make_design(m$benchmark,m$rep_id,m$n,cfg)
  p <- ncol(dat$X)
  key <- sprintf("%s_r%03d_n%d_PPGP.rds",m$benchmark,m$rep_id,m$n)
  obj <- readRDS(file.path(folder,"fits",key))
  # RobustGaSP takes initial log inverse ranges followed by log nugget.
  base <- log(c(obj$fit$beta,max(obj$fit$nugget,1e-18)))
  starts <- rbind(base+c(rep(0.15,p),1), base+c(seq(0.55,0.15,length.out=p),2))
  details <- capture.output(mod <- RobustGaSP::rgasp(
      design=dat$X,response=matrix(dat$y,ncol=1L),zero.mean="Yes",nugget.est=TRUE,
      kernel_type="matern_5_2",isotropic=FALSE,method="post_mode",
      initial_values=starts,num_initial_values=2L,max_eval=110L))
  pred <- numeric(length(dat$signal))
  for (a in seq.int(1L,length(pred),by=cfg$chunk)) {
    ix <- seq.int(a,min(a+cfg$chunk-1L,length(pred)))
    pred[ix] <- predict(mod,testing_input=dat$Xtest[ix,,drop=FALSE],interval_data=FALSE)$mean
  }
  after <- score_predictions(pred,dat$signal,dat$y)[["nrmse"]]
  writeLines(c("Original starts",obj$fit$log,"Additional starts",details),
             file.path(outdir,paste0(key,".txt")))
  data.frame(benchmark=m$benchmark,n=m$n,rep_id=m$rep_id,original_nrmse=m$nrmse,
      restart_nrmse=after,relative_change=after/m$nrmse-1,restart_nugget=mod@nugget,
      restart_positive_flags=sum(grepl("Convergence: +TRUE",details)))
}
if (nrow(jobs)>0L) {
  nworkers <- if (length(args)>1L && .Platform$OS.type=="unix") as.integer(args[2]) else 1L
  rows <- if(nworkers>1L) parallel::mclapply(seq_len(nrow(jobs)),check_one,
    mc.cores=nworkers,mc.preschedule=FALSE,mc.set.seed=FALSE) else lapply(seq_len(nrow(jobs)),check_one)
  stopifnot(all(vapply(rows,is.data.frame,logical(1))))
  result <- do.call(rbind,rows)
  write.csv(result,file.path(outdir,"restarts.csv"),row.names=FALSE)
  message(sprintf("Checked %d fits. Largest absolute relative NRMSE change = %.4f%%.",nrow(jobs),
                  100*max(abs(result$relative_change))))
} else message("All GP fits reported at least one positive optimizer flag.")
