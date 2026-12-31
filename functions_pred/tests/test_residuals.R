# Run after the default experiment with Rscript tests/test_residuals.R results
source("plot_functions_pred.R")
args <- commandArgs(TRUE)
dest <- if (length(args)) args[[1]] else "results"
out <- tempfile("check-figures-")
dir.create(out)
cfg <- readRDS(file.path(dest,"settings.rds"))$config
sizes <- c(100L,200L,400L)
# Test the same path called by the main experiment and resume scripts.
summary_metrics <- plot_results(dest,output_dir=out)
expected_ids <- c("PPGP","D04_V04_H02_L2","D04_V04_H02_L4",
                  "TabPFN","D04_V04_H04_L2","D04_V04_H04_L4")
ids <- .series_id(summary_metrics)
stopifnot(setequal(ids,expected_ids),
          all(summary_metrics$n_reps==cfg$repetitions),
          all(table(summary_metrics$benchmark,summary_metrics$n,ids)==1L))
files <- list.files(out,pattern="^Branin_residuals_")
expected <- as.vector(outer(sprintf("Branin_residuals_r001_n%d",sizes),
                            c(".pdf",".png",".csv"),paste0))
stopifnot(setequal(files,expected),all(file.size(file.path(out,files))>0))
for (n in sizes) {
  a <- branin_residual_data(dest,n,rep_id=1L)
  x <- make_design("Branin",1L,n,cfg)
  f <- read.csv(file.path(out,sprintf("Branin_residuals_r001_n%d.csv",n)),
                check.names=FALSE)
  stopifnot(identical(dim(a$residual),c(2500L,6L)),
            identical(colnames(a$residual),expected_ids),
            length(unique(a$grid$x1))==50L,length(unique(a$grid$x2))==50L,
            !anyDuplicated(a$grid[c("x1","x2")]),identical(a$grid$truth,x$signal),
            all(abs(sqrt(colMeans(a$residual^2))-a$metrics$rmse)<1e-10),
            identical(names(f)[-(1:3)],colnames(a$residual)),
            all(abs(as.matrix(f[-(1:3)])-a$residual)<1e-10))
  if (n==sizes[1]) grid <- a$grid
  stopifnot(identical(a$grid,grid))
  denom <- sum((x$signal-mean(x$y))^2)
  for (j in seq_len(ncol(a$residual))) {
    path <- sprintf("Branin_r001_n%d_%s.rds",n,colnames(a$residual)[j])
    pred <- readRDS(file.path(dest,"fits",path))$fit$pred
    nrmse <- sqrt(sum((pred-x$signal)^2)/denom)
    stopifnot(max(abs(pred-(a$grid$truth+a$residual[,j])))<1e-10,
              abs(nrmse-a$metrics$nrmse[j])<1e-10)
  }
}
# A custom choice can still be a single size or a vector.
one <- plot_branin_residuals(dest,n=400L,output_dir=file.path(out,"one"))
pair <- plot_branin_residuals(dest,n=c(100L,400L),output_dir=file.path(out,"pair"))
stopifnot(identical(names(pair),c("100","400")),identical(one,pair[["400"]]),
          identical(one,a),
          inherits(try(plot_branin_residuals(dest,n=300L,output_dir=out),
                       silent=TRUE),"try-error"))
RNGkind("L'Ecuyer-CMRG")
set.seed(9781L)
before <- .Random.seed
repeat_plot <- branin_residual_data(dest,n=400L,rep_id=1L)
stopifnot(identical(one$residual,repeat_plot$residual),identical(before,.Random.seed))
unlink(out,recursive=TRUE)
message("Three figures, signed residuals and NRMSE for all 18 panels passed.")
