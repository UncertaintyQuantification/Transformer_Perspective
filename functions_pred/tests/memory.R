# Repeated end-to-end training and prediction for memory checkers.
# On a Linux R installation with Valgrind use the command in README.md.
source("run_experiments_functions_pred.R")
suppressPackageStartupMessages(library(RobustGaSP))
compile_attention()
cfg <- experiment_config()
cfg$test_size <- 49L
cfg$training$steps <- 12L
cfg$training$check_every <- 4L
dat <- make_design("Branin", 1L, 32L, cfg)
widths <- rbind(c(4L,4L),c(16L,16L),c(4L,1L),c(3L,7L),c(16L,4L),c(1L,2L))
for (i in seq_len(12L)) {
  dims <- widths[(i-1L)%%nrow(widths)+1L,]
  z <- fit_softmax(dat$X,dat$y,dat$Xtest,dat$validation,dims[1L],
                   4L,cfg$training,100L+i,778L,8L,dv=dims[2L],heads=if (i<=6L) 2L else 4L)
  stopifnot(length(z$pred)==49L,all(is.finite(z$pred)))
  rm(z)
}
for (i in 1:2) {
  baseline <- fit_gp(dat$X, dat$y, dat$Xtest, chunk=10L)
  stopifnot(length(baseline$pred)==49L, all(is.finite(baseline$pred)))
  rm(baseline)
}
invisible(gc())
cat("Repeated training and prediction checks passed.\n")
