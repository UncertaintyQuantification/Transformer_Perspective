# Unit tests for layout, reproducibility and the orientation of the heatmaps.
source("run_experiments_functions_pred.R")
cfg <- experiment_config()
RNGkind("Mersenne-Twister","Inversion","Rejection")
stopifnot(cfg$test_size==2500L)
a <- make_design("Branin",1L,100L,cfg)
b <- make_design("Branin",2L,400L,cfg)
grid <- as.matrix(expand.grid(x1=seq(0,1,length.out=50),x2=seq(0,1,length.out=50)))
stopifnot(identical(a$Xtest,b$Xtest),identical(a$signal,b$signal),
          length(a$signal)==2500L,all(a$Xtest==grid),is.na(a$test_seed),
          !identical(a$X,b$X[1:100,]),a$test_design=="grid")
# First axis runs along matrix rows, second along columns.
m <- matrix(a$signal,nrow=50L)
for (i in c(1L,8L,50L)) for (j in c(1L,31L,50L))
  stopifnot(abs(m[i,j]-benchmark_eval("Branin",matrix(c((i-1)/49,(j-1)/49),1)))<1e-9)
for (name in c("DetPep","Park")) {
  z <- make_design(name,1L,100L,cfg)
  z2 <- make_design(name,1L,400L,cfg)
  z3 <- make_design(name,2L,100L,cfg)
  set.seed(z$test_seed)
  expected <- matrix(runif(2500L*benchmark_dim(name)),2500L,byrow=TRUE)
  stopifnot(identical(expected,z$Xtest),identical(z$Xtest,z2$Xtest),
            !identical(z$Xtest,z3$Xtest),z$test_design=="uniform",
            identical(z$X,z2$X[1:100,]))
}
cfg$test_size <- 2499L
stopifnot(inherits(try(check_settings(cfg),silent=TRUE),"try-error"))
message("Branin grid orientation and both uniform designs passed.")
