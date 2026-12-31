# Rscript tests/test_seeds.R
source("run_experiments_functions_pred.R")
RNGkind("Mersenne-Twister","Inversion","Rejection")
cfg <- experiment_config()
stopifnot(identical(run_seeds(cfg),1:3),cfg$repetitions==3L,
          identical(run_seeds(experiment_config(repetitions=2L)),1:2),
          identical(run_seeds(cli_config("--reps=4")),1:4),
          identical(run_seeds(cli_config("--seeds=23,11,41")),c(23L,11L,41L)),
          identical(run_seeds(cli_config("--seeds=0")),0L),
          identical(run_seeds(cli_config(c("--smoke","--seeds=5,3"))),c(5L,3L)))
for (s in list("--seeds=", "--seeds=1,1", "--seeds=1.1", "--seeds=4,",
               "--seeds=-1", "--seeds=2147483648", "--reps=0", "--reps=1.2",
               "--reps=1000", c("--seeds=11,23","--reps=2")))
  stopifnot(inherits(try(check_settings(cli_config(s)),silent=TRUE),"try-error"))
for (s in list(c(4,4),c(NA,2),-1,Inf,1.5,numeric(),c("a","b")))
  stopifnot(inherits(try(check_settings(experiment_config(seeds=s)),silent=TRUE),"try-error"))
for (j in seq_along(cfg$benchmarks)) {
  name <- cfg$benchmarks[j]
  for (r in 1:3) {
    x <- make_design(name,r,100L,cfg)
    stopifnot(x$run_seed==r,x$stream==cfg$seed+10000000*j+10000*r)
    # Selecting or reordering runs must not alter the data or validation set.
    y <- make_design(name,1L,100L,experiment_config(seeds=r))
    z <- make_design(name,4L-r,100L,experiment_config(seeds=3:1))
    stopifnot(identical(x,y),identical(x,z))
  }
}
custom <- experiment_config(seeds=c(11,23,41,1001,.Machine$integer.max))
custom$noise_variance_ratio <- 0.01
check_settings(custom)
one <- experiment_config(seeds=41L)
one$noise_variance_ratio <- 0.01
for (name in cfg$benchmarks) {
  x <- make_design(name,3,200,custom)
  stopifnot(identical(x,make_design(name,1,200,one)))
  y <- make_design(name,2,200,custom)
  stopifnot(!identical(x$X,y$X),!identical(x$validation,y$validation),
            identical(x$Xtest,y$Xtest)==(name=="Branin"))
}
message("Three default seeds, chosen counts, custom seeds, subsets and reordering passed.")
