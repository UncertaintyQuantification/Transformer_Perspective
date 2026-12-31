# Check frozen predictions for seeds in a different order and for unseen seeds.
# Rscript tests/test_seed_cache.R results  (after a default run)
Sys.setenv(TABPFN_REUSE="1")
RNGkind("Mersenne-Twister","Inversion","Rejection")
source("run_experiments_functions_pred.R")
source("R/add_tabpfn.R")
args <- commandArgs(TRUE)
sourcefile <- if(length(args)) args[1L] else "results"
sig <- readRDS(file.path(sourcefile,"settings.rds"))
make_test <- function(seeds) {
  path <- tempfile()
  dir.create(file.path(path,"fits"),recursive=TRUE)
  on.exit(unlink(path,recursive=TRUE))
  sig$config$seeds <- seeds
  sig$config$repetitions <- length(seeds)
  saveRDS(sig,file.path(path,"settings.rds"))
  matched <- reuse_tabpfn(path,sources=sourcefile)
  srcn <- sum(seeds %in% 1:3)
  stopifnot(matched==srcn*9L, reuse_tabpfn(path,sources=sourcefile)==0)
  for (f in list.files(file.path(path,"fits"),full.names=TRUE)) {
    z <- readRDS(f)
    a <- z$metrics
    oldid <- sprintf("%s_r%03d_n%d_TabPFN",a$benchmark,a$run_seed,a$n)
    origin <- readRDS(file.path(sourcefile,"fits",paste0(oldid,".rds")))
    stopifnot(a$run_seed==seeds[a$rep_id],identical(origin$fit$pred,z$fit$pred))
    x <- make_design(a$benchmark,a$rep_id,a$n,sig$config)
    gp <- readRDS(file.path(sourcefile,"fits",paste0(sub("TabPFN","PPGP",oldid),".rds")))$metrics
    gp$rep_id <- a$rep_id
    gp$heads <- NA_integer_
    pfn_cached(f,gp,x)
    if (a$benchmark=="Branin") {
      # A Branin-only CSV imports its missing test seed as logical.
      gp$test_seed <- NA
      pfn_cached(f,gp,x)
    }
  }
  message("Seed choice ",paste(seeds,collapse=", "),": ",matched," reusable TabPFN cases")
}
make_test(c(13L,41L,65L))
make_test(3:1)
make_test(c(11L,1L,23L,2L))
make_test(2L)
