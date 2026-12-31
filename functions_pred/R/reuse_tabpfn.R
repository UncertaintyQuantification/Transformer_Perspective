# The same seed can occur in a different position when users select or
# reorder runs. Match by its value, benchmark and n. Check the saved scores
# again against the regenerated design in R/add_tabpfn.R before using them.
reuse_tabpfn <- function(dest,sources=c("full_results","example_results")) {
  if (identical(Sys.getenv("TABPFN_REUSE","1"),"0")) return(invisible(0L))
  dest <- normalizePath(dest,mustWork=TRUE)
  target <- readRDS(file.path(dest,"settings.rds"))
  cfg <- target$config
  cases <- expand.grid(benchmark=cfg$benchmarks,n=cfg$sizes,
                       rep_id=seq_len(cfg$repetitions),stringsAsFactors=FALSE)
  ids <- run_seeds(cfg)[cases$rep_id]
  tag <- function(rep) sprintf("%s_r%03d_n%d_TabPFN",cases$benchmark,rep,cases$n)
  new_id <- tag(cases$rep_id)
  new <- file.path(dest,"fits",paste0(new_id,".rds"))
  fields <- c("R/benchmarks.R","R/design.R","R/tabpfn.R")
  count <- 0L
  for (folder in sources) {
    path <- file.path(folder,"settings.rds")
    if (!file.exists(path) || identical(normalizePath(folder),dest)) next
    src <- readRDS(path)
    if (!identical(src$code[fields],target$code[fields]) ||
        !isTRUE(src$config$seed==cfg$seed &&
                src$config$noise_variance_ratio==cfg$noise_variance_ratio &&
                src$config$test_size==cfg$test_size)) next
    old_rep <- match(ids,run_seeds(src$config))
    old_id <- tag(old_rep)
    old <- file.path(folder,"fits",paste0(old_id,".rds"))
    use <- which(!is.na(old_rep) & file.exists(old) & !file.exists(new))
    for (i in use) {
      obj <- readRDS(old[i])
      if (!identical(obj$id,old_id[i]) || !isTRUE(obj$metrics$run_seed==ids[i]) ||
          !isTRUE(obj$metrics$rep_id==old_rep[i]))
        stop("Cached TabPFN file does not match its experiment: ",old[i])
      obj$id <- new_id[i]
      obj$metrics$rep_id <- cases$rep_id[i]
      # Earlier baseline files predate the attention head count.
      if (!"heads" %in% names(obj$metrics)) obj$metrics$heads <- NA_integer_
      safe_save(obj,new[i])
      count <- count+1L
    }
  }
  if (count) message("Found ",count," matched TabPFN predictions. Rechecking stored scores.")
  invisible(count)
}
