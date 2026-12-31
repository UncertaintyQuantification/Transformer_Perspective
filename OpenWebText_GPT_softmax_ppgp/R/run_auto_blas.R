# Run with Rscript R/run_auto_blas.R. Start a fresh R process so the BLAS
# receives its thread settings before it initializes on any platform.
if (sys.nframe() != 0L) stop("Use Rscript R/run_auto_blas.R from a terminal.")
local({
  args <- grep("^--file=", commandArgs(FALSE), value = TRUE)
  if (!length(args))
    stop("Use Rscript R/run_auto_blas.R from a terminal.")
  here <- dirname(normalizePath(gsub("~+~", " ", sub("^--file=", "", args[1L]), fixed = TRUE), mustWork = TRUE))
  extra <- commandArgs(trailingOnly = TRUE)
  if (length(extra) && !identical(extra, "--benchmark"))
    stop("Use no argument for training or --benchmark for the offline timing check.")
  entry <- if (length(extra)) file.path(here, "check_openwebtext.R") else
    file.path(dirname(here), "run_experiment_openwebtext.R")
  rscript <- file.path(R.home("bin"), if (.Platform$OS.type == "windows") "Rscript.exe" else "Rscript")
  Sys.setenv(OPENBLAS_NUM_THREADS = "1", OPENBLAS_DEFAULT_NUM_THREADS = "1",
             MKL_NUM_THREADS = "1", VECLIB_MAXIMUM_THREADS = "1",
             BLIS_NUM_THREADS = "1", OMP_NUM_THREADS = "1")
  status <- system2(rscript, c(shQuote(entry), extra))
  quit(save = "no", status = status)
})
