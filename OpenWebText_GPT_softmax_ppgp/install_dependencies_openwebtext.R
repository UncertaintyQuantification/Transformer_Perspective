# Open in RStudio and Source once. No torch, Python or reticulate is needed.
# A C++ compiler is required for the engine (src/openwebtext_gpt_cpp.cpp):
#   macOS:   Xcode command line tools (run `xcode-select --install` in Terminal)
#   Windows: Rtools matching your R version
#   Linux:   g++ (build-essential) and the R development headers
options(timeout = max(900, getOption("timeout")))
if (is.null(getOption("repos")) || identical(unname(getOption("repos")[["CRAN"]]), "@CRAN@"))
  options(repos = c(CRAN = "https://cloud.r-project.org"))
packages <- c("Rcpp", "RcppEigen", "jsonlite", "digest", "nanoparquet")  # nanoparquet reads the OpenWebText parquet file
missing <- packages[!vapply(packages, requireNamespace, logical(1), quietly = TRUE)]
if (length(missing)) install.packages(missing)
if (!isTRUE(tryCatch(Rcpp::evalCpp("1 + 1") == 2, error = function(e) FALSE)))
  stop("Rcpp could not compile C++ code; install the compiler listed above")
message("Ready. Edit the settings in run_experiment_openwebtext.R and source it to start.")
