# Run once in a fresh R session. A working compiler toolchain is required.
pkgs <- c("Rcpp", "RcppEigen", "RobustGaSP")
if (!"--baseline-only" %in% commandArgs(TRUE)) pkgs <- c(pkgs,"reticulate","tabpfn")
missing <- pkgs[!vapply(pkgs,requireNamespace,logical(1),quietly=TRUE)]
if (length(missing))
  install.packages(missing, repos = "https://cloud.r-project.org")
for (p in pkgs) {
  if (!requireNamespace(p,quietly=TRUE)) stop("Installation failed for ",p)
  message(p, " ", packageVersion(p))
}
