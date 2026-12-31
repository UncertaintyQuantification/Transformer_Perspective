#!/usr/bin/env Rscript
# Resume a previous experiment, with automatic plots when all methods finish.
# Rscript resume_comparison.R [folder]
source("run_experiments_functions_pred.R")
args <- if (sys.nframe()==0L) commandArgs(trailingOnly=TRUE) else character()
if (length(args)>1L) stop("Expected a single experiment folder.")
folder <- if (length(args)) args[1L] else if (file.exists("results/settings.rds"))
  "results" else "full_results"
resume_experiment(folder)
