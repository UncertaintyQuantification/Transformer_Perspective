# Locate this file even when the entry point was sourced from another directory.
openwebtext_project_root <- function() {
  frames <- sys.frames()
  paths <- vapply(frames, function(f) if (is.null(f$ofile)) "" else as.character(f$ofile)[1], "")
  paths <- paths[nzchar(paths)]
  if (length(paths)) return(dirname(dirname(normalizePath(tail(paths, 1), mustWork = TRUE))))
  arg <- grep("^--file=", commandArgs(FALSE), value = TRUE)
  if (length(arg)) return(dirname(dirname(normalizePath(gsub("~+~", " ", sub("^--file=", "", arg[1]), fixed = TRUE), mustWork = TRUE))))
  normalizePath(getwd(), mustWork = TRUE)
}
ROOT <- openwebtext_project_root()
.openwebtext_needed <- c("Rcpp", "RcppEigen", "jsonlite", "digest")
.openwebtext_missing <- .openwebtext_needed[!vapply(.openwebtext_needed, requireNamespace, logical(1), quietly = TRUE)]
if (length(.openwebtext_missing)) stop("Missing R packages: ", paste(.openwebtext_missing, collapse = ", "),
  ". Source install_dependencies_openwebtext.R first.")
rm(.openwebtext_needed, .openwebtext_missing)
`%||%` <- function(x, y) if (is.null(x)) y else x
now_seconds <- function() unname(proc.time()[["elapsed"]])
json_write <- function(x, path) jsonlite::write_json(x, path, auto_unbox = TRUE, pretty = TRUE,
                                                   null = "null", digits = 16)
resolve_path <- function(path, root = ROOT) {
  path <- path.expand(path)
  if (!grepl("^(/|[A-Za-z]:[/\\\\])", path)) path <- file.path(root, path)
  path
}
for (.module in c("data_openwebtext.R", "model_openwebtext.R", "training_openwebtext.R"))
  source(file.path(ROOT, "R", .module), local = environment(), encoding = "UTF-8")
rm(.module)
