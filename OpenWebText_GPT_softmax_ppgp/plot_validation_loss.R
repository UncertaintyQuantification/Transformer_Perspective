# Use source("plot_validation_loss.R") or Rscript plot_validation_loss.R.
# Place this script in results_openwebtext/ or next to that folder or its ZIP.
# No additional R packages are needed. The PDF is saved beside this script.
local({
  frames <- Filter(Negate(is.null), lapply(sys.frames(), function(f) f$ofile))
  arg <- grep("^--file=", commandArgs(FALSE), value = TRUE)
  here <- if (length(frames)) dirname(normalizePath(tail(frames, 1)[[1]])) else
    if (length(arg)) dirname(normalizePath(gsub("~+~", " ", sub("^--file=", "", arg[1]), fixed = TRUE))) else getwd()

  # The latest numbered summary is the default. Set e.g. "summary.csv" for an older batch.
  summary_file <- Sys.getenv("OWT_PLOT_SUMMARY", "")
  every <- 100L
  output <- file.path(here, "validation_loss_by_seed_lines.pdf")
  dirs <- file.path(here, c("openwebtext", "results_openwebtext/openwebtext", "."))
  archive <- file.path(here, "results_openwebtext.zip")
  root <- dirs[file.exists(file.path(dirs, "summary.csv"))][1L]
  prefix <- "results_openwebtext/openwebtext/"
  if (is.na(root)) {
    if (file.exists(archive)) {
      entries <- utils::unzip(archive, list = TRUE)$Name
      files <- substring(entries[startsWith(entries, prefix)], nchar(prefix) + 1L)
    } else {
      # A single-method, single-seed invocation only writes per-run metrics.
      root <- dirs[dir.exists(dirs)][1L]
      files <- list.files(root, pattern = "^metrics_.*[.]csv$", recursive = TRUE)
    }
  } else files <- list.files(root)
  read_result <- function(name) {
    if (!is.na(root)) return(read.csv(file.path(root, name), stringsAsFactors = FALSE))
    con <- unz(archive, paste0(prefix, name), open = "r")
    on.exit(close(con))
    read.csv(text = readLines(con, warn = FALSE), stringsAsFactors = FALSE)
  }
  summaries <- grep("^summary(_[0-9]+)?[.]csv$", files, value = TRUE)
  if (!nzchar(summary_file) && length(summaries)) {
    ids <- as.integer(sub("^summary_([0-9]+)[.]csv$", "\\1", sub("^summary[.]csv$", "1", summaries)))
    summary_file <- summaries[which.max(ids)]
  }
  if (nzchar(summary_file)) {
    if (!summary_file %in% summaries) stop("Cannot find ", summary_file)
    message("Reading ", summary_file)
    runs <- read_result(summary_file)
  } else {
    metrics <- files[grepl("^metrics_.+_seed_[0-9]+[.]csv$", basename(files))]
    if (!length(metrics)) stop("No OpenWebText results found beside the plot script.")
    runs <- data.frame(attention = sub("^metrics_(.+)_seed_[0-9]+[.]csv$", "\\1", basename(metrics)),
                       seed = as.integer(sub("^.*_seed_([0-9]+)[.]csv$", "\\1", basename(metrics))),
                       metrics_file = metrics, stringsAsFactors = FALSE)
  }
  # For sweeps with multiple configurations per method and seed, select a
  # comparable subset here, for example Gaussian isotropic GP plus softmax.
  # runs <- subset(runs, is.na(kernel) | (kernel == "Gaussian" & !product_kernel))
  if (!nrow(runs) || anyDuplicated(runs[c("attention", "seed")]))
    stop("Select one optimizer, context and kernel configuration per method and seed before plotting.")
  seeds <- sort(unique(runs$seed))
  # Hue identifies position encoding. Shade and line type identify the method.
  key <- data.frame(
    method = c("softmax", "ppgp", "softmax_alibi", "ppgp_alibi", "softmax_rope", "ppgp_rope"),
    family = rep(c("Softmax", "PPGP"), 3L),
    position = rep(c("Vanilla", "ALiBi", "RoPE"), each = 2L),
    col = c("#578BC6", "#305DA8", "#36A28C", "#00816C", "#E38A44", "#D55E00"),
    lty = rep(c("solid", "43"), 3L), lwd = rep(c(2, 2.5), 3L),
    stringsAsFactors = FALSE)
  if (any(!runs$attention %in% key$method)) stop("Unknown method in OpenWebText results.")
  key <- key[key$method %in% runs$attention, ]
  curves <- lapply(runs$metrics_file, function(path) {
    d <- read_result(path)
    if (!all(c("step", "val_loss") %in% names(d))) stop("Missing step or val_loss in ", path)
    d <- d[d$step > 0L & is.finite(d$val_loss), c("step", "val_loss")]
    if (!nrow(d) || anyDuplicated(d$step)) stop("Expected distinct positive validation steps in ", path)
    keep <- d$step %% every == 0L
    if (sum(keep) >= 2L) d <- d[keep, ]
    d[order(d$step), ]
  })
  steps <- sort(unique(unlist(lapply(curves, function(d) d$step))))
  ticks <- pretty(range(unlist(lapply(curves, function(d) d$val_loss))), n = 7)
  x_ticks <- if (length(steps) <= 10L) steps else pretty(range(steps), n = 6)
  limits <- range(ticks)
  groups <- split(seq_len(nrow(key)), factor(key$position, levels = unique(key$position)))
  draw <- function(path) {
    grDevices::pdf(file = path, width = max(10, 5 * length(seeds), 4.5 * length(groups)),
                   height = 7.6, paper = "special", family = "Helvetica", pointsize = 12,
                   useDingbats = FALSE, title = "OpenWebText validation loss by seed")
    device <- grDevices::dev.cur()
    on.exit(grDevices::dev.off(which = device), add = TRUE)
    ink <- "#192638"
    axis_col <- "#9CAABB"
    par(mfrow = c(1L, length(seeds)), oma = c(8.8, 4.7, 0.55, 0.42), mar = c(2, 1.35, 2.55, 1.35),
        cex = 1, xaxs = "i", yaxs = "i", mgp = c(2, 0.68, 0), tcl = -0.29,
        lend = "butt", ljoin = "round", fg = ink, col.axis = "#283B50")
    for (i in seq_along(seeds)) {
      plot.new()
      plot.window(xlim = range(steps), ylim = limits)
      abline(h = ticks, col = "#DFE5EB", lwd = 1)
      axis(1, at = x_ticks, labels = x_ticks, cex.axis = 14 / 12, col = axis_col, gap.axis = 0)
      if (i == 1L)
        axis(2, at = ticks, labels = format(ticks, trim = TRUE), las = 1,
             cex.axis = 14 / 12, col = axis_col, lwd = 0, lwd.ticks = 0.95)
      mtext(sprintf("Seed %d", seeds[i]), side = 3, line = 0.91, font = 2, cex = 19 / 12, col = ink)
      for (j in which(runs$seed == seeds[i])) {
        k <- match(runs$attention[j], key$method)
        d <- curves[[j]]
        lines(d$step, d$val_loss, col = key$col[k], lwd = key$lwd[k], lty = key$lty[k],
              type = if (nrow(d) > 1L) "l" else "p", pch = 16)
      }
    }
    mtext("Validation loss", side = 2, outer = TRUE, line = 2.5, col = ink, cex = 1.5)
    mtext("Training step", side = 1, outer = TRUE, line = 0.72, col = ink, cex = 1.5)
    par(fig = c(0, 1, 0, 0.195), mar = rep(0, 4), oma = rep(0, 4), new = TRUE)
    plot.new()
    for (i in seq_along(groups)) {
      k <- groups[[i]]
      legend(x = (i - 0.5) / length(groups), y = 0.5, xjust = 0.5, yjust = 0.5,
             legend = sprintf("%s (%s)", key$family[k], key$position[k]),
             bty = "n", cex = 16 / 12, text.col = ink, col = key$col[k],
             lty = key$lty[k], lwd = key$lwd[k], seg.len = 3, x.intersp = 0.75, y.intersp = 1.32)
    }
  }

  # Close and check the new PDF before replacing any earlier figure.
  save_plot <- function(output) {
    tmp <- tempfile(fileext = ".pdf")
    on.exit(unlink(tmp), add = TRUE)
    draw(tmp)
    if (!file.exists(tmp) || !identical(readBin(tmp, "raw", 5L), charToRaw("%PDF-")))
      stop("The graphics device did not produce a PDF.")
    if (!file.copy(tmp, output, overwrite = TRUE) || file.size(output) != file.size(tmp))
      stop("Could not save ", output, ". Check that the directory is writable and the PDF is unlocked.")
    message("Saved ", output)
  }
  save_plot(output)
})
