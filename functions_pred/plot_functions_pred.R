#!/usr/bin/env Rscript
# Rscript plot_functions_pred.R [results_dir] [output_dir] [--residual-n=100,200,400] [--residual-rep=1] [--color-limit=20|auto]
# Base R only. NRMSE uses metrics.csv. The spatial maps also use stored predictions.
source("R/residuals.R")

# Change only the display label here. Saved predictions still use the PPGP ID.
GP_LABEL <- "RobustGaSP"

# Change this default to adjust all Branin residual maps at once.
# A positive value L gives a shared range [-L, L]. NULL uses the full range.
# Examples: plot_results("results", color_limit=10)
#           Rscript plot_functions_pred.R results --color-limit=auto
COLOR_LIMIT <- 20

.series_id <- function(x) with(x, ifelse(method == "Softmax",
                                         softmax_id(dk, dv, heads, layers), method))

.nrmse_summary <- function(path) {
  if (!file.exists(path)) stop("Missing ", path, ". Run run_experiments_functions_pred.R first.")
  x <- read.csv(path, stringsAsFactors = FALSE, na.strings = c("", "NA"))
  fields <- c("benchmark", "n", "rep_id", "method", "dk", "dv", "heads", "layers", "nrmse")
  if (!all(fields %in% names(x)) || nrow(x) == 0L)
    stop("Expected a nonempty metrics.csv with columns ", paste(fields, collapse = ", "))
  benchmarks <- c("Branin", "DetPep", "Park")
  # Accept either spelling in a metrics table without rewriting it.
  x$method[x$method == "RobustGaSP"] <- "PPGP"
  methods <- c("PPGP", "TabPFN", "Softmax")
  if (any(!x$benchmark %in% benchmarks) || any(!x$method %in% methods))
    stop("Unknown benchmark or method in metrics.csv.")
  if (!is.numeric(x$n) || any(!is.finite(x$n) | x$n <= 0 | x$n != floor(x$n)) ||
      anyNA(x$rep_id) || any(!nzchar(trimws(as.character(x$rep_id)))))
    stop("Invalid sample size or repetition ID.")
  if (!is.numeric(x$nrmse) || any(!is.finite(x$nrmse) | x$nrmse <= 0))
    stop("Log-scale plots require finite, positive NRMSE values for every fit.")
  soft <- x$method == "Softmax"
  is_width <- function(v) is.numeric(v) && all(is.finite(v) & v > 0 & v == floor(v))
  if (any(!is.na(x$dk[!soft]) | !is.na(x$heads[!soft]) | !is.na(x$layers[!soft]) |
          (!is.na(x$dv[!soft]) & x$dv[!soft] != 1L)))
    stop("Expected missing dk, heads and layers, and scalar or missing dv, for RobustGaSP and TabPFN.")
  if (any(soft) && (!is_width(x$dk[soft]) || !is_width(x$dv[soft]) || !is_width(x$heads[soft]) ||
                    any(!x$layers[soft] %in% c(1L, 2L, 4L))))
    stop("Softmax requires positive integer dk, dv and heads, and 1, 2 or 4 layers.")

  # Each curve must use exactly the same test repetitions at each sample size.
  curve <- .series_id(x)
  pairs <- interaction(x$benchmark, x$n, x$rep_id, drop = TRUE)
  counts <- table(pairs, curve)
  if (any(counts > 1L)) stop("Duplicate fits in metrics.csv. Check benchmark, n, rep_id and model.")
  if (any(counts == 0L)) stop("Unmatched repetitions in metrics.csv. Finish the comparison before plotting.")
  if (any(table(x$benchmark, x$n) == 0L)) stop("Benchmarks have different sets of sample sizes.")
  if (any(table(x$benchmark, x$n, x$rep_id) == 0L))
    stop("Expected the same repetitions at all sample sizes and benchmarks.")
  # Do not combine results from different designs or different test sets.
  # Deterministic Branin grids have no random test seed. Legacy tables
  # without test_design use the original uniformly sampled test sets.
  is_grid <- rep(FALSE, nrow(x))
  if ("test_design" %in% names(x)) {
    if (any(!x$test_design %in% c("grid", "uniform")))
      stop("Unexpected test_design in metrics.csv.")
    is_grid <- x$test_design == "grid"
    if (any(is_grid != (x$benchmark == "Branin")))
      stop("Expected a Branin grid and uniformly sampled DetPep and Park test inputs.")
  }
  if ("test_seed" %in% names(x)) {
    seed <- x$test_seed
    if (any(!is.na(seed)) && !is.numeric(seed))
      stop("Expected numeric test seeds in metrics.csv.")
    if (any(is_grid & !is.na(seed) & seed != 0) ||
        any(!is_grid & (!is.finite(seed) | seed < 1 | seed != floor(seed))))
      stop("Grid rows need a missing or zero test seed. Uniform rows need a positive integer.")
  }
  if ("run_seed" %in% names(x)) {
    seed_map <- unique(x[c("rep_id","run_seed")])
    if (anyDuplicated(seed_map$rep_id) || anyDuplicated(seed_map$run_seed))
      stop("Each repetition must correspond to one distinct run seed.")
  }
  match_fields <- c("run_seed","design_seed", "test_design", "test_seed", "n_test", "noise_variance_ratio")
  for (field in intersect(match_fields, names(x))) {
    if ((field != "test_seed" && anyNA(x[[field]])) ||
        any(vapply(split(x[[field]], pairs), function(z) length(unique(z)) != 1L, logical(1))))
      stop("Unmatched ", field, " across methods in metrics.csv.")
  }
  groups <- split(seq_len(nrow(x)), interaction(x$benchmark, x$n, curve, drop = TRUE))
  out <- do.call(rbind, lapply(groups, function(i) {
    z <- x$nrmse[i]
    data.frame(x[i[1L], c("benchmark", "n", "method", "dk", "dv", "heads", "layers")],
               n_reps = length(z), mean_nrmse = mean(z), sd_nrmse = sd(z),
               min_nrmse = min(z), max_nrmse = max(z))
  }))
  out <- out[order(match(out$benchmark, benchmarks), out$n, match(out$method, methods),
                   out$dk, out$dv, out$heads, out$layers), ]
  rownames(out) <- NULL
  out
}

.draw_nrmse <- function(s, file, by_width) {
  # The same axis limits and exact (unshifted) sample sizes are used in every panel.
  tests <- unique(s$benchmark)
  sizes <- sort(unique(s$n))
  # Put at most two head/width groups on a row in the combined figure.
  # In the width-specific view, show all head counts for a given width together.
  group <- paste(s$dk, s$dv, s$heads, sep = "_")
  groups <- unique(group[s$method == "Softmax"])
  s$group <- match(group, groups)
  ids <- seq_along(groups)
  if (by_width) {
    i <- match(groups, group)
    widths <- paste(s$dk[i], s$dv[i], sep = "_")
    rows <- split(ids, match(widths, unique(widths)))
  } else {
    rows <- split(ids, ceiling(ids / 2))
  }
  if (!length(rows)) rows <- list(integer())
  nc <- length(tests)
  nr <- length(rows)
  width <- max(10.2, 1.3 + 3.85 * nc)
  key_lines <- pmax(1L, lengths(rows))
  row_height <- 4.02 + 0.36 * key_lines
  height <- 0.48 + sum(row_height)
  tops <- height - c(0, head(cumsum(row_height), -1L))
  panel_tops <- tops - 0.71 - 0.36 * key_lines
  if (grepl("\\.pdf$", file)) {
    pdf(file, width = width, height = height, pointsize = 13, useDingbats = FALSE)
  } else {
    png(file, width = width, height = height, units = "in", res = 240,
        pointsize = 13, bg = "white")
  }
  on.exit(dev.off(), add = TRUE)
  ink <- "#192D42"
  axis_ink <- "#344B60"
  grid <- "#DEE5EA"
  par(mar = rep(0, 4), family = "sans", xaxs = "i", yaxs = "i", lend = "round")
  plot.new()
  plot.window(xlim = c(0, width), ylim = c(0, height))

  # Labels and legend are positioned in physical units for consistency across devices.
  x0 <- 1.15
  pw <- (width - x0 - 0.16) / nc
  pad_log <- function(v, min_span = 0.25) {
    r <- range(log10(v))
    10^(mean(r) + c(-1, 1) * 0.59 * max(diff(r), min_span))
  }
  xl <- pad_log(sizes)
  # Include NRMSE = 1 on the shared log axis without clipping larger values.
  yl <- pad_log(c(s$min_nrmse, s$max_nrmse, 1))
  powers <- 10^seq(floor(log10(yl[1])), ceiling(log10(yl[2])))
  inside <- function(v) v[v >= yl[1] & v <= yl[2]]
  yt <- inside(as.vector(outer(c(1, 2, 5), powers)))
  if (length(yt) < 3L) yt <- inside(pretty(yl, n = 5))
  if (length(yt) > 8L) yt <- inside(powers)
  yt <- sort(unique(c(yt, 1)))  # Always label the reference tick.
  ylab <- vapply(yt, function(y) format(y, digits = 3, trim = TRUE,
                                         scientific = y < 0.0001 || y >= 1000), "")
  xlab <- format(sizes, scientific = FALSE, trim = TRUE)
  s$id <- .series_id(s)
  styles <- s[!duplicated(s$id), c("method", "dk", "dv", "heads", "layers", "group", "id")]
  soft <- styles$method == "Softmax"
  pfn <- styles$method == "TabPFN"
  deep <- match(styles$layers, c(1L, 2L, 4L))
  # Every curve is solid. Shape identifies depth, and open markers distinguish
  # the second head count from the first even when printed in grayscale.
  palette <- c("#B27800", "#0068AD", "#CE4900", "#139FBE", "#00805E", "#C42E6D")
  if (any(lengths(rows) > 2L)) palette <- hcl.colors(3L * max(lengths(rows)), "Dark 3")
  group_index <- integer(length(groups))
  for (row in rows) group_index[row] <- seq_along(row)
  pos <- group_index[styles$group]
  styles$col <- ifelse(soft, palette[deep + 3L * (pos - 1L)], ifelse(pfn, "#7B3CA3", ink))
  styles$pch <- ifelse(soft, c(22, 24, 23)[deep], ifelse(pfn, 25, 21))
  styles$fill <- ifelse(soft & pos %% 2L == 0L, "white", styles$col)
  styles$label <- ifelse(soft, paste(styles$layers, ifelse(styles$layers == 1L, "layer", "layers")),
                         ifelse(pfn, "TabPFN v2", GP_LABEL))
  styles <- styles[order(soft, pfn, styles$dk, styles$dv, styles$heads, styles$layers), ]

  # Keep the same legend columns for both head counts. Measure each entry on
  # the active device so an unequal pair of widths or a third depth still fits.
  add_key <- function(st, top) {
    base <- which(st$method != "Softmax")
    ids <- unique(st$group[st$method == "Softmax"])
    if (!length(ids)) ids <- NA_integer_
    keys <- lapply(seq_along(ids), function(r) {
      curves <- which(st$group == ids[r])
      title <- NULL
      if (length(curves)) {
        i <- curves[1L]
        h <- paste(st$heads[i], if (st$heads[i] == 1L) "head" else "heads")
        k <- st$dk[i]
        v <- st$dv[i]
        dims <- if (k == v)
          bquote(italic(D)[K]*"="*italic(D)[V]*"="*.(k))
        else
          bquote(italic(D)[K]*"="*.(k)*","~italic(D)[V]*"="*.(v))
        title <- list(bquote(plain(Softmax)~"("*.(h)*","~.(dims)*")"))
      }
      # Divide the two baselines between rows, or show both on a single line.
      left <- if (length(ids) == 1L) base else base[seq_along(base) == r]
      labs <- c(as.list(st$label[left]), title, as.list(st$label[curves]))
      idx <- c(left, if (length(title)) 0L, curves)
      if (length(base) && !length(left)) {
        labs <- c(list(""), labs)
        idx <- c(0L, idx)
      }
      list(labs = labs, idx = idx)
    })
    ncols <- max(lengths(lapply(keys, function(k) k$idx)))
    widths <- numeric(ncols)
    for (key in keys) {
      ii <- seq_along(key$idx)
      widths[ii] <- pmax(widths[ii], vapply(key$labs, strwidth, 0.0) + 0.46 * (key$idx > 0L))
    }
    gap <- 0.45
    total <- sum(widths) + (ncols - 1L) * gap
    zoom <- min(1.10, (width - 0.50) / total)
    starts <- (width - total * zoom) / 2 + c(0, head(cumsum(widths + gap), -1L)) * zoom
    for (r in seq_along(keys)) {
      y <- top - 0.24 - 0.36 * (r - 1L)
      key <- keys[[r]]
      for (k in seq_along(key$idx)) {
        i <- key$idx[k]
        at <- starts[k]
        if (i) {
          segments(at, y, at + 0.35 * zoom, y, col = st$col[i], lty = "solid", lwd = 2.15)
          points(at + 0.175 * zoom, y, pch = st$pch[i], cex = 1.12 * zoom,
                 lwd = 1.4, col = st$col[i], bg = st$fill[i])
          at <- at + 0.46 * zoom
        } else if (k > 1L) {
          segments(at - gap * zoom / 2, y - 0.12, at - gap * zoom / 2, y + 0.12, col = "#C1CED7")
        }
        text(at, y, key$labs[[k]], adj = c(0, 0.5), col = ink, cex = zoom)
      }
    }
  }
  text((x0 + width - 0.16) / 2, 0.23, expression("Sample size"~italic(n)), col = ink, cex = 1.19)
  if (all(s$n_reps == 1L))
    text(width-0.15,0.23,"One matched repetition",adj=c(1,0.5),cex=0.94,col=axis_ink)
  for (r in seq_along(rows)) {
    st <- styles[styles$method != "Softmax" | styles$group %in% rows[[r]], , drop = FALSE]
    add_key(st, tops[r])
    for (j in seq_along(tests)) {
      text(x0 + (j - 0.5) * pw, panel_tops[r] + 0.27, tests[j], col = ink, cex = 1.25, font = 2)
    }
    text(0.18, panel_tops[r] - 1.43, "NRMSE", srt = 90, cex = 1.19, col = ink)
  }

  for (r in seq_along(rows)) for (j in seq_along(tests)) {
    top <- panel_tops[r]
    st <- styles[styles$method != "Softmax" | styles$group %in% rows[[r]], , drop = FALSE]
    par(fig = c((x0 + (j - 1) * pw + 0.05) / width, (x0 + j * pw - 0.12) / width,
                (top - 2.86) / height, top / height), new = TRUE)
    plot.new()
    plot.window(xlim = xl, ylim = yl, log = "xy")
    abline(h = yt, col = grid, lwd = 0.8)
    abline(v = sizes, col = "#EBF0F3", lwd = 0.8)
    axis(1, at = sizes, labels = xlab, col = "#A2B1BD", col.axis = axis_ink,
         lwd = 0.8, tck = -0.016, mgp = c(1, 0.32, 0), cex.axis = 1.04)
    if (j == 1L)
      axis(2, at = yt, labels = ylab, las = 1, col = "#A2B1BD", col.axis = axis_ink,
           lwd = 0.8, tck = -0.016, mgp = c(1, 0.32, 0), cex.axis = 1.01)
    # Draw all min/max intervals behind the arithmetic means. No jitter in n.
    halfcap <- 10^(diff(log10(xl)) * 0.012)
    for (i in seq_len(nrow(st))) {
      z <- s[s$benchmark == tests[j] & s$id == st$id[i] & s$n_reps > 1L, ]
      if (!nrow(z)) next
      range_col <- adjustcolor(st$col[i], alpha.f = 0.53)
      segments(z$n, z$min_nrmse, z$n, z$max_nrmse, lwd = 1.05, col = range_col)
      for (edge in list(z$min_nrmse, z$max_nrmse))
        segments(z$n / halfcap, edge, z$n * halfcap, edge, lwd = 1.05, col = range_col)
    }
    for (i in seq_len(nrow(st))) {
      z <- s[s$benchmark == tests[j] & s$id == st$id[i], ]
      lines(z$n, z$mean_nrmse, lty = "solid", col = st$col[i], lwd = 1.95)
      points(z$n, z$mean_nrmse, pch = st$pch[i], bg = st$fill[i], col = st$col[i],
             lwd = 1.5, cex = 1.20)
    }
  }
}

plot_results <- function(results_dir = "results", output_dir = file.path(results_dir,"plots"),
                         residual_n = NULL, residual_rep = 1L, residuals = TRUE,
                         color_limit = COLOR_LIMIT) {
  if (residuals && !is.null(color_limit) &&
      (!is.numeric(color_limit) || length(color_limit)!=1L ||
       !is.finite(color_limit) || color_limit<=0))
    stop("color_limit must be a finite positive number or NULL for automatic limits.")
  s <- .nrmse_summary(file.path(results_dir, "metrics.csv"))
  if (!"TabPFN" %in% s$method && file.exists(file.path(results_dir,"pending_tabpfn")))
    stop("Comparison incomplete. Resume with Rscript resume_comparison.R ",results_dir)
  if (!dir.exists(output_dir) && !dir.create(output_dir, recursive = TRUE))
    stop("Could not create ", output_dir)
  write.csv(s, file.path(output_dir, "summary.csv"), row.names = FALSE)
  soft <- s[s$method == "Softmax", , drop = FALSE]
  for (ext in c("pdf", "png")) {
    .draw_nrmse(s, file.path(output_dir, paste0("NRMSE_loglog.", ext)), FALSE)
    if (nrow(unique(soft[c("dk", "dv")])) > 1L)
      .draw_nrmse(s, file.path(output_dir, paste0("nrmse_loglog_by_width.", ext)), TRUE)
    # The noise-free GP and softmax errors can differ by several orders
    # of magnitude. A separate view preserves the differences among depths.
    if (nrow(soft) > 0L)
      .draw_nrmse(soft, file.path(output_dir, paste0("softmax_loglog_by_width.", ext)), TRUE)
  }
  message("Saved the NRMSE summary and log-log figures in ", output_dir)
  if (residuals && "Branin" %in% s$benchmark) {
    plot_branin_residuals(results_dir,n=residual_n,rep_id=residual_rep,
                          output_dir=output_dir,color_limit=color_limit)
  }
  invisible(s)
}

if (sys.nframe() == 0L) {
  args <- commandArgs(trailingOnly = TRUE)
  paths <- args[!startsWith(args,"--")]
  if (length(paths)>2L) stop("Expected a results directory and optional plot directory.")
  opt <- as.list(paths)
  for (arg in args[startsWith(args,"--")]) {
    if (grepl("^--residual-n=[0-9]+(,[0-9]+)*$",arg)) {
      opt$residual_n <- as.numeric(strsplit(sub("^--residual-n=","",arg),",",fixed=TRUE)[[1L]])
    }
    else if (grepl("^--residual-rep=[0-9]+$",arg)) opt$residual_rep <- as.integer(sub("^.*=","",arg))
    else if (startsWith(arg,"--color-limit=")) {
      value <- sub("^--color-limit=","",arg)
      if (tolower(value)=="auto") {
        # Keep the NULL argument in the list so do.call overrides the default.
        opt["color_limit"] <- list(NULL)
      } else {
        limit <- suppressWarnings(as.numeric(value))
        if (!is.finite(limit) || limit<=0)
          stop("Use --color-limit=20 or another positive number, or --color-limit=auto.")
        opt$color_limit <- limit
      }
    }
    else if (arg=="--no-residuals") opt$residuals <- FALSE
    else stop("Unknown option ",arg)
  }
  do.call(plot_results,opt)
}
