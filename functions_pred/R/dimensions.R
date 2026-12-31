# Widths are paired by position. A singleton is shared across the other list.
# NULL for dv follows the current dk even after cfg$dk is changed.
attention_grid <- function(cfg) {
  width <- function(z,label) {
    if (!is.numeric(z) || !length(z) || any(!is.finite(z)) ||
        any(z < 1 | z != floor(z) | z > .Machine$integer.max))
      stop(label," must contain positive integers.")
    as.integer(z)
  }
  dk <- width(cfg$dk,"D_K")
  dv <- if (is.null(cfg$dv)) dk else width(cfg$dv,"D_V")
  n <- max(length(dk),length(dv))
  if (!all(c(length(dk),length(dv)) %in% c(1L,n)))
    stop("Use equal-length D_K and D_V lists, or supply a single width for either one.")
  pairs <- data.frame(dk=rep_len(dk,n),dv=rep_len(dv,n))
  if (anyDuplicated(pairs)) stop("Duplicate (D_K, D_V) pairs.")
  if (!is.numeric(cfg$layers) || !length(cfg$layers) ||
      !all(cfg$layers %in% c(1L,2L,4L)) || anyDuplicated(cfg$layers))
    stop("Choose distinct depths from 1, 2, 4.")
  heads <- width(cfg$heads,"heads")
  if (anyDuplicated(heads)) stop("Duplicate head counts.")
  if (as.double(max(heads))*max(dk,dv)>.Machine$integer.max)
    stop("Combined head width exceeds the supported range.")
  idx <- expand.grid(pair=seq_len(n), layers=as.integer(cfg$layers), heads=heads,
                     KEEP.OUT.ATTRS=FALSE)
  g <- pairs[idx$pair,,drop=FALSE]
  g$heads <- idx$heads
  g$layers <- idx$layers
  rownames(g) <- NULL
  g
}

softmax_id <- function(dk,dv,heads,layers) {
  sprintf("D%02d_V%02d_H%02d_L%d",dk,dv,heads,layers)
}
