# One Branin training size per figure. Points are in native Branin coordinates.
# Values in every panel have the same sign convention and physical units.
# Layout follows the Branin comparison in GNet, Fig. 3 (arXiv:2607.10735v3).
source("R/benchmarks.R")
source("R/design.R")
source("R/dimensions.R")

branin_residual_data <- function(results_dir, n=400L, rep_id=1L) {
  cfg <- readRDS(file.path(results_dir,"settings.rds"))$config
  if (length(n)!=1L || !n %in% cfg$sizes || length(rep_id)!=1L ||
      !rep_id %in% seq_len(cfg$repetitions))
    stop("Choose one n and rep_id available in the saved experiment.")
  metric <- read.csv(file.path(results_dir,"metrics.csv"),stringsAsFactors=FALSE)
  # The experiment stores the GP fits under PPGP, even when a table
  # displays the package name. Only the plot title uses GP_LABEL.
  metric$method[metric$method=="RobustGaSP"] <- "PPGP"
  z <- metric[metric$benchmark=="Branin" & metric$n==n & metric$rep_id==rep_id,,drop=FALSE]
  if (!nrow(z) || !("test_design" %in% names(z)) || !all(z$test_design=="grid") ||
      !all(z$n_test==cfg$test_size))
    stop("Expected a complete Branin grid from the current experiment.")
  if (!any(z$method=="TabPFN") && file.exists(file.path(results_dir,"pending_tabpfn")))
    stop("Some methods are still pending. Resume the experiment first.")
  soft <- z$method=="Softmax"
  key <- function(df) softmax_id(df$dk,df$dv,df$heads,df$layers)
  id <- ifelse(soft,key(z),z$method)
  expected <- c("PPGP",if (any(z$method=="TabPFN")) "TabPFN",key(attention_grid(cfg)))
  if (anyDuplicated(id) || !setequal(id,expected)) stop("Missing or repeated Branin methods.")
  # Default rows pair a baseline with one head count, ordered by depth.
  # RobustGaSP, h=2 L=2, h=2 L=4 / TabPFN, h=4 L=2, h=4 L=4.
  ord <- which(soft)
  ord <- ord[order(z$dk[ord],z$dv[ord],z$heads[ord],z$layers[ord])]
  roworder <- if (length(ord)==4L && any(id=="TabPFN"))
    c(which(id=="PPGP"),ord[1:2],which(id=="TabPFN"),ord[3:4]) else
    c(which(id=="PPGP"),which(id=="TabPFN"),ord)
  z <- z[roworder,,drop=FALSE]
  id <- id[roworder]
  # Rebuild the original training mean even if the caller used another
  # RNG for parallel work. Leave the caller's random-number state intact.
  old_kind <- RNGkind()
  old_seed <- get0(".Random.seed",envir=.GlobalEnv,inherits=FALSE)
  on.exit({
    do.call(RNGkind,as.list(old_kind))
    if (!is.null(old_seed)) assign(".Random.seed",old_seed,envir=.GlobalEnv)
    else if (exists(".Random.seed",envir=.GlobalEnv,inherits=FALSE))
      rm(".Random.seed",envir=.GlobalEnv)
  },add=TRUE)
  RNGkind("Mersenne-Twister","Inversion","Rejection")
  x <- make_design("Branin",rep_id,n,cfg)
  side <- as.integer(sqrt(cfg$test_size))
  stopifnot(all(z$run_seed==x$run_seed),all(z$design_seed==x$stream+1L),
            all(is.na(z$test_seed)),
            nrow(x$Xtest)==side^2,all(z$noise_variance_ratio==cfg$noise_variance_ratio))
  residual <- vapply(seq_along(id),function(j) {
    tag <- sprintf("Branin_r%03d_n%d_%s",rep_id,n,id[j])
    obj <- readRDS(file.path(results_dir,"fits",paste0(tag,".rds")))
    pred <- obj$fit$pred
    if (!identical(obj$id,tag) || length(pred)!=length(x$signal) || !all(is.finite(pred)))
      stop("Missing or invalid prediction vector for ",tag,". Save predictions for this repetition.")
    # Use the same training-mean normalization as the log-log comparison.
    score <- score_predictions(pred,x$signal,x$y)
    for (metric in c("rmse","nrmse")) {
      if (!isTRUE(all.equal(score[[metric]],z[[metric]][j],tolerance=1e-10)))
        stop("Grid or predictions disagree with stored ",toupper(metric)," for ",tag)
    }
    as.numeric(pred)-x$signal
  },numeric(cfg$test_size))
  colnames(residual) <- id
  widths <- unique(z[z$method=="Softmax",c("dk","dv")])
  dims <- function(k,v) if (k==v) sprintf("D_K = D_V = %d",k) else
    sprintf("D_K = %d, D_V = %d",k,v)
  labels <- vapply(seq_len(nrow(z)),function(j) {
    if (id[j]=="PPGP") return(get0("GP_LABEL",ifnotfound="RobustGaSP"))
    if (id[j]=="TabPFN") return("TabPFN v2")
    if (nrow(widths)>1L)
      return(sprintf("Softmax, h = %d, L = %d, %s",z$heads[j],z$layers[j],dims(z$dk[j],z$dv[j])))
    sprintf("Softmax, %d %s, %d %s",z$heads[j],if (z$heads[j]==1L) "head" else "heads",
            z$layers[j],if (z$layers[j]==1L) "layer" else "layers")
  },"")
  grid <- data.frame(x1=15*x$Xtest[,1L]-5,x2=15*x$Xtest[,2L],truth=x$signal)
  list(grid=grid,residual=residual,labels=labels,side=side,n=n,rep_id=rep_id,metrics=z)
}

.draw_branin <- function(data,file,limit) {
  k <- ncol(data$residual)
  nc <- min(3L,k)
  nr <- ceiling(k/nc)
  pw <- 3.58
  ph <- 3.39
  left_margin <- 0.83
  w <- left_margin+nc*pw+1.27
  h <- 0.55+nr*ph+0.61
  #if (grepl("\\.pdf$",file)) {
  #  pdf(file,width=w,height=h,pointsize=13,useDingbats=FALSE,
  #      title=sprintf("Branin residuals, n = %d, repetition %d",data$n,data$rep_id))
  #} else {
  #  png(file,width=w,height=h,units="in",res=210,pointsize=13,bg="white")
  #}
  on.exit(dev.off(),add=TRUE)
  ink <- "#1E2F42"
  axis_col <- "#425265"
  # Blue is negative, the central bin is exactly white, orange is positive.
  pal <- grDevices::colorRampPalette(c("#2457A6","#FFFFFF","#FFA625"))(1025L)
  pal[513L] <- "#FFFFFF"
  par(mar=rep(0,4),family="sans",xaxs="i",yaxs="i",lend="butt")
  plot.new()
  plot.window(c(0,w),c(0,h))
  header <- sprintf("Branin     n = %d     Repetition %d",data$n,data$rep_id)
  if (length(data$metrics$run_seed) && data$metrics$run_seed[1L]!=data$rep_id)
    header <- paste0(header,"     Seed ",data$metrics$run_seed[1L])
  caption <- "Residual = prediction - truth"
  right <- left_margin+nc*pw-0.20
  # Keep a long custom seed and caption disjoint even on a two-column page.
  zoom <- min(1,(right-left_margin-0.22)/(strwidth(header,font=2,cex=1.10)+strwidth(caption)))
  #text(left_margin,h-0.27,header,adj=c(0,0.5),font=2,col=ink,cex=1.10*zoom)
  #text(right,h-0.27,caption,adj=c(1,0.5),col=axis_col,cex=zoom)
  widths <- unique(data$metrics[data$metrics$method=="Softmax",c("dk","dv")])
  if (nrow(widths)==1L) {
    kdim <- widths$dk[1L]
    vdim <- widths$dv[1L]
    dim_lab <- if (kdim==vdim)
   #   bquote(italic(D)[K]*"="*italic(D)[V]*"="*.(kdim)~"per head")
  #  else bquote(italic(D)[K]*"="*.(kdim)*","~italic(D)[V]*"="*.(vdim)~"per head")
    a <- left_margin+strwidth(header,font=2,cex=1.10*zoom)+0.13
    b <- right-strwidth(caption,cex=zoom)-0.13
    if (b-a>=strwidth(dim_lab)) text((a+b)/2,h-0.27,dim_lab,col=axis_col)
  }
  text(left_margin+nc*pw/2-0.10,0.19,expression(italic(x)[1]),cex=1.24,col=ink)
  text(0.18,h/2,expression(italic(x)[2]),srt=90,cex=1.24,col=ink)
  x <- unique(data$grid$x1)
  y <- unique(data$grid$x2)
  stopifnot(length(x)==data$side,length(y)==data$side)
  half <- max(7.5/(data$side-1L),0.57)
  for (j in seq_len(k)) {
    row <- (j-1L)%/%nc
    col <- (j-1L)%%nc
    left <- left_margin+col*pw
    top <- h-1.19-row*ph
    par(fig=c(left/w,(left+pw-0.20)/w,(top-ph+0.87)/h,top/h),new=TRUE)
    z <- matrix(data$residual[,j],nrow=data$side,ncol=data$side)
    # Saturate only the plotted colors. Keep the signed data and NRMSE intact.
    # Use the matrix first so pmax/pmin retain both grid dimensions.
    z <- pmin(pmax(z, -limit), limit)
    # x1 varies fastest in the stored data. image() uses z[x1 index,x2 index].
    image(x,y,z,col=pal,zlim=c(-limit,limit),axes=FALSE,xlab="",ylab="",
          xlim=c(-5-half,10+half),ylim=c(-half,15+half),useRaster=TRUE)
    box(col=ink,lwd=0.85)
    if (col==0L) axis(2,at=c(0,5,10,15),las=1,mgp=c(1,0.35,0),
                       tck=-0.022,col=ink,col.axis=axis_col,cex.axis=1.02,lwd=0.8)
    if (j+nc>k) axis(1,at=c(-5,0,5,10),mgp=c(1,0.36,0),tck=-0.022,
                      col=ink,col.axis=axis_col,cex.axis=1.02,lwd=0.8)
    lab <- data$labels[j]
    label_cex <- min(1.04,(pw-0.21)/strwidth(lab,units="inches",font=2))
    mtext(lab,3,line=1.08,font=2,col=ink,cex=label_cex)
    mtext(sprintf("NRMSE %.4g",data$metrics$nrmse[j]),3,line=0.20,
          col=axis_col,cex=0.95)
  }
  lx <- left_margin+nc*pw+0.10
  bh <- min(3.15,nr*ph*0.63)
  cy <- h/2-0.12
  par(fig=c(lx/w,(lx+0.21)/w,(cy-bh/2)/h,(cy+bh/2)/h),new=TRUE)
  plot.new()
  plot.window(c(0,1),c(-limit,limit))
  rasterImage(as.raster(matrix(rev(pal),ncol=1L)),0,-limit,1,limit,interpolate=TRUE)
  tick <- seq(-limit,limit,length.out=5)
  axis(4,at=tick,labels=format(tick,digits=4,trim=TRUE),las=1,mgp=c(0,0.32,0),
       tcl=-0.21,col.axis=axis_col,col=axis_col,lwd=0.7,cex.axis=1.02)
  mtext("Residual",3,at=0,adj=0,line=0.55,cex=1.05,col=ink)
}

# By default draw one figure for each fitted size (100, 200 and 400).
# Read each set of predictions once, then use identical limits in every map.
# Set color_limit to the positive end of the symmetric scale, or NULL
# to cover the full observed range. Example after sourcing plot_functions_pred.R:
# plot_branin_residuals("results", color_limit=20)
plot_branin_residuals <- function(results_dir="results", n=NULL, rep_id=1L,
                                  output_dir=file.path(results_dir,"plots"),
                                  color_limit=20) {
  if (!is.null(color_limit) &&
      (!is.numeric(color_limit) || length(color_limit)!=1L ||
       !is.finite(color_limit) || color_limit<=0))
    stop("color_limit must be a finite positive number or NULL for automatic limits.")
  cfg <- readRDS(file.path(results_dir,"settings.rds"))$config
  if (is.null(n)) n <- sort(unique(cfg$sizes))
  if (!is.numeric(n) || !length(n) || anyNA(n) || !all(n %in% cfg$sizes))
    stop("Choose one or more saved Branin sample sizes from ",
         paste(cfg$sizes,collapse=", "),".")
  sizes <- unique(as.integer(n))
  plots <- lapply(sizes,function(size) branin_residual_data(results_dir,size,rep_id))
  names(plots) <- as.character(sizes)
  lim <- color_limit
  if (is.null(lim)) {
    a <- max(vapply(plots,function(d) max(abs(d$residual)),numeric(1)))
    step <- if (a>0) 10^floor(log10(a))/2 else 1
    lim <- max(step,ceiling(a/step)*step)
  }
  if (!dir.exists(output_dir) && !dir.create(output_dir,recursive=TRUE))
    stop("Could not create plot directory.")
  for (d in plots) {
    root <- file.path(output_dir,sprintf("Branin_residuals_r%03d_n%d",rep_id,d$n))
    for (ext in c(".pdf",".png")) .draw_branin(d,paste0(root,ext),lim)
    write.csv(data.frame(d$grid,d$residual,check.names=FALSE),
              paste0(root,".csv"),row.names=FALSE)
    message("Saved ",ncol(d$residual)," Branin panels with common limits +/-",lim," in ",root,".pdf")
  }
  # Keep the existing return format when the caller chooses just one size.
  invisible(if (length(plots)==1L) plots[[1L]] else plots)
}
