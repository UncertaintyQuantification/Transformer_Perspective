# Run in the project directory.
source("run_experiments_functions_pred.R")
suppressPackageStartupMessages(library(RobustGaSP))
compile_attention()
cfg <- experiment_config()
cfg$test_size <- 25L
eq <- function(x,y,tol=1e-10) stopifnot(isTRUE(all.equal(
  as.numeric(x), as.numeric(y), tolerance=tol)))
# Independent benchmark anchors, including the Park boundary x1=0.
eq(benchmark_eval("Branin",matrix(c((pi+5)/15, 2.275/15),1)),5/(4*pi))
eq(benchmark_eval("DetPep",matrix(rep(0,3),1)),41)
eq(benchmark_eval("Park",matrix(c(0,1,0,1),1)),0.5+3*exp(1))
x <- make_design("Branin",1L,100L,cfg)
big <- make_design("Branin",1L,400L,cfg)
stopifnot(identical(x$y,benchmark_eval("Branin",x$X)),
          identical(x$X,big$X[1:100,]), identical(x$Xtest,big$Xtest))
eq(score_predictions(c(1,3),c(1,2),c(4,6))[["nrmse"]],1/5)
# Independent base R forward pass. Only context responses enter the values.
ref <- function(X,y,U,pars) {
  H <- rbind(X,U)
  n <- nrow(X)
  s <- max(1e-12,sqrt(mean((y-mean(y))^2)))
  z <- (y-mean(y))/s
  for (l in seq_along(pars)) {
    m <- pars[[l]]
    heads <- ncol(m$aux)
    d <- ncol(m$W) %/% heads
    # All heads use the same input, including all heads from the last layer.
    T <- tanh(sweep(H %*% m$W,2,as.vector(m$aux[seq_len(d),,drop=FALSE]),"+"))
    if (l>1L) T <- T+H
    O <- vector("list",heads)
    for (h in seq_len(heads)) {
      cols <- (h-1L)*d+seq_len(d)
      B <- T[,cols,drop=FALSE]
      if (d>1L) B <- B/sqrt(rowSums(B^2)+1e-12)
      T[,cols] <- B
      logtau <- m$aux[d+1L,h]
      if (l>1L) logtau <- logtau + m$aux[d+2L,h]*tanh((pred-mean(y))/s)
      Q <- sqrt(d)*exp(logtau)*B[-seq_len(n),,drop=FALSE]
      K <- B[seq_len(n),,drop=FALSE]
      scores <- tcrossprod(Q,K)/sqrt(d)
      A <- exp(scores-apply(scores,1,max))
      A <- A/rowSums(A)
      V <- matrix(y,ncol=1L)
      if (nrow(m$u)>0L)
        V <- cbind(V,tanh(sweep(outer(z,m$u[,h]),2,m$b[,h],"+")))
      O[[h]] <- A %*% V
    }
    H <- T
    pred <- drop(do.call(cbind,O) %*% as.numeric(m$w)) + as.numeric(m$out_bias)
  }
  pred
}
check_shapes <- function(params,p,dk,dv,heads) {
  for (l in seq_along(params)) {
    m <- params[[l]]
    nin <- if (l==1L) p else heads*dk
    stopifnot(identical(dim(m$W),c(nin,heads*dk)),
              identical(dim(m$aux),c(dk+1L+(l>1L),heads)),
              identical(dim(m$u),c(dv-1L,heads)),
              identical(dim(m$b),c(dv-1L,heads)),
              length(m$w)==heads*dv,length(m$out_bias)==1L)
  }
}
set.seed(303)
X <- matrix(runif(33,-1,1),11)
y <- 2.5+1.4*rnorm(nrow(X))
U <- matrix(runif(15,-1,1),5)
target <- 2.5+rnorm(nrow(U))
max_error <- 0
# Include all four default cases, single heads, scalar values and unequal widths.
cases <- rbind(expand.grid(dk=4L,dv=4L,heads=c(2L,4L),depth=c(2L,4L)),
               data.frame(dk=c(4L,16L,4L,4L,3L,1L),dv=c(4L,16L,1L,1L,5L,2L),
                          heads=c(1L,1L,1L,4L,2L,2L),depth=c(1L,2L,2L,4L,2L,2L)))
for (i in seq_len(nrow(cases))) {
  dk <- cases$dk[i]
  dv <- cases$dv[i]
  heads <- cases$heads[i]
  depth <- cases$depth[i]
  seed <- 122L+i
  params <- init_attention(3L,dk,depth,11L,seed,dv=dv,heads=heads)
  check_shapes(params,3L,dk,dv,heads)
  if (dk==dv)
    stopifnot(identical(params,init_attention(3L,dk,depth,11L,seed,heads=heads)))
  if (heads==1L)
    stopifnot(identical(params,init_attention(3L,dk,depth,11L,seed,dv=dv)))
  # Only initialization constrains the readout to the average of raw channels.
  for (m in params) {
    eq(m$w,rep(c(1/heads,numeric(dv-1L)),heads))
    eq(m$out_bias,0)
  }
  eq(fp_predict(X,y,U,params,2L),ref(X,y,U,params))
  eq(fp_predict(X,rep(3,nrow(X)),U,params,2L),rep(3,nrow(U)))
  # Exercise every value channel and the bias, including when D_V = 1.
  for (l in seq_along(params)) {
    for (part in c("u","b","w","out_bias")) {
      count <- length(params[[l]][[part]])
      params[[l]][[part]][] <- rnorm(count,sd=0.35)
    }
  }
  res <- fp_objective(X,y,U,target,params)
  eq(res$pred,ref(X,y,U,params))
  eq(res$loss,mean((res$pred-target)^2))
  for (chunk in c(1L,4L,256L)) eq(res$pred,fp_predict(X,y,U,params,chunk))
  perm <- sample.int(nrow(X))
  eq(res$pred,fp_predict(X[perm,],y[perm],U,params,3L))
  # The final readout must be affine, even well outside the response range.
  shift <- params
  shift[[depth]]$out_bias <- shift[[depth]]$out_bias+20
  eq(fp_predict(X,y,U,shift,2L),res$pred+20)
  shift[[depth]]$w[] <- 0
  eq(fp_predict(X,y,U,shift,2L),rep(shift[[depth]]$out_bias,nrow(U)))
  # Central differences of the independent R loss for all parameter blocks.
  eps <- 1e-6
  for (l in seq_along(params)) for (part in c("W","aux","u","b","w","out_bias")) {
    idx <- seq_along(params[[l]][[part]])
    stopifnot(length(res$gradient[[l]][[part]])==length(idx))
    # Sample four rows per column of large matrices to cover every head.
    if (part=="W" && length(idx)>64L) {
      nr <- nrow(params[[l]]$W)
      idx <- as.vector(outer(sample.int(nr,4L),seq(0L,length(idx)-1L,by=nr),"+"))
    }
    for (j in idx) {
      plus <- minus <- params
      plus[[l]][[part]][j] <- plus[[l]][[part]][j]+eps
      minus[[l]][[part]][j] <- minus[[l]][[part]][j]-eps
      fd <- (mean((ref(X,y,U,plus)-target)^2)-
             mean((ref(X,y,U,minus)-target)^2))/(2*eps)
      exact <- res$gradient[[l]][[part]][j]
      err <- abs(fd-exact)/max(1,abs(fd),abs(exact))
      if (!is.finite(err) || err>=2e-6)
        stop(sprintf("Case %d, layer %d, %s[%d]: numerical %.9g, C++ %.9g",
                     i,l,part,j,fd,exact))
      max_error <- max(max_error,err)
    }
  }
}
cat(sprintf("Maximum scaled finite-difference error %.3g\n",max_error))
# Reproduce training and verify the selected validation loss without using
# validation labels as context. Final predictions use all training labels.
cfg$training$steps <- 50L
cfg$training$check_every <- 5L
fit <- function(dv,heads) fit_softmax(x$X,x$y,x$Xtest,x$validation,4L,4L,
                                      cfg$training,42L,173L,8L,dv=dv,heads=heads)
hold <- as.logical(x$validation)
training_cases <- data.frame(dv=c(1L,1L,4L,4L,7L),heads=c(1L,2L,2L,4L,1L))
for (i in seq_len(nrow(training_cases))) {
  dv <- training_cases$dv[i]
  heads <- training_cases$heads[i]
  a <- fit(dv,heads)
  b <- fit(dv,heads)
  check_shapes(a$model$params,ncol(x$X),4L,dv,heads)
  expected_muon <- sum(vapply(a$model$params,function(m)
    length(m$W)>=cfg$training$muon_min,logical(1)))
  stopifnot(identical(a$pred,b$pred),identical(a$model,b$model),
            a$n_muon==expected_muon,a$model$best_val_rmse==min(a$model$validation_rmse))
  valid <- ref(2*x$X[!hold,]-1,x$y[!hold],2*x$X[hold,]-1,a$model$params)
  eq(a$model$best_val_rmse,sqrt(mean((valid-x$y[hold])^2)))
  eq(a$pred,ref(2*x$X-1,x$y,2*x$Xtest-1,a$model$params))
}
# Check that the GP wrapper is the exact requested rgasp fit and predict call.
set.seed(77)
gp <- fit_gp(x$X,x$y,x$Xtest,chunk=8L)
set.seed(77)
invisible(capture.output(model <- RobustGaSP::rgasp(
  design=x$X,response=matrix(x$y,ncol=1),zero.mean="Yes",nugget.est=TRUE)))
stopifnot(model@zero_mean=="Yes")
eq(gp$nugget,model@nugget)
eq(gp$pred,predict(model,testing_input=x$Xtest)$mean,1e-7)
cat("Benchmarks, gradients, training, validation, multi-head readout, scalar and vector values, GP and prediction blocks passed.\n")
