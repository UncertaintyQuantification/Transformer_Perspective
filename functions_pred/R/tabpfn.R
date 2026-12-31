# Official CRAN tabpfn interface, original pretrained v2 regression checkpoint.
# Training responses are only used for conditioning, never for a weight update.
pfn_sha256 <- "2ab5a07d5c41dfe6db9aa7ae106fc6de898326c2765be66505a07e2868c10736"

pfn_control <- function(device="cpu", threads=2L,
                        checkpoint=Sys.getenv("TABPFN_V2_CHECKPOINT",unset="")) {
  stopifnot(device %in% c("auto","cpu","cuda","mps"),is.finite(threads),
            length(threads)==1L,threads>=0,threads==floor(threads))
  if (!requireNamespace("tabpfn",quietly=TRUE) || !requireNamespace("reticulate",quietly=TRUE))
    stop("Install the CRAN tabpfn R interface first. See README.md.")
  if (!tabpfn::is_tab_pfn_installed())
    stop("A working Python TabPFN environment is required. See README.md.")
  md <- reticulate::import("importlib.metadata")
  pyver <- as.character(md$version("tabpfn"))
  if (!identical(pyver,"2.0.9"))
    stop("Expected Python tabpfn 2.0.9, found ",pyver,". Select the correct environment and restart R.")
  torch <- reticulate::import("torch")
  if (threads>0L) torch$set_num_threads(as.integer(threads))
  if (!nzchar(checkpoint)) {
    # Use the v2.0.9 backend's own cache directory and download behavior.
    loader <- reticulate::import("tabpfn.model.loading")
    checkpoint <- as.character(reticulate::py_str(
      loader$resolve_model_path(NULL,which="regressor",version="v2")[[1L]]))
    if (!file.exists(checkpoint)) {
      to <- reticulate::import("pathlib")$Path(checkpoint)
      status <- loader$download_model(to,version="v2",which="regressor",
                                      model_name="tabpfn-v2-regressor.ckpt")
      if (!identical(status,"ok") || !file.exists(checkpoint))
        stop("Could not fetch the official v2 regression model. See TABPFN_V2_CHECKPOINT in README.md.")
    }
  } else checkpoint <- normalizePath(checkpoint,mustWork=TRUE)
  verify <- function() {
    hash <- reticulate::py_eval(paste0("lambda p: __import__('hashlib').sha256(",
                                       "__import__('pathlib').Path(p).read_bytes()).hexdigest()"))
    actual <- hash(checkpoint)
    if (!identical(actual,pfn_sha256))
      stop("This checkpoint does not match the official tabpfn-v2-regressor.ckpt.")
    actual
  }
  digest <- verify()
  ctrl <- tabpfn::control_tab_pfn(device=device,fit_mode="fit_preprocessors",
                                  random_state=0L,model_path=checkpoint)
  versions <- c(r_tabpfn=as.character(packageVersion("tabpfn")),
                reticulate=as.character(packageVersion("reticulate")),
                python=reticulate::import("platform")$python_version(),
                tabpfn=pyver,torch=md$version("torch"),sklearn=md$version("scikit-learn"),
                numpy=md$version("numpy"),pandas=md$version("pandas"),scipy=md$version("scipy"))
  list(ctrl=ctrl,versions=versions,device=device,threads=as.integer(torch$get_num_threads()),
       checksum=function() digest)
}

fit_tabpfn <- function(X,y,Xtest,engine,batch=1250L) {
  stopifnot(length(batch)==1L,is.finite(batch),batch>=1,batch==floor(batch))
  stopifnot(is.numeric(X),is.matrix(X),is.matrix(Xtest),is.numeric(Xtest),
            length(y)==nrow(X),is.numeric(y),ncol(X)==ncol(Xtest),
            nrow(Xtest)>0,all(is.finite(X)),all(is.finite(y)),all(is.finite(Xtest)))
  train <- as.data.frame(X)
  new_data <- as.data.frame(Xtest)
  names(train) <- names(new_data) <- paste0("x",seq_len(ncol(X)))
  train$y <- as.numeric(y)
  t0 <- proc.time()[["elapsed"]]
  fit <- tabpfn::tab_pfn(y ~ .,data=train,num_estimators=8L,training_set_limit=Inf,
                         version=NULL,control=engine$ctrl)
  context_sec <- proc.time()[["elapsed"]]-t0
  est <- fit$fit
  actual <- engine$checksum()
  stopifnot(as.integer(est$n_estimators)==8L,as.integer(est$random_state)==0L,
            identical(est$fit_mode,"fit_preprocessors"))
  count <- sum(unlist(reticulate::iterate(est$model_$parameters(),function(p) as.numeric(p$numel()))))
  if (count!=11081864) stop("Unexpected parameter count for the v2 regressor.")
  t0 <- proc.time()[["elapsed"]]
  # Reuse exactly the same fitted ensemble across disjoint query blocks.
  pred <- numeric(nrow(new_data))
  for (first in seq.int(1L,nrow(new_data),by=batch)) {
    idx <- seq.int(first,min(first+batch-1L,nrow(new_data)))
    block <- as.numeric(stats::predict(fit,new_data[idx,,drop=FALSE])$.pred)
    if (length(block)!=length(idx)) stop("Wrong TabPFN prediction count.")
    pred[idx] <- block
  }
  predict_sec <- proc.time()[["elapsed"]]-t0
  if (length(pred)!=nrow(new_data) || !all(is.finite(pred))) stop("Invalid TabPFN predictions.")
  list(pred=pred,train_sec=0,context_sec=context_sec,predict_sec=predict_sec,
       checkpoint_sha256=actual,versions=engine$versions,device=as.character(fit$device),
       threads=engine$threads,parameters=count,n_estimators=8L,random_state=0L,
       fit_mode="fit_preprocessors",updates=0L,test_batch=as.integer(batch))
}
