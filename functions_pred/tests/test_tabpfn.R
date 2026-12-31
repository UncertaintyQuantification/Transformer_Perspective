# Use the official backend to test the R formula interface and query batching.
# Run this script in a fresh R session from the project root.
source("config.R")
source("R/benchmarks.R")
source("R/design.R")
source("R/tabpfn.R")
RNGkind("Mersenne-Twister","Inversion","Rejection")
cfg <- experiment_config()
cfg$test_size <- 96L
engine <- pfn_control(threads=as.integer(Sys.getenv("TABPFN_THREADS","2")))
x <- make_design("Park",1L,100L,cfg)
a <- fit_tabpfn(x$X,x$y,x$Xtest,engine,batch=32L)
# Independent single-call path using the CRAN formula interface and raw Python estimator.
train <- as.data.frame(x$X)
test <- as.data.frame(x$Xtest)
names(train) <- names(test) <- paste0("x",seq_len(ncol(x$X)))
train$y <- x$y
fit <- tabpfn::tab_pfn(y~.,data=train,num_estimators=8L,training_set_limit=Inf,
                       version=NULL,control=engine$ctrl)
b <- as.numeric(stats::predict(fit,test)$.pred)
py <- as.numeric(fit$fit$predict(test,output_type="mean"))
stopifnot(length(a$pred)==nrow(test),length(b)==nrow(test),length(py)==nrow(test),
          all(is.finite(c(a$pred,b,py))),a$updates==0L,a$n_estimators==8L,
          a$parameters==11081864,a$versions[["tabpfn"]]=="2.0.9")
delta <- c(batched=max(abs(a$pred-b)),python=max(abs(b-py)))
print(delta)
stopifnot(all(delta < 1e-4 * max(1,sd(x$y))))
