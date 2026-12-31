# Rscript tests/test_dimensions.R
source("run_experiments_functions_pred.R")
width_pairs <- function(cfg) {
  check_settings(cfg)
  g <- attention_grid(cfg)
  stopifnot(!anyDuplicated(g), nrow(g)==length(cfg$heads)*length(cfg$layers)*nrow(unique(g[1:2])))
  unique(paste(g$dk,g$dv,sep="/"))
}
g <- attention_grid(experiment_config())
stopifnot(identical(g,data.frame(dk=rep(4L,4),dv=rep(4L,4),heads=c(2L,2L,4L,4L),
                                 layers=c(2L,4L,2L,4L))),
          identical(with(g,softmax_id(dk,dv,heads,layers)),
                    c("D04_V04_H02_L2","D04_V04_H02_L4","D04_V04_H04_L2","D04_V04_H04_L4")),
          identical(g,attention_grid(cli_config(c("--dk=4","--dv=4","--heads=2,4","--layers=2,4")))),
          identical(width_pairs(experiment_config()),"4/4"),
          identical(width_pairs(experiment_config(dk=c(3,12))),c("3/3","12/12")),
          identical(width_pairs(experiment_config(dk=8,dv=c(1,4,16))),c("8/1","8/4","8/16")),
          identical(width_pairs(experiment_config(dv=1)),"4/1"),
          identical(width_pairs(cli_config(c("--dk=3,9","--dv=8,4"))),c("3/8","9/4")),
          identical(width_pairs(cli_config(c("--dk=9","--dv=dk"))),"9/9"),
          nrow(attention_grid(cli_config(c("--heads=1","--layers=4"))))==1L)
for (args in list("--dv=0","--dv=2.5","--dk=0","--dk=-3","--dv=NA",
                  "--dk=3,3",c("--dk=3,9","--dv=4,5,6"),"--dv=2,","--dv=",
                  "--heads=0","--heads=2,2","--heads=1.1","--layers=3","--layers=4,4")) {
  stopifnot(inherits(try(width_pairs(cli_config(args)),silent=TRUE),"try-error"))
}
message("Head counts, layers, width pairs, IDs and invalid inputs passed.")
