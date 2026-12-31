# Edit these settings, then run run_experiments_functions_pred.R.
# Changing model/data settings requires a new output directory.
# D_K and D_V are per head. Leave dv=NULL to match dk.
# Cross each width pair with each head count and each depth.
# The default four cases use (heads,layers) = (2,2), (2,4), (4,2), (4,4).
# Choose a count with repetitions = 3L (seeds 1, 2, 3), or supply a list
# such as experiment_config(seeds = c(11L, 23L, 41L)). A single seed also works.
experiment_config <- function(dk=4L, dv=NULL,
                              repetitions=3L,  # default number of seeds
                              seeds=NULL, heads=c(1L,4L), layers=c(2L,4L)) {
  if (!is.null(seeds)) {
    if (!missing(repetitions) && !isTRUE(repetitions==length(seeds)))
      stop("Choose a repetition count or a seed list of that length.")
    repetitions <- length(seeds)
  }
  list(
    benchmarks = c("Branin", "DetPep", "Park"),
    sizes = c(100L, 200L, 400L),
    dk = dk,
    dv = dv,
    heads = heads,
    layers = layers,
    repetitions = repetitions,
    seeds = seeds,              # NULL uses 1 through repetitions
    test_size = 2500L,          # a square for Branin, uniform test count for DetPep and Park
    noise_variance_ratio = 0,  # 0 is noise-free. Set to 0.01 for the GNet noise level.
    seed = 271828L,             # fixed base for the original random streams
    validation_fraction = 0.05,
    chunk = 256L,              # GP and attention prediction block size
    workers = 1L,              # baseline workers on Linux/macOS
    results_dir = "results",
    save_predictions = TRUE,   # Branin repetition 1 is always retained for residual maps
    training = list(
      steps = 2000L,
      batch = 24L,             # disjoint query batch, capped at 20% of fitting set
      check_every = 20L,
      patience = 0L,           # checks without improvement; 0 trains for all steps
      lr_muon = 0.05,          # peak, after warm-up
      lr_adamw = 0.03,
      muon_min = 16L,          # W with at least this many elements uses Muon
      momentum = 0.95,
      weight_decay = 0.001,
      grad_clip = 1.0
    )
  )
}
