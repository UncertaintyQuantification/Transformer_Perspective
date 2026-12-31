# OpenWebText GPT with six attention methods. Edit the settings below and
# source this file, or run Rscript run_experiment_openwebtext.R.
# The first run prepares the GPT-2 BPE data and compiles the C++ engine.
# Subsequent runs reuse the data and the compiled library.
# Each run writes metrics_<method>_seed_<seed>.csv, final_stage_best.rds and summary.json.
# Multiple runs also produce a combined CSV in RESULTS_ROOT/openwebtext/.

# ===================== MANUAL EXPERIMENT SETTINGS
# Select any subset of the six methods below.
# PPGP methods run once for each selected kernel and product_kernel pair.
# Softmax methods ignore the kernel settings.
ATTENTIONS <- c("ppgp_alibi", "ppgp_rope", "ppgp", "softmax_alibi", "softmax_rope", "softmax")

OPTIMIZERS <- c("muon")         # Choose "adamw", "muon" or both.
SEEDS <- 1:3                 # Use 1:3 for three paired seeds.

num_updates <- 1000
BASELINE_STEPS <- num_updates     # all softmax variants
PPGP_STEPS <- num_updates         # all PPGP variants
BLOCK_SIZES <- c(256L)            # Context length N. One results folder per value, e.g. c(128L, 256L)

# ------------------------------ Data ---------------------------------
# Reuse DATA_ROOT/openwebtext/{train,val,test}.bin and meta.json.
# Select a different DATA_ROOT when changing split sizes or the shuffle seed.
DATA_ROOT <- "data"
TRAIN_MB <- 30           # MB of UTF-8 text (1 MB = 10^6 bytes): about 6.8 million tokens
VAL_MB <- 10             # about 2.3 million tokens
TEST_MB <- 10            # about 2.3 million tokens
DATA_SEED <- 2357L       # Document shuffle (the split seed of nanoGPT's prepare.py)
FULL_EVAL_SPLITS <- c() # Use c("val", "test") for full-split losses at the selected checkpoint.
FULL_EVAL_MAX_TOKENS <- NULL # Optional token limit per selected split.

# ------------------------ Core GPT / training ------------------------
# Rscript R/run_auto_blas.R sets one BLAS thread per worker before R starts.
# Auto uses a recognized single-thread BLAS for the output layer, else Eigen.
# Override with "eigen" or "blas". For "blas" use a thread-safe BLAS.
OUTPUT_BACKEND <- tolower(Sys.getenv("OWT_OUTPUT_BACKEND", "auto"))

# Cap optional GP cache buffers (MiB per model). Zero recomputes intermediates.
PPGP_CACHE_MB <- as.numeric(Sys.getenv("OWT_PPGP_CACHE_MB", "256"))
PPGP_SKIP_ZEROS <- TRUE      # Skip structurally zero 64-token blocks in backward
# Always run one method and one seed at a time. All threads work on
# the same model and mini-batch. FALSE gives one training thread.
run_parallel <- TRUE
n_cores <- as.integer(Sys.getenv("OWT_CPU_THREADS", "8"))  # Or set n_cores <- 16L directly.
# Keep the same tile size across thread counts for reproducible reductions.
# 2,048 tokens give 8 output tiles of 256, or 16 tiles if you select 128.
# Exact final vocabulary projection + CE tile size. Set via OWT_OUTPUT_TILE_TOKENS.
OUTPUT_TILE_TOKENS <- as.integer(Sys.getenv("OWT_OUTPUT_TILE_TOKENS", "256"))
BATCH_SIZE <- 8L       # Number of windows per micro-batch
GRAD_ACCUM_STEPS <- 1L # With these settings each update uses 1 x 8 x 256 = 2,048 targets.

N_LAYER <- 2L
N_EMBD <- 64L         # Tied embedding and output weights have 50,257 rows.
N_HEAD <- 4L
D_K <- 16L            # Query/key width per head. RoPE requires an even value.
D_V <- 16L            # Value width per head. The output has N_HEAD * D_V columns.
BIAS <- TRUE          # Projection, MLP and LayerNorm biases

# ------------------------ Optimizer settings -------------------------
ADAMW_LR <- 0.03
ADAMW_BETA1 <- 0.9
ADAMW_BETA2 <- 0.99
ADAMW_EPS <- 1e-8
MUON_LR <- 0.05

MUON_MOMENTUM <- 0.95
MUON_NS_STEPS <- 5L
MUON_NS_DTYPE <- "float32"  # Newton-Schulz precision, either "float32" or "float64"
WEIGHT_DECAY <- 0.1
GRAD_CLIP <- 1
WARMUP_STEPS <- 20L
# All groups use the same linear warmup, then cosine decay to a fraction
# of their own peak LR. Ratios must be in [0, 1].
MIN_LR_RATIO <- 0.1        # General AdamW, Muon and RoPE

PPGP_MIN_LR_RATIO <- 0.3   # Spatial GP coefficients and nugget
#PPGP_MIN_LR_RATIO <- 1   # Spatial GP coefficients and nugget

# ---------------- Rotary position embedding (RoPE) ----------------
# Both RoPE methods learn one a_h per head in each layer, starting at 0.
# Query and key pair r = 1,...,D_K/2 at position i rotate by
# i * exp(a_h) * ROPE_BASE^(-2*(r-1)/D_K). All pairs share the same multiplier.
# No absolute position embeddings, ALiBi slope or rotation of the values.
ROPE_BASE <- 10000
ROPE_TRAIN_SCALE <- TRUE  # FALSE reproduces standard fixed RoPE
#ROPE_SCALE_LR <- 1e-3     # AdamW rate for a_h, also under Muon, no weight decay
ROPE_SCALE_LR <- 5e-2     # AdamW rate for a_h, also under Muon, no weight decay for both ppgp and softmax

# ---------------- ALiBi slopes (log beta) ----------------
# TRUE applies the same rate, final ratio and weight decay to softmax_alibi
# and ppgp_alibi. Each model learns its own slopes.
# FALSE uses the GP optimizer settings for the ppgp_alibi slopes.
MATCH_ALIBI_OPTIMIZER <- TRUE
TIME_KERNEL_BETA_LR <- 0.05
TIME_KERNEL_MIN_LR_RATIO <- PPGP_MIN_LR_RATIO   # final slope LR = 0.05 * 0.3 = 0.015
TIME_KERNEL_WEIGHT_DECAY <- 0

# Without absolute positions, the score of query i and key j <= i is
#   q_i.k_j / sqrt(D_K) - beta_h (i - j),  beta_h = exp(attn.time_kernel_log_beta[h]) > 0,
# so the attention weights of softmax are multiplied by exp(-beta_h (i - j)) and renormalized.
TIME_KERNEL_BETA_INIT <- "geometric" # beta_h = 2^(-8h/N_HEAD) (ALiBi slopes; ranges 4, 16, 64, 256 tokens
                                     # for N_HEAD = 4), or a positive scalar / N_HEAD-vector
# Preserve the experiment's learned slopes. Use FALSE for the fixed
# geometric slopes of Press, Smith and Lewis (2022), Section 3.
TIME_KERNEL_TRAIN_BETA <- TRUE       # softmax_alibi only, keep TRUE for a learned-slope comparison

# ---------------- Causal GP / PPGP attention ----------------
# Run the listed modes for each kernel in order. Single values also work.
# TRUE gives D_K spatial coefficients per head. FALSE gives one per head.
kernel <- "Gaussian"
product_kernel <- FALSE
# Each head in each layer learns its own coefficients, shared by queries and keys.
# Gaussian products use exp(-sum_l beta_l * (q_l - k_l)^2), beta_l = exp(xi_l).
# For the other kernels beta is an inverse range. Isotropic kernels use Euclidean
# distance. Product kernels multiply the one-dimensional correlations.
# ppgp_rope rotates Q and K first. ppgp_alibi multiplies both key-key and
# query-key covariances by exp(-time_beta * lag) within each head.
# Each PPGP head h predicts r_h^T (R_h + eta_h I)^(-1) V_h on the causal prefix.

# Supply positive inverse gammas on the natural scale. The model logs them.
# With product_kernel <- TRUE, each coordinate starts at its own value.
# The same starting vector is used by every head and block, then learned separately.
PPGP_INV_GAMMA_INIT <- 1 / sqrt(D_K)  # equal starting value
# For a different draw per coordinate AND head in product mode, use instead
# PPGP_INV_GAMMA_INIT <- matrix((1 + runif(D_K * N_HEAD)) / sqrt(D_K), D_K, N_HEAD)
# For product_kernel <- FALSE, use one value per head or a scalar
# PPGP_INV_GAMMA_INIT <- (1 + runif(N_HEAD)) / sqrt(D_K)
# PPGP_INV_GAMMA_INIT <- 1 / sqrt(D_K)  # a scalar works in either mode

PPGP_BETA_INIT <- NULL  # Optional override. Leave NULL to use PPGP_INV_GAMMA_INIT.
PPGP_ALIBI_BETA_INIT <- "geometric" # ppgp_alibi only
PPGP_NUGGET_INIT <- 1     # One learned nugget per layer and head

PPGP_QK_NORM <- TRUE        # FALSE uses raw query/key vectors
PPGP_NORM_EPS <- 1e-8
PPGP_LR <- 5e-2             # GP log spatial coefficients and log nugget
# GP-only AdamW decay on the log parameters above. Zero keeps them trainable
# without weight decay. Positive values shrink the logs toward 0 (natural value 1).
PPGP_WEIGHT_DECAY <- 0
# With the settings above, GP rates end at 0.05 * 0.3 = 0.015.

# ---------------------- Monitoring and output ------------------------
EVAL_EVERY <- 10L            # Fixed validation windows for all methods, used for checkpoint selection.
TRAIN_EVAL_EVERY <- 50L      # Fixed training windows for all methods. Batch loss is recorded every step.
EVAL_BATCHES <- 4L           # Batches of BATCH_SIZE windows per split: 8,192 tokens with B = 8, N = 256
LOG_EVERY <- 10L             # Current batch loss plus any fixed-window losses measured at this step
WALL_BUDGET_SECONDS <- Inf   # Optional time limit per run, including fixed-window evaluation
BUDGET_COVERS_FULL_EVAL <- FALSE # TRUE: the limit also covers the final full-split evaluation
QUIET <- FALSE
RESULTS_ROOT <- "results_openwebtext" # Runs go to RESULTS_ROOT/openwebtext/T<block size>/
# final_stage_best.rds (parameters with the best validation loss) works with
# R/run_evaluate_openwebtext.R.
# =====================================================================

.script_path <- local({
  files <- Filter(Negate(is.null), lapply(sys.frames(), function(f) f$ofile))
  if (length(files)) tail(files, 1)[[1]] else {
    a <- grep("^--file=", commandArgs(FALSE), value = TRUE)
    if (length(a)) gsub("~+~", " ", sub("^--file=", "", a[1]), fixed = TRUE) else "run_experiment_openwebtext.R"
  }
})
source(file.path(dirname(normalizePath(.script_path)), "R", "init_openwebtext.R"), local = TRUE, encoding = "UTF-8")

if (!isTRUE(getOption("tinygpt.source_only", FALSE))) main_openwebtext()
