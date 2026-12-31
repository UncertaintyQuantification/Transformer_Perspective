# OpenWebText GPT with six attention methods

The runner compares Softmax and PPGP under three positional encodings.

| Position information | Softmax | PPGP |
| --- | --- | --- |
| Learned absolute position embeddings | `softmax` | `ppgp` |
| ALiBi | `softmax_alibi` | `ppgp_alibi` |
| RoPE | `softmax_rope` | `ppgp_rope` |

## PPGP prediction within a head

For token $i$ in head $h$, use the keys and values at positions $1,\ldots,i$. Let $R_{i,h}$ be the correlation matrix of these keys and $r_{i,h}$ the vector of correlations between the query and these keys. The output row is

$$
o_{i,h}^{T}=r_{i,h}^{T}(R_{i,h}+\eta_h I_i)^{-1}V_{1:i,h}.
$$

Every head in each layer learns its own spatial coefficients and nugget $\eta_h$. In `ppgp_alibi` each head also learns its own time decay. The engine factors the full key covariance once per sequence, layer and head. Triangular solves on the leading blocks give the causal predictions for all prefixes. The output projection receives the concatenated head predictions.

## Run the experiments

From the extracted project directory, install missing packages once. Use a C++ compiler with R development headers, such as Xcode command line tools on macOS, Rtools matching R on Windows, or g++ on Linux.

```sh
Rscript install_dependencies_openwebtext.R
```

The supplied `run_experiment_openwebtext.R` selects all six methods and seeds 3, 2 and 1, giving 18 runs of 1,000 updates. Edit `ATTENTIONS` and `SEEDS` to run a subset. For one run use `ATTENTIONS <- "ppgp"` and `SEEDS <- 1L`.

Start training with

```sh
Rscript R/run_auto_blas.R
```

This starts R with one BLAS thread per worker. Alternatively, source `run_experiment_openwebtext.R` from a fresh RStudio session. On first use, the runner compiles the engine and prepares the data. To reuse prepared data, point `DATA_ROOT` to the directory containing `openwebtext/{train,val,test}.bin` and `openwebtext/meta.json`. Keep the split settings consistent with the metadata. The default shuffle seed is 2357 and the split sizes are 30/10/10 MB of UTF-8 text. The ZIP excludes the corpus, build cache and trained weights.

The runner loads the data once. It trains one configuration at a time, saves its results, releases the native model and joins its worker threads before starting the next run. For a given seed, configurations with matching dimensions use paired initial projections, training batches and fixed evaluation windows.

| Setting in the runner | Default |
| --- | --- |
| Layers, heads per layer, embedding width | 2, 4, 64 |
| Query/key width and value width per head | 16 and 16 |
| Batch, context, gradient accumulation | 8 sequences × 256 tokens × 1 micro-batch = 2,048 targets per update |
| Optimizer | Muon for block matrices, AdamW for the remaining trainable parameters |
| Base rates | Muon 0.05, AdamW 0.03, PPGP 0.05, learned ALiBi slopes 0.05, learned RoPE scales 0.05 |
| Schedule | 20 warmup updates, then cosine decay to 30% for GP hyperparameters and ALiBi slopes, 10% for general AdamW, Muon and RoPE |
| PPGP kernel | Isotropic Gaussian, normalized queries and keys, initial inverse gamma 0.25, nugget 1 |

### Matched ALiBi learning rates and weight decay

To compare only the two ALiBi models, set the following options in the runner.

```r
ATTENTIONS <- c("softmax_alibi", "ppgp_alibi")
MATCH_ALIBI_OPTIMIZER <- TRUE
TIME_KERNEL_BETA_LR <- 0.05
TIME_KERNEL_MIN_LR_RATIO <- PPGP_MIN_LR_RATIO
TIME_KERNEL_WEIGHT_DECAY <- 0
```

For the default 1,000 updates the learning rates for the log slopes are 0.0025 at step 1, 0.05 at step 20, 0.0325 at step 510 and 0.015 at step 1,000.

`WARMUP_STEPS` sets the linear warmup length. Cosine decay then ends at the peak times the chosen ratio. This is the minimum during the decay phase. Early warmup steps can have smaller rates. Ratios range from 0 to 1. Keep `BASELINE_STEPS` and `PPGP_STEPS` equal for matching schedules at every update. A run that ends during warmup never enters cosine decay.

Both models use AdamW for log slopes, even under Muon. With zero weight decay the slopes still learn from gradients. Positive decay multiplies each log slope by `1 - current_slope_lr * TIME_KERNEL_WEIGHT_DECAY` before the gradient update, pulling the slope toward 1. Each model learns its own slopes. The default geometric initial values for four heads are 1/4, 1/16, 1/64 and 1/256, configured separately via `TIME_KERNEL_BETA_INIT` and `PPGP_ALIBI_BETA_INIT`. Keep `TIME_KERNEL_TRAIN_BETA <- TRUE` for the paired comparison. Setting it to `FALSE` freezes only the softmax slope.

Set `MATCH_ALIBI_OPTIMIZER <- FALSE` to use different settings. Softmax then uses the three `TIME_KERNEL_*` rate and decay settings, while GP slopes follow `PPGP_LR`, `PPGP_MIN_LR_RATIO` and `PPGP_WEIGHT_DECAY`. To reproduce the old schedules with the other defaults unchanged, also set `TIME_KERNEL_MIN_LR_RATIO <- MIN_LR_RATIO`.

### Other optimizer settings

| Parameter group | Peak LR | Final fraction | Final LR | Weight decay |
|---|---:|---:|---:|---:|
| Block matrices under Muon | 0.05 | 0.1 | 0.005 | 0.1 |
| Token embeddings and other AdamW matrices | 0.03 | 0.1 | 0.003 | 0.1 |
| Biases and LayerNorm | 0.03 | 0.1 | 0.003 | 0 |
| GP log spatial coefficients and log nuggets | 0.05 | 0.3 | 0.015 | 0 |
| Trainable RoPE log scales in rotary models | 0.05 | 0.1 | 0.005 | 0 |

Both methods share `ADAMW_LR`, `MUON_LR`, `MIN_LR_RATIO` and `WEIGHT_DECAY` for their ordinary Transformer parameters. Softmax has no GP parameters. When matching is enabled, the three GP optimizer settings control only the spatial coefficients and nuggets. Positive `PPGP_WEIGHT_DECAY` shrinks the corresponding log parameters toward zero.

Each metrics CSV records `time_kernel_beta_lr` for learned ALiBi slopes, `ppgp_lr` for GP parameters and `rope_scale_lr` for rotary scales. Inactive groups and step 0 are blank. The combined `summary.csv` includes `alibi_peak_lr`, `alibi_min_lr_ratio`, `alibi_final_lr` and `alibi_weight_decay`. The final rate is the scheduled value at the requested last update. See `alibi_optimizer` in each `summary.json` for the same information.

For direct calls to `OpenWebTextTrainConfig()`, pass `time_kernel_min_lr_ratio` with `time_kernel_beta_lr` and `time_kernel_weight_decay` to set a distinct slope schedule. The default `NULL` ratio preserves the old grouping. The native functions `owt_train_step`, `owt_train_step_accum` and `owt_clip_and_step` accept an optional `time_lr_factor` after `ppgp_lr_factor`. Omitting the time factor preserves their previous behavior.

### GP initialization

```r
kernel <- "Gaussian"
product_kernel <- FALSE
PPGP_INV_GAMMA_INIT <- 1 / sqrt(D_K)
PPGP_BETA_INIT <- NULL
PPGP_NUGGET_INIT <- 1
```

With $D_K=16$ the initial inverse gamma $1/\gamma$ is 0.25. The isotropic Gaussian correlation is $\exp(-\|q-k\|^2/\gamma)$. The scalar initializes every head and layer to the same value. Each then trains independently. With two layers and four heads the model learns eight spatial coefficients in isotropic mode or 128 in product mode.

| Kernel mode | Accepted `PPGP_INV_GAMMA_INIT` | Meaning |
| --- | --- | --- |
| Either | Positive scalar | Same initial value throughout |
| `product_kernel <- TRUE` | Vector of length `D_K` | One initial value per coordinate, copied to all heads |
| `product_kernel <- TRUE` | Matrix with `D_K` rows and `N_HEAD` columns | One initial value per coordinate and head |
| `product_kernel <- FALSE` | Vector of length `N_HEAD` | One initial value per head |

For independent draws across coordinates and heads, use

```r
product_kernel <- TRUE
PPGP_INV_GAMMA_INIT <- matrix((1 + runif(D_K * N_HEAD)) / sqrt(D_K), D_K, N_HEAD)
```

For the original isotropic Gaussian with randomized starting coefficients across heads, use

```r
product_kernel <- FALSE
PPGP_INV_GAMMA_INIT <- (1 + runif(N_HEAD)) / sqrt(D_K)
```

To reproduce the original equal spatial coefficients, use `product_kernel <- FALSE` and `PPGP_INV_GAMMA_INIT <- 1 / sqrt(D_K)`. For both modes provide finite positive values on the natural scale. The model takes logarithms internally. With equal head and coordinate counts, the kernel mode determines the meaning of a vector.

If you use random initializers, uncomment `set.seed(1)` in the runner for reproducibility. These expressions run once per invocation. Each run uses its own seed for the projections and data streams.

## Kernels and position settings

The default `kernel <- "Gaussian"` and `product_kernel <- FALSE` give one kernel configuration. Each selected PPGP method runs for every combination. Softmax runs once for each seed, optimizer and context length, regardless of the kernel list. For an eight-run sweep, use

```r
ATTENTIONS <- "ppgp"
SEEDS <- 1L
kernel <- c("Gaussian", "matern_5_2", "matern_3_2", "exp")
product_kernel <- c(TRUE, FALSE)
PPGP_INV_GAMMA_INIT <- 1 / sqrt(D_K)  # valid for both modes
```

The runner visits the modes of each kernel in the order supplied. `PPGP_QK_NORM <- TRUE` normalizes each query and key within its head, dividing by the larger of its Euclidean norm and `PPGP_NORM_EPS` (default $10^{-8}$). The same kernel parameters apply to key–key and query–key pairs. The value projections are neither normalized nor rotated by the attention kernel.

| `kernel` | Correlation $c(d;\beta)$ |
| --- | --- |
| `"Gaussian"` | $\exp(-\beta d^2)$ |
| `"matern_5_2"` | $(1+s+s^2/3)\exp(-s)$ with $s=\sqrt{5}\,\beta d$ |
| `"matern_3_2"` | $(1+s)\exp(-s)$ with $s=\sqrt{3}\,\beta d$ |
| `"exp"` | $\exp(-\beta d)$ |

The isotropic mode uses Euclidean distance $d=\lVert x-y\rVert$ and one positive coefficient per head. Product mode uses $\prod_l c(|x_l-y_l|;\beta_l)$, with $D_K$ positive coefficients per head. Equal starting coefficients give the same Gaussian kernel in either mode up to rounding. The Matérn and exponential kernels use distance directly as in [Gu, Palomo and Berger (2019), Eq. (3) and Table 1](https://journal.r-project.org/articles/RJ-2019-011/). The C++ derivatives use a symmetric zero subgradient at zero distance for the exponential kernel.

- **Initialization.** For the Gaussian kernel $\beta=1/\gamma$. For the other kernels $\beta$ is an inverse range. `PPGP_BETA_INIT` overrides the default with a positive scalar or a vector of $D_K$ positive coefficients for a product kernel. In a mixed sweep, the vector applies only to products. When both settings are `NULL`, the fallback is $1/(2\sqrt{D_K})$. The model learns log coefficients and log nuggets using AdamW with `PPGP_LR` and `PPGP_WEIGHT_DECAY` (default 0).
- **Absolute positions.** The two plain variants use learned position embeddings. All ALiBi and RoPE methods omit them.
- **ALiBi.** Each PPGP ALiBi head multiplies both covariances by $\exp(-\beta_{{\rm time},h}|i-j|)$. `PPGP_ALIBI_BETA_INIT <- "geometric"` initializes rates $2^{-8h/H}$ for $h=1,\ldots,H$. At four heads the initial ranges are 4, 16, 64 and 256 tokens. `softmax_alibi` applies the corresponding bias to causal scores. By default all ALiBi methods learn their log slopes with the shared settings above.
- **RoPE.** Both rotary methods require even `D_K`. At zero-based position $i$, each query and key pair $l=1,\ldots,D_K/2$ rotates by $i\exp(a_h)\,b^{-2(l-1)/D_K}$ with `ROPE_BASE` $b=10000$. Rotation precedes PPGP normalization. Isotropic kernels are invariant to a common rotation. Product kernels can depend on both positions separately. Each $a_h$ starts at zero and is learned at `ROPE_SCALE_LR <- 5e-2` with AdamW and zero weight decay. Set `ROPE_TRAIN_SCALE <- FALSE` to keep the standard frequencies fixed.

## Parallel execution and memory

`run_parallel <- TRUE` uses a persistent C++ thread pool within the current model. `n_cores` reads `OWT_CPU_THREADS`, defaulting to 8 and capped at the logical CPU count when available. The count includes the calling thread. Set `run_parallel <- FALSE` for serial training.

- **Independent PPGP and softmax.** Each sequence–head pair is one attention task.
- **Projection and optimizer work.** The engine divides token operations into tiles and combines partial gradients in a fixed order. The exact 50,257-token output loss has eight tiles with the default `OUTPUT_TILE_TOKENS <- 256L`. Setting this to 128 gives 16 output tasks and increases partial-gradient storage. Keep the tile size fixed for comparisons across thread counts. AdamW splits large arrays into blocks, and Muon processes matrices in parallel.

`OWT_OUTPUT_BACKEND=auto` selects a recognized single-thread BLAS (Apple Accelerate, OpenBLAS, MKL or BLIS) when available and falls back to Eigen. The setting applies to every method. The C++ engine uses double precision for attention and its gradients. The supplied Muon Newton–Schulz setting uses float32.

**Optional training cache.** `PPGP_CACHE_MB` reads `OWT_PPGP_CACHE_MB` with a default of 256 MiB. The engine enables the optional cache when it fits the budget. Set it to zero to recompute the kernel intermediates in backward.

## Offline checks

After installing dependencies, run the tests without downloading OpenWebText.

```sh
Rscript R/check_openwebtext.R
```

The main test runs 27 configurations with synthetic tokens, serially and with up to four threads. It covers the three Softmax methods and all three PPGP methods with four kernels and two kernel settings. It checks normalized correlations and gradients, compares causal predictions with direct R solves for four heads with different parameters, and checks RoPE gradients, monitoring, checkpoint reloads and agreement between thread counts.

Run `Rscript R/check_alibi_rates.R` to verify matching log slope updates, weight decay and isolation of the other parameters under both optimizers. Run `Rscript R/check_ppgp_lr.R` to check general and GP schedules, parameter updates, gradient accumulation, GP and softmax ALiBi weight decay and backward compatibility.

Run `Rscript R/check_inv_gamma_init.R` to verify the log coefficients for all three PPGP methods, including scalar, vector and matrix starts and invalid inputs.

To compare one thread against the configured thread count, use

```sh
Rscript R/run_auto_blas.R --benchmark
```

The benchmark runs ten updates per method on synthetic tokens with the configured model dimensions, first context length, first kernel and mode, Muon and seed 2. Each of the six methods runs separately in the serial and threaded series. Timings include evaluation and checkpoint writes and exclude compilation. Test files are temporary.

## Monitoring and results

Runs save `metrics_<method>_seed_<seed>.csv`, `summary.json` and `final_stage_best.rds` in individual directories under `results_openwebtext/openwebtext/T256/`. For multiple runs, `results_openwebtext/openwebtext/summary.csv` gains one row after each run. The `metrics_file` column identifies each relative path. Later invocations receive numbered summaries and preserve earlier results.

| Metric | Default behavior |
| --- | --- |
| `train_batch_loss` | Every update, from the training forward pass. |
| `train_eval_loss` | Fixed training windows at step 0, every 50 updates and the last step. |
| `val_loss` | Fixed validation windows at step 0, every 10 updates and the last step. This loss selects the checkpoint. |

Skipped evaluations are blank. For full validation and test evaluation of the selected checkpoint, set `FULL_EVAL_SPLITS <- c("val", "test")`. To inspect a saved model in R, use

```r
source("R/run_evaluate_openwebtext.R")
p <- file.path("results_openwebtext", "openwebtext", "T256",
               "ppgp_muon_baseline_seed1_Gaussian_isotropic",
               "final_stage_best.rds")
readRDS(p)$model_config$inv_gamma_init  # rows are spatial coefficients and columns are heads
evaluate_openwebtext_checkpoint(p, splits = "val")
d <- learned_dynamics_openwebtext_checkpoint(p)

d$ppgp_kernel_hyper[[1]]$nugget  # first layer in head order
```

The resolved spatial coefficient matrix is saved in `summary.json` as `inv_gamma_init` and in the checkpoint as `model_config$inv_gamma_init`. Evaluation restores the trained parameters from the selected checkpoint.

In `summary.json`, `ppgp_kernel_hyper` and `best_ppgp_kernel_hyper` contain the final and validation-selected estimates by layer. The field `gamma` is the original isotropic Gaussian name for $1/\gamma$, and `beta` is its ALiBi rate when present. For other kernels, `beta` or `beta_1` through `beta_D_K` give the spatial coefficients and `time_beta` gives the ALiBi rate. For learned RoPE, `rope_log_scale` and `rope_frequency_multiplier` hold final values and `best_rope` holds the selected estimates.

### Plot validation loss

```sh
Rscript plot_validation_loss.R
```

The script writes `validation_loss_by_seed_lines.pdf` beside the script. It uses the latest numbered summary by default, supports subsets of methods and seeds, and can read `results_openwebtext.zip`. To select an earlier summary, set `Sys.setenv(OWT_PLOT_SUMMARY = "summary.csv")` before sourcing the script in R. Without a combined summary it can discover individual metrics files. For kernel, optimizer or context sweeps, select one configuration per method and seed in the indicated filter in `plot_validation_loss.R`.

The figure omits step 0 and uses recorded validation values every 100 steps. For short runs with fewer than two such measurements it uses all positive recorded validation steps. Color identifies the positional encoding. Softmax curves are solid and PPGP curves are dashed.

## Third-party notices

`src/gpt2_bpe_core.h` is a C++ port of the "gpt2" encoding of openai/tiktoken (version 0.14.0): its
pre-tokenization pattern `r50k_pat_str` and the byte-pair merge of `src/lib.rs`
(`_byte_pair_merge`, `byte_pair_encode`). tiktoken is distributed under the MIT License:

```
MIT License

Copyright (c) 2022 OpenAI, Shantanu Jain

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

`src/gpt2_unicode_tables.h` lists the code-point ranges of the Unicode letter (L), number (N) and
White_Space classes of the Unicode Character Database, version 16.0.0 (the version used by
tiktoken 0.14.0), generated by `tools/gen_unicode_tables.py` with the Python package
unicodedata2 16.0.0. The Unicode data are distributed under the Unicode License V3:

```
UNICODE LICENSE V3

COPYRIGHT AND PERMISSION NOTICE

Copyright © 1991-2024 Unicode, Inc.

NOTICE TO USER: Carefully read the following legal agreement. BY
DOWNLOADING, INSTALLING, COPYING OR OTHERWISE USING DATA FILES, AND/OR
SOFTWARE, YOU UNEQUIVOCALLY ACCEPT, AND AGREE TO BE BOUND BY, ALL OF THE
TERMS AND CONDITIONS OF THIS AGREEMENT. IF YOU DO NOT AGREE, DO NOT
DOWNLOAD, INSTALL, COPY, DISTRIBUTE OR USE THE DATA FILES OR SOFTWARE.

Permission is hereby granted, free of charge, to any person obtaining a
copy of data files and any associated documentation (the "Data Files") or
software and any associated documentation (the "Software") to deal in the
Data Files or Software without restriction, including without limitation
the rights to use, copy, modify, merge, publish, distribute, and/or sell
copies of the Data Files or Software, and to permit persons to whom the
Data Files or Software are furnished to do so, provided that either (a)
this copyright and permission notice appear with all copies of the Data
Files or Software, or (b) this copyright and permission notice appear in
associated Documentation.

THE DATA FILES AND SOFTWARE ARE PROVIDED "AS IS", WITHOUT WARRANTY OF ANY
KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT OF
THIRD PARTY RIGHTS.

IN NO EVENT SHALL THE COPYRIGHT HOLDER OR HOLDERS INCLUDED IN THIS NOTICE
BE LIABLE FOR ANY CLAIM, OR ANY SPECIAL INDIRECT OR CONSEQUENTIAL DAMAGES,
OR ANY DAMAGES WHATSOEVER RESULTING FROM LOSS OF USE, DATA OR PROFITS,
WHETHER IN AN ACTION OF CONTRACT, NEGLIGENCE OR OTHER TORTIOUS ACTION,
ARISING OUT OF OR IN CONNECTION WITH THE USE OR PERFORMANCE OF THE DATA
FILES OR SOFTWARE.

Except as contained in this notice, the name of a copyright holder shall
not be used in advertising or otherwise to promote the sale, use or other
dealings in these Data Files or Software without prior written
authorization of the copyright holder.
```

The data preparation in `R/data_openwebtext.R` follows `data/openwebtext/prepare.py` of
karpathy/nanoGPT, commit 3adf61e154c3fe3fca428ad6bc3818b27a3b8291 (tokenization with
`encode_ordinary` followed by the end-of-text token, uint16 token files, split seed 2357).
nanoGPT is distributed under the MIT License:

```
MIT License

Copyright (c) 2022 Andrej Karpathy

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

The package contains no data. On first use, `R/data_openwebtext.R` downloads the GPT-2 BPE files
`encoder.json` and `vocab.bpe` from OpenAI (https://openaipublic.blob.core.windows.net/gpt-2/encodings/main/,
the files of openai/gpt-2, which is distributed under a modified MIT License) and one parquet file of
the OpenWebText corpus (Skylion007/openwebtext on the Hugging Face hub, Aaron Gokaslan and Vanya
Cohen, 2019), which remain subject to their own terms.
