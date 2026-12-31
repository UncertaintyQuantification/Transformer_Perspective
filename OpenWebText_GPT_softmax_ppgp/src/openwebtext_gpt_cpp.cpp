// Torch-free GPT engine for GPT-2-tokenized OpenWebText (V = 50,257 tokens).
// Six variants of softmax and PPGP share n_head heads with query/key width d_k and value
// width d_v, so every mixer returns n_head * d_v features per token. Forward pass, exact
// backward pass, gradient accumulation, gradient clipping, AdamW and Muon run in C++
// (Rcpp + RcppEigen) in double precision. All PPGP variants use causal Cholesky solves.
// The file also holds the GPT-2 byte-level BPE tokenizer (gpt2_bpe_core.h) used to prepare
// the data.
//
// For one head, query position i and key positions j <= i:
//   softmax  y_i = sum_j softmax_j(q_i.k_j / sqrt(d_k)) v_j
//   softmax_alibi  y_i = sum_j softmax_j(q_i.k_j / sqrt(d_k) - beta_h (i - j)) v_j.
//            No absolute positions. Positive slopes can be learned or held fixed.
//   ppgp    y_i = r_i^T (K_1:i,1:i + nugget I)^(-1) V_1:i; isotropic or product kernel,
//           one Cholesky factor for all causal prefixes; analytic implicit backward.
//   ppgp_alibi  No absolute positions. Multiply both key and query-key covariances
//               by exp(-beta_h |i-j|).
//   softmax_rope and ppgp_rope  Rotate projected Q and K in adjacent pairs
//            per head, then run the softmax or PPGP kernel with no ALiBi term.
//            Per layer and head a single a scales every frequency by exp(a).
//            V is unchanged. There is no absolute position embedding.
//
// The output layer is tied to the token embedding. For a vocabulary of V tokens the
// softmax cross-entropy and its gradient are computed tile by tile in the forward
// pass, so no B x T x V logit tensor is ever stored.
//
// Threads take fixed token tiles (output_tile_tokens tunable) or (batch, head)
// pairs. The engine reduces tiles in a fixed order. An optional
// thread-safe BLAS runs with one internal thread per worker for the output products.
// No worker thread calls the R API.

// [[Rcpp::depends(RcppEigen)]]
// [[Rcpp::plugins(cpp14)]]
#define EIGEN_NO_DEBUG
#define EIGEN_DONT_PARALLELIZE
#include <RcppEigen.h>
#ifndef OWT_EIGEN_ONLY
#include <R_ext/BLAS.h>
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <exception>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using Mat = Eigen::MatrixXd;
using MatF = Eigen::MatrixXf;
using Vec = Eigen::VectorXd;
using Arr = Eigen::ArrayXd;
using MapM = Eigen::Map<Mat>;
using MapV = Eigen::Map<Vec>;
// Work buffers start at multiples of Eigen's packet alignment (64 bytes with AVX-512).
// Vectorized loops split an array into an unaligned head and aligned packets, so the
// order of a sum depends on the address of its first element. With aligned buffers
// that address depends only on the offset, so every engine instance (and every
// thread count) adds in the same order.
using DBuf = std::vector<double, Eigen::aligned_allocator<double>>;
using Eigen::Upper;

#include "ppgp_causal_core.h"
#include "gpt2_bpe_core.h"

namespace {

#ifdef OWT_EIGEN_ONLY
constexpr bool have_dgemm = false;
#else
constexpr bool have_dgemm = true;
#endif

const int MAX_TILES = 32;       // bounded partial-gradient storage
const int DEFAULT_TILE_TOKENS = 256;
const double LN_EPS = 1e-5;
// sqrt(1/2) and 2/sqrt(pi) as in math.h, whose constants not every compiler defines in strict C++14.
const double SQRT1_2 = 0.70710678118654752440;
const double TWO_OVER_SQRTPI = 1.12837916709551257390;
const double GELU_PDF_SCALE = TWO_OVER_SQRTPI * SQRT1_2 * 0.5;  // 1 / sqrt(2 pi), as torch

double seconds_since(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

void ensure(Mat& m, int r, int c) {
  if (m.rows() != r || m.cols() != c) m.resize(r, c);
}
void ensure(Arr& v, int n) {
  if (v.size() != n) v.resize(n);
}

// Persistent workers. run(tasks, f) calls f(task, worker) for every task once;
// tasks are claimed dynamically, but each task writes only its own outputs, so
// the assignment of tasks to workers never changes a result.
class Pool {
 public:
  explicit Pool(int n) { start(n); }
  ~Pool() { stop(); }
  int size() const { return n_; }
  void resize(int n) {
    if (n == n_) return;
    stop();
    start(n);
  }
  void run(int tasks, const std::function<void(int, int)>& f) {
    if (tasks <= 0) return;
    if (n_ == 1 || tasks == 1) {
      for (int i = 0; i < tasks; ++i) f(i, 0);
      return;
    }
    {
      std::lock_guard<std::mutex> lock(m_);
      job_ = &f;
      tasks_ = tasks;
      next_.store(0);
      pending_ = n_ - 1;
      error_ = nullptr;
      ++epoch_;
    }
    ready_.notify_all();
    work(0);
    std::unique_lock<std::mutex> lock(m_);
    finished_.wait(lock, [&] { return pending_ == 0; });
    job_ = nullptr;
    if (error_) std::rethrow_exception(error_);
  }

 private:
  void start(int n) {
    n_ = std::max(1, n);
    // Newly started workers begin with seen == 0. Never replay a previous job.
    epoch_ = 0;
    stopping_ = false;
    try {
      for (int id = 1; id < n_; ++id) threads_.emplace_back([this, id] { loop(id); });
    } catch (...) {
      stop();  // join any workers created before thread allocation failed
      throw;
    }
  }
  void stop() {
    {
      std::lock_guard<std::mutex> lock(m_);
      stopping_ = true;
    }
    ready_.notify_all();
    for (auto& t : threads_) t.join();
    threads_.clear();
    n_ = 1;
  }
  void work(int id) {
    for (;;) {
      const int i = next_.fetch_add(1);
      if (i >= tasks_) return;
      try {
        (*job_)(i, id);
      } catch (...) {
        std::lock_guard<std::mutex> lock(m_);
        if (!error_) error_ = std::current_exception();
        next_.store(tasks_);
      }
    }
  }
  void loop(int id) {
    std::size_t seen = 0;
    for (;;) {
      {
        std::unique_lock<std::mutex> lock(m_);
        ready_.wait(lock, [&] { return stopping_ || epoch_ != seen; });
        if (stopping_) return;
        seen = epoch_;
      }
      work(id);
      {
        std::lock_guard<std::mutex> lock(m_);
        if (--pending_ == 0) finished_.notify_one();
      }
    }
  }
  int n_ = 1;
  std::vector<std::thread> threads_;
  std::mutex m_;
  std::condition_variable ready_, finished_;
  const std::function<void(int, int)>* job_ = nullptr;
  std::atomic<int> next_{0};
  int tasks_ = 0;
  int pending_ = 0;
  std::size_t epoch_ = 0;
  bool stopping_ = false;
  std::exception_ptr error_;
};

enum Group { G_DECAY, G_NODECAY, G_MUON, G_TIME, G_PPGP, G_ROPE };
enum Attention { A_SOFTMAX, A_SOFTMAX_ALIBI, A_PPGP, A_PPGP_ALIBI };
const char* GROUP_NAMES[] = {"adamw_decay", "adamw_no_decay", "muon", "time_kernel_beta", "ppgp_kernel", "rope_log_scale"};

struct Param {
  std::string name;
  long off;
  int rows, cols;
  int group;
  bool trainable;
  bool tile_reduced;  // gradient is a sum over token tiles
  int time_row;       // row of log beta in a packed GP parameter matrix, -1 otherwise
};

struct LayerOff {
  long ln1_w = -1, ln1_b = -1, attn_w = -1, attn_b = -1, proj_w = -1, proj_b = -1;
  long ln2_w = -1, ln2_b = -1, fc_w = -1, fc_b = -1, mproj_w = -1, mproj_b = -1;
  long rope = -1;  // one log inverse positional scale per head
  long time = -1;                                             // softmax_alibi: log beta (n_head)
  long ppgp = -1;                                             // log spatial coefficients, optional log time decay, log nugget
};

// Activations of one block kept for the backward pass (features x tokens).
struct Layer {
  Mat xhat1, h1, qkv, y, xhat2, h2, u, cdf;
  Vec rstd1, rstd2;
  std::vector<ppgp_core::TrainCache> pg_cache;  // optional, indexed by sequence and head
  DBuf att;  // One attention buffer per sequence and head.
};

// Per-worker scratch, overwritten by every task.
struct Scratch {
  Mat a, b, q, k, v, o, g, dq, dk, dv, t1, t2;
  Arr rlag;  // softmax_alibi: rlag[k] = N - 1 - k
  ppgp_core::Work ppgp;
};

class Engine {
 public:
  // Across H heads, QK = H * Dk and Y = H * Dv. Q is the combined QKV width.
  int V, Tmax, NL, H, C, Dk, Dv, QK, Y, Q, attention;
  bool bias;
  std::atomic<size_t> chol_count{0}; // actual factorizations in the most recent forward
  int ppgp_rows = 0;  // log parameters per head, zero for other mixers
  bool ppgp_norm, ppgp_product=false;
  int ppgp_m=0; // one shared coefficient or one per coordinate
  ppgp_core::Family family=ppgp_core::Family::Gaussian;
  std::vector<ppgp_core::Spatial> spatial;  // only for the additional kernels
  // Read-only during the worker passes. Fixed RoPE shares a single table.
  // Learned RoPE shares each (layer, head) table across all sequences and Q/K.
  bool rotary = false, train_rope_scale = false;
  double rope_lr = 0.0;
  DBuf rope_base_freq, rope_freq, rope_cached_a, rope_table;
  bool use_blas = false, ppgp_skip_zeros = true;
  double ppgp_cache_mb = 256.0;  // cap on the extra forward intermediates only
  double ppgp_eps, ppgp_lr, ppgp_wd;
  // Optimizers.
  bool muon;
  double adamw_lr, beta1, beta2, adamw_eps, weight_decay, muon_lr, muon_momentum;
  double grad_clip;
  double time_lr, time_wd;  // AdamW rate and weight decay of temporal ALiBi log beta
  int ns_steps;
  bool ns_float32;
  // Parameters, gradients and optimizer states share one layout.
  std::vector<Param> params;
  long P = 0;
  std::vector<LayerOff> lo;
  long off_wte = -1, off_wpe = -1, off_lnf_w = -1, off_lnf_b = -1;
  Vec theta, grad, adam_m, adam_v, muon_buf;
  Vec grad_acc;  // gradient accumulation over micro-batches
  long step_count = 0;
  Pool pool;
  // Workspace for the current batch shape.
  int B = 0, T = 0, n = 0, ntiles = 0, tile = 0, output_tile_tokens = DEFAULT_TILE_TOKENS;
  bool ws_train = false;
  std::vector<int> tok, tgt;
  std::vector<Layer> layers;
  Mat xs, dxs, dy, dqkv, xhatf, hf, dhf;
  Vec rstdf;
  DBuf loss_part, gpart, bhpart;
  std::vector<Scratch> scratch;
  // A logit tile can exceed 98 MiB. Keep at most one buffer per active
  // output task, even when different threads claim tiles on later updates.
  std::vector<Mat> logit_buffers;
  std::vector<std::pair<long, long>> reduce_chunks;
  bool no_targets = false;

  explicit Engine(const Rcpp::List& cfg) : pool(1) {
    V = Rcpp::as<int>(cfg["vocab_size"]);
    Tmax = Rcpp::as<int>(cfg["block_size"]);
    NL = Rcpp::as<int>(cfg["n_layer"]);
    H = Rcpp::as<int>(cfg["n_head"]);
    C = Rcpp::as<int>(cfg["n_embd"]);
    Dk = Rcpp::as<int>(cfg["d_k"]);
    Dv = Rcpp::as<int>(cfg["d_v"]);
    bias = Rcpp::as<bool>(cfg["bias"]);
    // Config optional for compatibility with older R wrappers.
    if (cfg.containsElementNamed("output_tile_tokens"))
      output_tile_tokens = Rcpp::as<int>(cfg["output_tile_tokens"]);
    if (output_tile_tokens < 32 || output_tile_tokens > 2048)
      throw std::invalid_argument("output_tile_tokens must lie in [32,2048]");
    const std::string att = Rcpp::as<std::string>(cfg["attention"]);
    // RoPE is a change of coordinates before attention. Reuse the original
    // solvers and optimized attention backward passes without a slope.
    rotary = att == "softmax_rope" || att == "ppgp_rope";
    if (att == "softmax" || att == "softmax_rope") attention = A_SOFTMAX;
    else if (att == "softmax_alibi") attention = A_SOFTMAX_ALIBI;
    else if (att == "ppgp" || att == "ppgp_rope") attention = A_PPGP;
    else if (att == "ppgp_alibi") attention = A_PPGP_ALIBI;
    else throw std::invalid_argument("Unknown attention " + att);
    if (cfg.containsElementNamed("use_blas")) use_blas = Rcpp::as<bool>(cfg["use_blas"]);
    if (use_blas && !have_dgemm)
      throw std::invalid_argument("This build does not have BLAS support");
    if (cfg.containsElementNamed("ppgp_skip_zeros"))
      ppgp_skip_zeros = Rcpp::as<bool>(cfg["ppgp_skip_zeros"]);
    if (cfg.containsElementNamed("ppgp_cache_mb"))
      ppgp_cache_mb = Rcpp::as<double>(cfg["ppgp_cache_mb"]);
    if (!std::isfinite(ppgp_cache_mb) || ppgp_cache_mb < 0)
      throw std::invalid_argument("ppgp_cache_mb must be finite and nonnegative");
    if (V < 2) throw std::invalid_argument("vocab_size must be at least 2");
    if (H < 1 || Dk < 1 || Dv < 1 || C < 1 || NL < 1 || Tmax < 1)
      throw std::invalid_argument("n_head, d_k, d_v, n_embd, n_layer and block_size must be positive");
    if (attention == A_PPGP || attention == A_PPGP_ALIBI) {
      using ppgp_core::Family;
      const std::string name=cfg.containsElementNamed("ppgp_kernel") ?
        Rcpp::as<std::string>(cfg["ppgp_kernel"]) : "Gaussian";
      if (name=="matern_5_2") family=Family::Matern52;
      else if (name=="matern_3_2") family=Family::Matern32;
      else if (name=="exp") family=Family::Exponential;
      else if (name!="Gaussian") throw std::invalid_argument("Unknown PPGP kernel");
      ppgp_product=cfg.containsElementNamed("ppgp_product_kernel") &&
        Rcpp::as<bool>(cfg["ppgp_product_kernel"]);
      ppgp_m=ppgp_product ? Dk : 1;
      ppgp_rows=ppgp_m + (attention==A_PPGP_ALIBI ? 2 : 1);
      if (ppgp_product || family!=Family::Gaussian) spatial.resize((size_t)NL*H);
    }
    if (rotary) {
      if (Dk % 2 != 0) throw std::invalid_argument("RoPE requires even d_k per head");
      const double base = Rcpp::as<double>(cfg["rope_base"]);
      if (!std::isfinite(base) || base <= 1.0)
        throw std::invalid_argument("rope_base must be finite and greater than 1");
      train_rope_scale = cfg.containsElementNamed("rope_train_scale") && Rcpp::as<bool>(cfg["rope_train_scale"]);
      if (train_rope_scale) {
        rope_lr = Rcpp::as<double>(cfg["rope_scale_lr"]);
        if (!(rope_lr > 0.0) || !std::isfinite(rope_lr))
          throw std::invalid_argument("rope_scale_lr must be positive and finite");
      }
      const size_t tables = train_rope_scale ? (size_t)NL * H : 1;
      if (tables > rope_table.max_size() / Tmax / Dk)
        throw std::length_error("RoPE table exceeds the available index range");
      rope_table.resize(tables * Tmax * Dk);
      rope_base_freq.resize(Dk / 2);
      rope_freq.resize(tables * (Dk / 2));
      rope_cached_a.assign(tables, std::numeric_limits<double>::quiet_NaN());
      for (int c = 0; c < Dk; c += 2)
        rope_base_freq[c / 2] = std::pow(base, -double(c) / Dk);
      if (!train_rope_scale) fill_rope_table(0, 0.0);
    }
    QK = H * Dk;
    Y = H * Dv;
    Q = 2 * QK + Y;
    ppgp_norm = Rcpp::as<bool>(cfg["ppgp_qk_norm"]);
    ppgp_eps = Rcpp::as<double>(cfg["ppgp_norm_eps"]);
    ppgp_lr = Rcpp::as<double>(cfg["ppgp_lr"]);
    ppgp_wd = cfg.containsElementNamed("ppgp_weight_decay") ?
      Rcpp::as<double>(cfg["ppgp_weight_decay"]) : 0.0;
    if (!std::isfinite(ppgp_wd) || ppgp_wd < 0.0)
      throw std::invalid_argument("PPGP weight decay must be finite and nonnegative");
    if (!(ppgp_eps>0.0) || !(ppgp_lr>0.0)) throw std::invalid_argument("Invalid PPGP normalization epsilon or learning rate");
    muon = Rcpp::as<std::string>(cfg["optimizer"]) == "muon";
    adamw_lr = Rcpp::as<double>(cfg["adamw_lr"]);
    beta1 = Rcpp::as<double>(cfg["beta1"]);
    beta2 = Rcpp::as<double>(cfg["beta2"]);
    adamw_eps = Rcpp::as<double>(cfg["adamw_eps"]);
    weight_decay = Rcpp::as<double>(cfg["weight_decay"]);
    muon_lr = Rcpp::as<double>(cfg["muon_lr"]);
    muon_momentum = Rcpp::as<double>(cfg["muon_momentum"]);
    ns_steps = Rcpp::as<int>(cfg["muon_ns_steps"]);
    std::string ns = Rcpp::as<std::string>(cfg["muon_ns_dtype"]);
    if (ns != "float32" && ns != "float64") throw std::invalid_argument("muon_ns_dtype must be float32 or float64");
    ns_float32 = ns == "float32";
    grad_clip = Rcpp::as<double>(cfg["grad_clip"]);
    time_lr = Rcpp::as<double>(cfg["time_kernel_beta_lr"]);
    time_wd = Rcpp::as<double>(cfg["time_kernel_weight_decay"]);
    const bool use_positions = (att == "softmax" || att == "ppgp");
    build(Rcpp::as<bool>(cfg["train_time_beta"]), use_positions);
    theta = Vec::Zero(P);
    grad = Vec::Zero(P);
    adam_m = Vec::Zero(P);
    adam_v = Vec::Zero(P);
    muon_buf = Vec::Zero(P);
    Eigen::initParallel();
    set_threads(Rcpp::as<int>(cfg["threads"]));
  }

  void set_threads(int threads) {
    pool.resize(std::max(1, threads));
    scratch.resize(pool.size());
    logit_buffers.resize(std::min(pool.size(), ntiles));
  }

  long add(const std::string& name, int rows, int cols, int group, bool trainable, bool tile_reduced) {
    params.push_back({name, P, rows, cols, group, trainable, tile_reduced, -1});
    P += (long)rows * cols;
    return params.back().off;
  }

  // Preserve the checkpoint order within each block, including any kernel
  // parameters after the MLP.
  void build(bool train_time, bool use_positions) {
    const int matrix_group = muon ? G_MUON : G_DECAY;
    off_wte = add("transformer.wte.weight", V, C, G_DECAY, true, true);
    if (use_positions) off_wpe = add("transformer.wpe.weight", Tmax, C, G_DECAY, true, false);
    lo.resize(NL);
    for (int l = 0; l < NL; ++l) {
      const std::string p = "transformer.h." + std::to_string(l) + ".";
      LayerOff& o = lo[l];
      o.ln1_w = add(p + "ln_1.weight", C, 1, G_NODECAY, true, true);
      if (bias) o.ln1_b = add(p + "ln_1.bias", C, 1, G_NODECAY, true, true);
      o.attn_w = add(p + "attn.c_attn.weight", Q, C, matrix_group, true, true);
      if (bias) o.attn_b = add(p + "attn.c_attn.bias", Q, 1, G_NODECAY, true, true);
      o.proj_w = add(p + "attn.c_proj.weight", C, Y, matrix_group, true, true);
      if (bias) o.proj_b = add(p + "attn.c_proj.bias", C, 1, G_NODECAY, true, true);
      o.ln2_w = add(p + "ln_2.weight", C, 1, G_NODECAY, true, true);
      if (bias) o.ln2_b = add(p + "ln_2.bias", C, 1, G_NODECAY, true, true);
      o.fc_w = add(p + "mlp.c_fc.weight", 4 * C, C, matrix_group, true, true);
      if (bias) o.fc_b = add(p + "mlp.c_fc.bias", 4 * C, 1, G_NODECAY, true, true);
      o.mproj_w = add(p + "mlp.c_proj.weight", C, 4 * C, matrix_group, true, true);
      if (bias) o.mproj_b = add(p + "mlp.c_proj.bias", C, 1, G_NODECAY, true, true);
      if (attention == A_SOFTMAX_ALIBI) o.time = add(p + "attn.time_kernel_log_beta", H, 1, G_TIME, train_time, false);
      if (ppgp_rows) {
        o.ppgp = add(p + "attn.ppgp_log_hyper", ppgp_rows, H, G_PPGP, true, false);
        // Keep the checkpoint layout. Each column contains spatial rates,
        // optional log time beta, then the nugget for independent heads.
        if (attention == A_PPGP_ALIBI) params.back().time_row = ppgp_m;
      }
      if (train_rope_scale)
        o.rope = add(p + "attn.rope_log_scale", H, 1, G_ROPE, true, true);
    }
    off_lnf_w = add("transformer.ln_f.weight", C, 1, G_NODECAY, true, true);
    if (bias) off_lnf_b = add("transformer.ln_f.bias", C, 1, G_NODECAY, true, true);
    // Fixed chunks of the tile-reduced gradient entries.
    const long CH = 4096;
    for (const Param& p : params) {
      if (!p.tile_reduced) continue;
      const long len = (long)p.rows * p.cols;
      for (long s = 0; s < len; s += CH) reduce_chunks.push_back({p.off + s, std::min(CH, len - s)});
    }
  }

  // Attention cache of one (batch, head) pair in training.
  long att_size() const { return (long)T * T; }
  double* att_ptr(int l, int bh) { return layers[l].att.data() + (size_t)bh * att_size(); }
  int bh_width() const { return ppgp_rows ? ppgp_rows : 1; }
  int attention_tasks() const { return B * H; }

  void prepare(int b, int t, bool train) {
    if (t < 1 || t > Tmax) throw std::invalid_argument("Sequence length must be between 1 and block_size");
    if (b < 1) throw std::invalid_argument("Batch size must be positive");
    if (b > std::numeric_limits<int>::max() / t || b > std::numeric_limits<int>::max() / H)
      throw std::invalid_argument("Batch shape exceeds engine indexing limits");
    if (b != B || t != T) {
      B = b;
      T = t;
      n = B * T;
      ntiles = std::min(MAX_TILES, 1 + (n - 1) / output_tile_tokens);
      tile = 1 + (n - 1) / ntiles;
      ntiles = 1 + (n - 1) / tile;
      // Drop shape-specific caches, including their factor tags, before resizing.
      layers.clear();
      layers.resize(NL);
      for (Layer& L : layers) {
        L.xhat1.resize(C, n); L.h1.resize(C, n); L.qkv.resize(Q, n); L.y.resize(Y, n);
        L.xhat2.resize(C, n); L.h2.resize(C, n); L.u.resize(4 * C, n); L.cdf.resize(4 * C, n);
        L.rstd1.resize(n); L.rstd2.resize(n);
      }
      xs.resize(C, n); xhatf.resize(C, n); hf.resize(C, n); rstdf.resize(n);
      logit_buffers.resize(std::min(pool.size(), ntiles));
      loss_part.assign(ntiles, 0.0);
      ws_train = false;
      dxs.resize(0, 0); dy.resize(0, 0); dqkv.resize(0, 0); dhf.resize(0, 0);
      gpart.clear(); gpart.shrink_to_fit(); bhpart.clear();
    }
    if (train && !ws_train) {
      // Shape-dependent storage is allocated only for training. Workers write to
      // distinct entries, which persist across steps and are refilled every pass.
      const double per_head = (spatial.empty() ? 2.0 : 1.0)*T*T + 0.5*T*(T+1.0) + double(T)*Dv;
      const bool cache = ppgp_rows &&
        sizeof(double)*per_head*NL*B*H <= ppgp_cache_mb*1048576.0;
      for (Layer& L : layers) {
        L.att.assign((size_t)B * H * att_size(), 0.0);
        if (cache) L.pg_cache.resize((size_t)B * H);
      }
      dxs.resize(C, n); dy.resize(Y, n); dqkv.resize(Q, n); dhf.resize(C, n);
      gpart.assign((size_t)ntiles * P, 0.0);
      bhpart.assign((size_t)NL * B * H * bh_width(), 0.0);
      ws_train = true;
    }
  }

  // ---------------------------------------------------------------- helpers
  MapM W(long off, int r, int c) { return MapM(theta.data() + off, r, c); }
  MapV Vb(long off, int len) { return MapV(theta.data() + off, len); }
  MapM GPm(int t, long off, int r, int c) { return MapM(gpart.data() + (size_t)t * P + off, r, c); }
  MapV GPv(int t, long off, int len) { return MapV(gpart.data() + (size_t)t * P + off, len); }

  // Rows [row0, row0 + width) of a features x tokens buffer for sequence b,
  // as a tokens x width matrix, and back.
  void gather(const Mat& buf, int b, int row0, int width, Mat& out) const {
    const int ld = (int)buf.rows();
    ensure(out, T, width);
    for (int t = 0; t < T; ++t) {
      const double* col = buf.data() + (size_t)(b * T + t) * ld + row0;
      for (int w = 0; w < width; ++w) out(t, w) = col[w];
    }
  }
  void scatter(Mat& buf, int b, int row0, int width, const Mat& in) const {
    const int ld = (int)buf.rows();
    for (int t = 0; t < T; ++t) {
      double* col = buf.data() + (size_t)(b * T + t) * ld + row0;
      for (int w = 0; w < width; ++w) col[w] = in(t, w);
    }
  }

  void ln_forward(const double* x, int nt, long w_off, long b_off, double* xhat, double* rstd, double* h) const {
    const double* w = theta.data() + w_off;
    const double* bb = b_off >= 0 ? theta.data() + b_off : nullptr;
    for (int j = 0; j < nt; ++j) {
      const double* xj = x + (size_t)j * C;
      double mean = 0.0;
      for (int c = 0; c < C; ++c) mean += xj[c];
      mean /= C;
      double var = 0.0;
      for (int c = 0; c < C; ++c) {
        const double d = xj[c] - mean;
        var += d * d;
      }
      var /= C;
      const double r = 1.0 / std::sqrt(var + LN_EPS);
      rstd[j] = r;
      double* xh = xhat + (size_t)j * C;
      double* hj = h + (size_t)j * C;
      for (int c = 0; c < C; ++c) {
        xh[c] = (xj[c] - mean) * r;
        hj[c] = bb ? xh[c] * w[c] + bb[c] : xh[c] * w[c];
      }
    }
  }
  // dx += LayerNorm backward; gw, gb (may be null) receive the tile sums.
  void ln_backward(const double* dh, const double* xhat, const double* rstd, int nt, long w_off, double* dx,
                   double* gw, double* gb) const {
    const double* w = theta.data() + w_off;
    std::fill(gw, gw + C, 0.0);
    if (gb) std::fill(gb, gb + C, 0.0);
    for (int j = 0; j < nt; ++j) {
      const double* d = dh + (size_t)j * C;
      const double* xh = xhat + (size_t)j * C;
      double m1 = 0.0, m2 = 0.0;
      for (int c = 0; c < C; ++c) {
        gw[c] += d[c] * xh[c];
        if (gb) gb[c] += d[c];
        const double g = d[c] * w[c];
        m1 += g;
        m2 += g * xh[c];
      }
      m1 /= C;
      m2 /= C;
      const double r = rstd[j];
      double* o = dx + (size_t)j * C;
      for (int c = 0; c < C; ++c) o[c] += r * (d[c] * w[c] - m1 - xh[c] * m2);
    }
  }

  void tile_range(int t, int& c0, int& nt) const {
    c0 = t * tile;
    nt = std::min(n, c0 + tile) - c0;
  }

  // ---------------------------------------------------------------- forward tiles
  void tile_embed(int t) {
    int c0, nt;
    tile_range(t, c0, nt);
    // One branch per tile. ALiBi and RoPE read only the tied token embedding.
    if (off_wpe < 0) {
      for (int j = c0; j < c0 + nt; ++j) {
        const long k = off_wte + tok[j];
        double* x = xs.data() + (size_t)j * C;
        for (int c = 0; c < C; ++c) x[c] = theta[k + (long)c * V];
      }
      return;
    }
    for (int j = c0; j < c0 + nt; ++j) {
      const int p = j % T, k = tok[j];
      double* x = xs.data() + (size_t)j * C;
      for (int c = 0; c < C; ++c) x[c] = theta[off_wte + k + (long)c * V] + theta[off_wpe + p + (long)c * Tmax];
    }
  }
  // Update each table once when its log inverse scale changes. Checking the
  // actual parameter also handles checkpoint restores and repeated evaluations.
  void fill_rope_table(size_t id, double a) {
    if (a == rope_cached_a[id]) return;
    const double scale = std::exp(a);
    if (!(scale > 0.0) || !std::isfinite(scale) ||
        !std::isfinite((Tmax - 1) * scale) || scale * rope_base_freq.back() == 0.0)
      throw std::runtime_error("RoPE frequency out of range. Check the log scale and rope_scale_lr.");
    double* freq = rope_freq.data() + id * (Dk / 2);
    double* phase = rope_table.data() + id * Tmax * Dk;
    for (int r = 0; r < Dk / 2; ++r) freq[r] = scale * rope_base_freq[r];
    for (int i = 0; i < Tmax; ++i, phase += Dk)
      for (int c = 0; c < Dk; c += 2) {
        const double angle = i * freq[c / 2];
        phase[c] = std::cos(angle);
        phase[c + 1] = std::sin(angle);
      }
    rope_cached_a[id] = a;
  }

  // A tile can span multiple sequences. Reset the position at each boundary.
  // Before applying the transpose rotation to dQ,dK, use the saved rotated
  // pair (x', y') to accumulate dL/da = angle * (x' * gy - y' * gx).
  // Each tile writes a private gradient. The usual tile reduction sums it.
  template<bool Backward>
  void rotate_qk(double* token, int l, int first, int count, double* da = nullptr) const {
    if (da) std::fill_n(da, H, 0.0);
    int pos = first % T;
    for (int j = 0; j < count; ++j, token += Q) {
      for (int h = 0; h < H; ++h) {
        const size_t id = train_rope_scale ? (size_t)l * H + h : 0;
        const double* phase = rope_table.data() + (id * Tmax + pos) * Dk;
        double* q = token + h * Dk;
        double* k = q + QK;
        if (Backward && da && pos != 0) {
          const double* rq = layers[l].qkv.data() + (size_t)(first + j) * Q + h * Dk;
          const double* rk = rq + QK;
          const double* freq = rope_freq.data() + id * (Dk / 2);
          double sum = 0.0;
          for (int c = 0; c < Dk; c += 2)
            sum += (pos * freq[c / 2]) * ((rq[c]*q[c+1] - rq[c+1]*q[c]) +
                                           (rk[c]*k[c+1] - rk[c+1]*k[c]));
          da[h] += sum;
        }
        for (int c = 0; c < Dk; c += 2) {
          const double co = phase[c], si = Backward ? -phase[c+1] : phase[c+1];
          const double qx = q[c], qy = q[c+1], kx = k[c], ky = k[c+1];
          q[c]   = co*qx - si*qy;
          q[c+1] = si*qx + co*qy;
          k[c]   = co*kx - si*ky;
          k[c+1] = si*kx + co*ky;
        }
      }
      if (++pos == T) pos = 0;
    }
  }

  void tile_attn_in(int l, int t) {
    int c0, nt;
    tile_range(t, c0, nt);
    Layer& L = layers[l];
    const LayerOff& o = lo[l];
    ln_forward(xs.data() + (size_t)c0 * C, nt, o.ln1_w, o.ln1_b, L.xhat1.data() + (size_t)c0 * C,
               L.rstd1.data() + c0, L.h1.data() + (size_t)c0 * C);
    MapM h1(L.h1.data() + (size_t)c0 * C, C, nt);
    MapM qkv(L.qkv.data() + (size_t)c0 * Q, Q, nt);
    qkv.noalias() = W(o.attn_w, Q, C) * h1;
    if (o.attn_b >= 0) qkv.colwise() += Vb(o.attn_b, Q);
    if (rotary) rotate_qk<false>(qkv.data(), l, c0, nt);
  }
  void tile_block_out(int l, int t, int tid) {
    int c0, nt;
    tile_range(t, c0, nt);
    Layer& L = layers[l];
    const LayerOff& o = lo[l];
    Scratch& s = scratch[tid];
    MapM x(xs.data() + (size_t)c0 * C, C, nt);
    MapM y(L.y.data() + (size_t)c0 * Y, Y, nt);
    ensure(s.t1, 4 * C, tile);
    MapM tmp(s.t1.data(), C, nt);
    tmp.noalias() = W(o.proj_w, C, Y) * y;
    if (o.proj_b >= 0) tmp.colwise() += Vb(o.proj_b, C);
    x += tmp;
    ln_forward(x.data(), nt, o.ln2_w, o.ln2_b, L.xhat2.data() + (size_t)c0 * C, L.rstd2.data() + c0,
               L.h2.data() + (size_t)c0 * C);
    MapM h2(L.h2.data() + (size_t)c0 * C, C, nt);
    MapM u(L.u.data() + (size_t)c0 * 4 * C, 4 * C, nt);
    MapM cdf(L.cdf.data() + (size_t)c0 * 4 * C, 4 * C, nt);
    u.noalias() = W(o.fc_w, 4 * C, C) * h2;
    if (o.fc_b >= 0) u.colwise() += Vb(o.fc_b, 4 * C);
    MapM g(s.t1.data(), 4 * C, nt);
    const long len = (long)4 * C * nt;
    for (long i = 0; i < len; ++i) {
      const double ui = u.data()[i];
      const double ci = 0.5 * (1.0 + std::erf(ui * SQRT1_2));
      cdf.data()[i] = ci;
      g.data()[i] = ui * ci;
    }
    ensure(s.t2, C, tile);
    MapM tmp2(s.t2.data(), C, nt);
    tmp2.noalias() = W(o.mproj_w, C, 4 * C) * g;
    if (o.mproj_b >= 0) tmp2.colwise() += Vb(o.mproj_b, C);
    x += tmp2;
  }
  // Final LayerNorm, tied output layer and mean cross-entropy over the n tokens.
  // In training the gradient of the tile's logits, softmax / n - onehot / n, is
  // formed in place and pushed through the output layer at once: the tile's part of
  // the output-weight gradient and the gradient of the final LayerNorm output.
  void tile_final(int t, int tid, bool train) {
    int c0, nt;
    tile_range(t, c0, nt);
    ln_forward(xs.data() + (size_t)c0 * C, nt, off_lnf_w, off_lnf_b, xhatf.data() + (size_t)c0 * C,
               rstdf.data() + c0, hf.data() + (size_t)c0 * C);
    if (no_targets) return;
    MapM h(hf.data() + (size_t)c0 * C, C, nt);
    // With fewer tiles than threads, each tile owns a buffer. Otherwise
    // a worker reuses one private buffer for all the tiles it processes.
    Mat& buffer = logit_buffers[ntiles < pool.size() ? t : tid];
    ensure(buffer, V, tile);
    MapM logits(buffer.data(), V, nt);
    // E is V x C in column-major order. Use the actual tile width, including
    // any short last tile. All three products overwrite their destinations.
#ifndef OWT_EIGEN_ONLY
    const double one = 1.0, zero = 0.0;
    const double* E = theta.data() + off_wte;
    if (use_blas)
      F77_CALL(dgemm)("N", "N", &V, &nt, &C, &one, E, &V, h.data(), &C,
                      &zero, logits.data(), &V FCONE FCONE);
    else
#endif
      logits.noalias() = W(off_wte, V, C) * h;
    double loss = 0.0;
    const double inv_n = 1.0 / n;
    for (int j = 0; j < nt; ++j) {
      auto col = logits.col(j).array();
      const int y = tgt[c0 + j];
      const double m = col.maxCoeff();
      const double ly = col(y);
      col = (col - m).exp();
      const double sum = col.sum();
      loss += m + std::log(sum) - ly;
      if (train) {
        col *= inv_n / sum;
        col(y) -= inv_n;
      }
    }
    loss_part[t] = loss;
    if (train) {
      MapM dw = GPm(t, off_wte, V, C);
      MapM dh(dhf.data() + (size_t)c0 * C, C, nt);
#ifndef OWT_EIGEN_ONLY
      if (use_blas) {
        // logits now contains G. Compute dE = G h^T and dh = E^T G.
        F77_CALL(dgemm)("N", "T", &V, &C, &nt, &one, logits.data(), &V, h.data(), &C,
                        &zero, dw.data(), &V FCONE FCONE);
        F77_CALL(dgemm)("T", "N", &C, &nt, &V, &one, E, &V, logits.data(), &V,
                        &zero, dh.data(), &C FCONE FCONE);
        return;
      }
#endif
      dw.noalias() = logits * h.transpose();
      dh.noalias() = W(off_wte, V, C).transpose() * logits;
    }
  }

  // ---------------------------------------------------------------- backward tiles
  void tile_final_bwd(int t, int) {
    int c0, nt;
    tile_range(t, c0, nt);
    MapM dx(dxs.data() + (size_t)c0 * C, C, nt);
    dx.setZero();
    ln_backward(dhf.data() + (size_t)c0 * C, xhatf.data() + (size_t)c0 * C, rstdf.data() + c0, nt, off_lnf_w,
                dx.data(), gpart.data() + (size_t)t * P + off_lnf_w,
                off_lnf_b >= 0 ? gpart.data() + (size_t)t * P + off_lnf_b : nullptr);
  }
  void tile_block_out_bwd(int l, int t, int tid) {
    int c0, nt;
    tile_range(t, c0, nt);
    Layer& L = layers[l];
    const LayerOff& o = lo[l];
    Scratch& s = scratch[tid];
    MapM dx(dxs.data() + (size_t)c0 * C, C, nt);
    MapM u(L.u.data() + (size_t)c0 * 4 * C, 4 * C, nt);
    MapM cdf(L.cdf.data() + (size_t)c0 * 4 * C, 4 * C, nt);
    ensure(s.t1, 4 * C, tile);
    MapM g(s.t1.data(), 4 * C, nt);
    g.array() = u.array() * cdf.array();
    GPm(t, o.mproj_w, C, 4 * C).noalias() = dx * g.transpose();
    if (o.mproj_b >= 0) GPv(t, o.mproj_b, C) = dx.rowwise().sum();
    MapM dg(s.t1.data(), 4 * C, nt);  // g is no longer needed
    dg.noalias() = W(o.mproj_w, C, 4 * C).transpose() * dx;
    const long len = (long)4 * C * nt;
    for (long i = 0; i < len; ++i) {
      const double ui = u.data()[i];
      const double pdf = std::exp(-0.5 * ui * ui) * GELU_PDF_SCALE;
      dg.data()[i] *= cdf.data()[i] + ui * pdf;
    }
    MapM h2(L.h2.data() + (size_t)c0 * C, C, nt);
    GPm(t, o.fc_w, 4 * C, C).noalias() = dg * h2.transpose();
    if (o.fc_b >= 0) GPv(t, o.fc_b, 4 * C) = dg.rowwise().sum();
    ensure(s.t2, C, tile);
    MapM dh2(s.t2.data(), C, nt);
    dh2.noalias() = W(o.fc_w, 4 * C, C).transpose() * dg;
    ln_backward(dh2.data(), L.xhat2.data() + (size_t)c0 * C, L.rstd2.data() + c0, nt, o.ln2_w, dx.data(),
                gpart.data() + (size_t)t * P + o.ln2_w,
                o.ln2_b >= 0 ? gpart.data() + (size_t)t * P + o.ln2_b : nullptr);
    MapM y(L.y.data() + (size_t)c0 * Y, Y, nt);
    GPm(t, o.proj_w, C, Y).noalias() = dx * y.transpose();
    if (o.proj_b >= 0) GPv(t, o.proj_b, C) = dx.rowwise().sum();
    MapM dyt(dy.data() + (size_t)c0 * Y, Y, nt);
    dyt.noalias() = W(o.proj_w, C, Y).transpose() * dx;
  }
  void tile_attn_in_bwd(int l, int t, int tid) {
    int c0, nt;
    tile_range(t, c0, nt);
    Layer& L = layers[l];
    const LayerOff& o = lo[l];
    Scratch& s = scratch[tid];
    MapM dq(dqkv.data() + (size_t)c0 * Q, Q, nt);
    MapM h1(L.h1.data() + (size_t)c0 * C, C, nt);
    ensure(s.t2, C, tile);
    MapM dh1(s.t2.data(), C, nt);
    if (rotary) {
      double* da = train_rope_scale ? gpart.data() + (size_t)t * P + o.rope : nullptr;
      rotate_qk<true>(dq.data(), l, c0, nt, da);
    }
    GPm(t, o.attn_w, Q, C).noalias() = dq * h1.transpose();
    if (o.attn_b >= 0) GPv(t, o.attn_b, Q) = dq.rowwise().sum();
    dh1.noalias() = W(o.attn_w, Q, C).transpose() * dq;
    MapM dx(dxs.data() + (size_t)c0 * C, C, nt);
    ln_backward(dh1.data(), L.xhat1.data() + (size_t)c0 * C, L.rstd1.data() + c0, nt, o.ln1_w, dx.data(),
                gpart.data() + (size_t)t * P + o.ln1_w,
                o.ln1_b >= 0 ? gpart.data() + (size_t)t * P + o.ln1_b : nullptr);
  }

  // ---------------------------------------------------------------- softmax (and softmax_alibi)
  // softmax_alibi subtracts beta_h (i - j) from the scaled score of query i and key j:
  // rlag.segment(N - 1 - i, i + 1) holds the lags i, i - 1, ..., 0 of the keys j = 0, ..., i.
  void lag_table(Scratch& s, int N) const {
    ensure(s.rlag, N);
    for (int k = 0; k < N; ++k) s.rlag[k] = N - 1 - k;
  }
  void softmax_head(int l, int bh, int tid, bool train) {
    const int b = bh / H, h = bh % H, N = T;
    Scratch& s = scratch[tid];
    Layer& L = layers[l];
    gather(L.qkv, b, h * Dk, Dk, s.q);
    gather(L.qkv, b, QK + h * Dk, Dk, s.k);
    gather(L.qkv, b, 2 * QK + h * Dv, Dv, s.v);
    const bool timed = attention == A_SOFTMAX_ALIBI;
    const double bt = timed ? std::exp(theta[lo[l].time + h]) : 0.0;
    if (timed) lag_table(s, N);
    if (!train) ensure(s.a, N, N);
    MapM Pt(train ? att_ptr(l, bh) : s.a.data(), N, N);  // column i: weights of query i
    Pt.triangularView<Upper>() = s.k * s.q.transpose();
    const double sq = std::sqrt((double)Dk);
    for (int i = 0; i < N; ++i) {
      auto col = Pt.col(i).head(i + 1).array();
      if (timed) col = col / sq - bt * s.rlag.segment(N - 1 - i, i + 1);
      else col /= sq;
      const double m = col.maxCoeff();
      col = (col - m).exp();
      col /= col.sum();
    }
    ensure(s.o, N, Dv);
    s.o.noalias() = Pt.triangularView<Upper>().transpose() * s.v;
    scatter(L.y, b, h * Dv, Dv, s.o);
  }
  void softmax_head_bwd(int l, int bh, int tid) {
    const int b = bh / H, h = bh % H, N = T;
    Scratch& s = scratch[tid];
    Layer& L = layers[l];
    gather(L.qkv, b, h * Dk, Dk, s.q);
    gather(L.qkv, b, QK + h * Dk, Dk, s.k);
    gather(L.qkv, b, 2 * QK + h * Dv, Dv, s.v);
    gather(dy, b, h * Dv, Dv, s.g);
    const bool timed = attention == A_SOFTMAX_ALIBI;
    if (timed) lag_table(s, N);
    MapM Pt(att_ptr(l, bh), N, N);
    ensure(s.b, N, N);
    Mat& dP = s.b;
    dP.triangularView<Upper>() = s.v * s.g.transpose();
    double gbt = 0.0;  // derivative of the loss with respect to beta_h, divided by -1
    for (int i = 0; i < N; ++i) {
      auto p = Pt.col(i).head(i + 1).array();
      auto d = dP.col(i).head(i + 1).array();
      const double dot = (p * d).sum();
      d = p * (d - dot);  // derivative with respect to the score of query i
      if (timed) gbt += (d * s.rlag.segment(N - 1 - i, i + 1)).sum();
    }
    // d score_ij / d log beta_h = -beta_h (i - j): one gradient entry per (batch, head).
    if (timed) bhpart[((size_t)l * B * H + bh) * bh_width()] = -std::exp(theta[lo[l].time + h]) * gbt;
    const double sq = std::sqrt((double)Dk);
    ensure(s.dv, N, Dv); ensure(s.dq, N, Dk); ensure(s.dk, N, Dk);
    s.dv.noalias() = Pt.triangularView<Upper>() * s.g;
    s.dq.noalias() = dP.triangularView<Upper>().transpose() * s.k;
    s.dq /= sq;
    s.dk.noalias() = dP.triangularView<Upper>() * s.q;
    s.dk /= sq;
    scatter(dqkv, b, h * Dk, Dk, s.dq);
    scatter(dqkv, b, QK + h * Dk, Dk, s.dk);
    scatter(dqkv, b, 2 * QK + h * Dv, Dv, s.dv);
  }

  // ---------------------------------------------------------------- causal PPGP
  // One Cholesky factor per sequence and head, reused by all causal prefixes.
  // Matrix rows within a head: m spatial log coefficients, optional
  // log ALiBi decay, and log nugget. Zero time rate omits ALiBi.
  struct PpgpHyper { double gamma, beta, nugget; const ppgp_core::Spatial* spec; };
  PpgpHyper ppgp_hyper(int l, int h) const {
    const double* p = theta.data() + lo[l].ppgp + ppgp_rows * h;
    const double beta = (attention == A_PPGP_ALIBI) ? std::exp(p[ppgp_m]) : 0.0;
    if (attention == A_PPGP_ALIBI && !(beta > 0.0))
      throw std::runtime_error("Invalid or underflowed ppgp_alibi beta");
    const auto* spec=spatial.empty() ? nullptr : &spatial[(size_t)l*H+h];
    return {spec ? spec->rate[0] : std::exp(p[0]), beta, std::exp(p[ppgp_rows - 1]), spec};
  }
  void ppgp_head(int l,int bh,int tid,bool train) {
    const int b=bh/H, h=bh%H;
    Scratch& s=scratch[tid]; Layer& L=layers[l];
    gather(L.qkv,b,h*Dk,Dk,s.q);
    gather(L.qkv,b,QK+h*Dk,Dk,s.k);
    gather(L.qkv,b,2*QK+h*Dv,Dv,s.v);
    const auto p = ppgp_hyper(l, h);
    ppgp_core::forward(s.q,s.k,s.v,p.gamma,p.beta,p.nugget,ppgp_norm,ppgp_eps,
                       train ? att_ptr(l,bh) : nullptr,s.o,s.ppgp,
                       train && !L.pg_cache.empty() ? &L.pg_cache[bh] : nullptr,p.spec);
    chol_count.fetch_add(1,std::memory_order_relaxed);
    scatter(L.y,b,h*Dv,Dv,s.o);
  }
  void ppgp_head_bwd(int l,int bh,int tid) {
    const int b=bh/H, h=bh%H;
    Scratch& s=scratch[tid]; Layer& L=layers[l];
    gather(L.qkv,b,h*Dk,Dk,s.q);
    gather(L.qkv,b,QK+h*Dk,Dk,s.k);
    gather(L.qkv,b,2*QK+h*Dv,Dv,s.v);
    gather(dy,b,h*Dv,Dv,s.g);
    const auto p = ppgp_hyper(l, h);
    double* part = bhpart.data() + ((size_t)l * B * H + bh) * ppgp_rows;
    double dg=0.0,db=0.0,dn=0.0;
    s.ppgp.skip_zero = ppgp_skip_zeros;
    ppgp_core::backward(s.q,s.k,s.v,s.g,p.gamma,p.beta,p.nugget,
      ppgp_norm,ppgp_eps,att_ptr(l,bh),s.dq,s.dk,s.dv,
      dg,db,dn,s.ppgp,L.pg_cache.empty() ? nullptr : &L.pg_cache[bh],p.spec,part);
    scatter(dqkv,b,h*Dk,Dk,s.dq);
    scatter(dqkv,b,QK+h*Dk,Dk,s.dk);
    scatter(dqkv,b,2*QK+h*Dv,Dv,s.dv);
    if (!p.spec) part[0] = dg;
    if (attention == A_PPGP_ALIBI) part[ppgp_m] = db;
    part[ppgp_rows - 1] = dn;
  }

  void attention_forward(int l, int task, int tid, bool train) {
    if (ppgp_rows) ppgp_head(l, task, tid, train);
    else softmax_head(l, task, tid, train);
  }
  void attention_backward(int l, int task, int tid) {
    if (ppgp_rows) ppgp_head_bwd(l, task, tid);
    else softmax_head_bwd(l, task, tid);
  }

  // ---------------------------------------------------------------- passes
  void load_batch(const Rcpp::IntegerMatrix& x, const Rcpp::IntegerMatrix* y) {
    const int b = x.nrow(), t = x.ncol();
    tok.resize((size_t)b * t);
    tgt.assign((size_t)b * t, 0);
    for (int i = 0; i < b; ++i)
      for (int j = 0; j < t; ++j) {
        const int v = x(i, j);
        if (v == NA_INTEGER || v < 1 || v > V) throw std::invalid_argument("Token id outside 1..vocab_size");
        tok[(size_t)i * t + j] = v - 1;
        if (y) {
          const int w = (*y)(i, j);
          if (w == NA_INTEGER || w < 1 || w > V) throw std::invalid_argument("Target id outside 1..vocab_size");
          tgt[(size_t)i * t + j] = w - 1;
        }
      }
  }

  double forward(bool train) {
    chol_count.store(0,std::memory_order_relaxed);
    // Exponentiate each spatial log coefficient once for the entire batch.
    if (!spatial.empty())
      for (int l=0;l<NL;++l)
        for (int h=0;h<H;++h)
          spatial[(size_t)l*H+h].update(family,ppgp_product,Dk,
            theta.data()+lo[l].ppgp+(size_t)h*ppgp_rows);
    // Refresh before any tile reads a table. No trigonometry per sequence.
    if (train_rope_scale)
      for (int l = 0; l < NL; ++l)
        for (int h = 0; h < H; ++h)
          fill_rope_table((size_t)l * H + h, theta[lo[l].rope + h]);
    pool.run(ntiles, [&](int t, int) {
      tile_embed(t);
      tile_attn_in(0, t);
    });
    for (int l = 0; l < NL; ++l) {
      pool.run(attention_tasks(), [&](int task, int tid) { attention_forward(l, task, tid, train); });
      pool.run(ntiles, [&](int t, int tid) {
        tile_block_out(l, t, tid);
        if (l + 1 < NL) tile_attn_in(l + 1, t);
        else tile_final(t, tid, train);
      });
    }
    if (no_targets) return NA_REAL;
    double loss = 0.0;
    for (int t = 0; t < ntiles; ++t) loss += loss_part[t];
    return loss / n;
  }

  void backward() {
    pool.run(ntiles, [&](int t, int tid) {
      tile_final_bwd(t, tid);
      tile_block_out_bwd(NL - 1, t, tid);
    });
    for (int l = NL - 1; l >= 0; --l) {
      pool.run(attention_tasks(), [&](int task, int tid) { attention_backward(l, task, tid); });
      pool.run(ntiles, [&](int t, int tid) {
        tile_attn_in_bwd(l, t, tid);
        if (l > 0) tile_block_out_bwd(l - 1, t, tid);
      });
    }
    // Sums over token tiles in tile order.
    pool.run((int)reduce_chunks.size(), [&](int k, int) {
      const long off = reduce_chunks[k].first, len = reduce_chunks[k].second;
      MapV g(grad.data() + off, len);
      g = MapV(gpart.data() + off, len);
      for (int t = 1; t < ntiles; ++t) g += MapV(gpart.data() + (size_t)t * P + off, len);
    });
    // Embedding gradients: tokens in order, features split across tasks.
    if (off_wpe >= 0) MapV(grad.data() + off_wpe, (long)Tmax * C).setZero();
    const int FC = 8, nf = (C + FC - 1) / FC;
    pool.run(nf, [&](int k, int) {
      const int f0 = k * FC, f1 = std::min(C, f0 + FC);
      if (off_wpe < 0) {
        // Accumulate input gradients on top of the tied output projection.
        for (int j = 0; j < n; ++j) {
          const double* d = dxs.data() + (size_t)j * C;
          const long tw = off_wte + tok[j];
          for (int c = f0; c < f1; ++c) grad[tw + (long)c * V] += d[c];
        }
        return;
      }
      for (int j = 0; j < n; ++j) {
        const double* d = dxs.data() + (size_t)j * C;
        const long tw = off_wte + tok[j], pw = off_wpe + j % T;
        for (int c = f0; c < f1; ++c) {
          grad[tw + (long)c * V] += d[c];
          grad[pw + (long)c * Tmax] += d[c];
        }
      }
    });
    // PPGP log-hyper gradients: one independent (sequence,head) task,
    // deterministic reduction over the batch; no R API calls in worker threads.
    if (ppgp_rows)
      for (int l = 0; l < NL; ++l)
        for (int h = 0; h < H; ++h)
          for (int p = 0; p < ppgp_rows; ++p) {
            double acc = 0.0;
            for (int b = 0; b < B; ++b)
              acc += bhpart[((size_t)l * B * H + b * H + h) * ppgp_rows + p];
            grad[lo[l].ppgp + ppgp_rows * h + p] = acc;
          }
    // softmax_alibi: log beta gradients, sums over the sequences in order.
    if (attention == A_SOFTMAX_ALIBI)
      for (int l = 0; l < NL; ++l)
        for (int h = 0; h < H; ++h) {
          double acc = 0.0;
          for (int b = 0; b < B; ++b) acc += bhpart[((size_t)l * B * H + b * H + h) * bh_width()];
          grad[lo[l].time + h] = acc;
        }
    for (const Param& p : params)
      if (!p.trainable) MapV(grad.data() + p.off, (long)p.rows * p.cols).setZero();
  }

  // ---------------------------------------------------------------- optimizers
  template <typename Scalar>
  static void newton_schulz(Eigen::Matrix<Scalar, -1, -1>& X, int steps) {
    using MatS = Eigen::Matrix<Scalar, -1, -1>;
    const bool transposed = X.rows() > X.cols();
    if (transposed) X.transposeInPlace();
    X /= (X.norm() + Scalar(1e-7));
    const Scalar a = Scalar(3.4445), b = Scalar(-4.7750), c = Scalar(2.0315);
    MatS A, Bm, Y;
    for (int i = 0; i < steps; ++i) {
      A.noalias() = X * X.transpose();
      Bm.noalias() = (c * A) * A;
      Bm += b * A;
      Y.noalias() = Bm * X;
      X = a * X + Y;
    }
    if (transposed) X.transposeInPlace();
  }

  // torch lerp: self + w (end - self) for w < 0.5, else end - (end - self)(1 - w).
  static double lerp(double self, double end, double w) {
    return w < 0.5 ? self + w * (end - self) : end - (end - self) * (1.0 - w);
  }

  double group_lr(int g) const {
    switch (g) {
      case G_DECAY: case G_NODECAY: return adamw_lr;
      case G_TIME: return time_lr;
      case G_PPGP: return ppgp_lr;
      case G_ROPE: return rope_lr;
      default: return muon_lr;
    }
  }
  double group_wd(int g) const {
    switch (g) {
      case G_DECAY: return weight_decay;
      case G_NODECAY: return 0.0;
      case G_TIME: return time_wd;
      case G_PPGP: return ppgp_wd;
      case G_ROPE: return 0.0;
      default: return weight_decay;
    }
  }

  // clip_grad_norm_ followed by one AdamW/Muon update. Returns the norm before clipping.
  double clip_and_step(double factor, double ppgp_factor, double time_factor) {
    // Existing low-level callers supplying one multiplier keep a shared schedule.
    if (ppgp_factor == -1.0) ppgp_factor = factor;
    // Omitting time_factor keeps the previous GP and softmax group assignments.
    const bool use_time_factor = time_factor != -1.0;
    if (!std::isfinite(factor) || factor < 0 || !std::isfinite(ppgp_factor) || ppgp_factor < 0 ||
        (use_time_factor && (!std::isfinite(time_factor) || time_factor < 0)))
      throw std::invalid_argument("Learning rate factors must be finite and nonnegative");
    double sq = 0.0;
    for (const Param& p : params) {
      if (!p.trainable) continue;
      const double nrm = MapV(grad.data() + p.off, (long)p.rows * p.cols).norm();
      sq += nrm * nrm;
    }
    const double total = std::sqrt(sq);
    if (!std::isfinite(total)) return total;
    const double coef = grad_clip / (total + 1e-6);
    if (coef < 1.0)
      for (const Param& p : params)
        if (p.trainable) MapV(grad.data() + p.off, (long)p.rows * p.cols) *= coef;
    ++step_count;
    // R torch's optim_adamw keeps the step counter as a float32 scalar tensor, so
    // 1 - beta^step, lr / (1 - beta1^step) and sqrt(1 - beta2^step) are float32
    // numbers. They are reproduced here exactly; everything else is float64.
    const float t32 = (float)step_count;
    const float bc1 = 1.0f - (float)std::pow((double)(float)beta1, (double)t32);
    const float bc2 = 1.0f - (float)std::pow((double)(float)beta2, (double)t32);
    const double sbc2 = (double)std::sqrt(bc2);
    std::vector<int> muon_params;
    for (int k = 0; k < (int)params.size(); ++k) {
      const Param& p = params[k];
      if (!p.trainable) continue;
      if (p.group == G_MUON) {
        muon_params.push_back(k);
        continue;
      }
      const double scale = p.group == G_PPGP ? ppgp_factor :
                           (p.group == G_TIME && use_time_factor ? time_factor : factor);
      const double lr = group_lr(p.group) * scale;
      const double wd = group_wd(p.group);
      const double step_size = (double)((float)lr / bc1);
      const long len = (long)p.rows * p.cols;
      double* th = theta.data() + p.off;
      const double* g = grad.data() + p.off;
      double* m = adam_m.data() + p.off;
      double* v = adam_v.data() + p.off;
      // Every AdamW coordinate has its own moment state. Split large
      // arrays (especially the tied embedding) without changing any sums.
      const long chunk = 32768;
      auto update = [&](long first, long end, double shrink, double step_lr) {
        for (long i = first; i < end; ++i) {
          th[i] *= shrink;
          m[i] = m[i] * beta1 + (1.0 - beta1) * g[i];
          v[i] = v[i] * beta2 + (1.0 - beta2) * (g[i] * g[i]);
          const double denom = std::sqrt(v[i]) / sbc2 + adamw_eps;
          th[i] += -step_lr * (m[i] / denom);
        }
      };
      const double shrink = 1.0 - lr * wd;
      if (use_time_factor && p.time_row >= 0) {
        // Only this small packed matrix needs a split. Each entry receives
        // exactly one update using its own Adam moments and the common clip.
        const double beta_lr = time_lr * time_factor;
        const double beta_step = (double)((float)beta_lr / bc1);
        for (long col = 0; col < len; col += p.rows) {
          const long i = col + p.time_row;
          update(col, i, shrink, step_size);
          update(i, i+1, 1.0 - beta_lr * time_wd, beta_step);
          update(i+1, col+p.rows, shrink, step_size);
        }
      }
      else if (len <= chunk) update(0, len, shrink, step_size);
      else pool.run(static_cast<int>(1 + (len - 1) / chunk), [&](int part, int) {
        const long first = part * chunk;
        update(first, first + std::min(chunk, len - first), shrink, step_size);
      });
    }
    const double lr = muon_lr * factor;
    pool.run((int)muon_params.size(), [&](int k, int) {
      const Param& p = params[muon_params[k]];
      const long len = (long)p.rows * p.cols;
      double* buf = muon_buf.data() + p.off;
      const double* g = grad.data() + p.off;
      Mat upd(p.rows, p.cols);
      for (long i = 0; i < len; ++i) {
        buf[i] = lerp(buf[i], g[i], 1.0 - muon_momentum);
        upd.data()[i] = lerp(g[i], buf[i], muon_momentum);
      }
      const double scale = std::sqrt(std::max(1.0, (double)p.rows / p.cols));
      if (ns_float32) {  // as torch: the scaling multiplies the float32 result
        MatF X = upd.cast<float>();
        newton_schulz<float>(X, ns_steps);
        X *= (float)scale;
        upd = X.cast<double>();
      } else {
        newton_schulz<double>(upd, ns_steps);
        upd *= scale;
      }
      MapV th(theta.data() + p.off, len);
      th *= 1.0 - lr * weight_decay;
      th += -lr * MapV(upd.data(), len);
    });
    return total;
  }
};

Engine* engine(SEXP ptr) {
  Rcpp::XPtr<Engine> p(ptr);
  if (!p.get()) throw std::runtime_error("The C++ engine is no longer available; create it again");
  return p.get();
}

}  // namespace

// ------------------------------------------------------------------ R interface

// [[Rcpp::export]]
bool owt_has_blas() { return have_dgemm; }

// One Cholesky factor per sequence, head and layer in the last PPGP forward pass.
// [[Rcpp::export]]
double owt_cholesky_count(SEXP ptr) {
  return static_cast<double>(engine(ptr)->chol_count.load(std::memory_order_relaxed));
}

// Optional numerical buffers only. Excludes the required Cholesky factors.
// [[Rcpp::export]]
double owt_ppgp_cache_bytes(SEXP ptr) {
  std::size_t bytes = 0;
  for (const auto& layer : engine(ptr)->layers)
    for (const auto& cache : layer.pg_cache) bytes += cache.bytes();
  return static_cast<double>(bytes);
}

// [[Rcpp::export]]
SEXP owt_create(Rcpp::List cfg) {
  Rcpp::XPtr<Engine> p(new Engine(cfg), true);
  return p;
}

// [[Rcpp::export]]
void owt_set_threads(SEXP ptr, int threads) { engine(ptr)->set_threads(threads); }

// Frees the engine (workspace and worker threads) at once instead of at R's next
// garbage collection, which does not see the C++ memory.
// [[Rcpp::export]]
void owt_free(SEXP ptr) {
  Rcpp::XPtr<Engine> p(ptr);
  if (p.get()) p.release();
}

// [[Rcpp::export]]
Rcpp::DataFrame owt_param_table(SEXP ptr) {
  Engine* e = engine(ptr);
  const int k = (int)e->params.size();
  Rcpp::CharacterVector name(k), group(k);
  Rcpp::NumericVector offset(k);
  Rcpp::IntegerVector rows(k), cols(k);
  Rcpp::LogicalVector trainable(k);
  for (int i = 0; i < k; ++i) {
    const Param& p = e->params[i];
    name[i] = p.name;
    offset[i] = (double)p.off + 1.0;
    rows[i] = p.rows;
    cols[i] = p.cols;
    group[i] = GROUP_NAMES[p.group];
    trainable[i] = p.trainable;
  }
  return Rcpp::DataFrame::create(Rcpp::Named("name") = name, Rcpp::Named("offset") = offset,
                                 Rcpp::Named("rows") = rows, Rcpp::Named("cols") = cols,
                                 Rcpp::Named("group") = group, Rcpp::Named("trainable") = trainable,
                                 Rcpp::Named("stringsAsFactors") = false);
}

// [[Rcpp::export]]
Rcpp::NumericVector owt_get_theta(SEXP ptr) {
  Engine* e = engine(ptr);
  return Rcpp::NumericVector(e->theta.data(), e->theta.data() + e->P);
}

// [[Rcpp::export]]
void owt_set_theta(SEXP ptr, Rcpp::NumericVector theta) {
  Engine* e = engine(ptr);
  if (theta.size() != e->P) throw std::invalid_argument("Parameter vector has the wrong length");
  std::copy(theta.begin(), theta.end(), e->theta.data());
}

// [[Rcpp::export]]
Rcpp::NumericVector owt_get_grad(SEXP ptr) {
  Engine* e = engine(ptr);
  return Rcpp::NumericVector(e->grad.data(), e->grad.data() + e->P);
}

// [[Rcpp::export]]
void owt_set_grad(SEXP ptr, Rcpp::NumericVector grad) {
  Engine* e = engine(ptr);
  if (grad.size() != e->P) throw std::invalid_argument("Gradient vector has the wrong length");
  std::copy(grad.begin(), grad.end(), e->grad.data());
}

// [[Rcpp::export]]
Rcpp::List owt_get_optimizer_state(SEXP ptr) {
  Engine* e = engine(ptr);
  return Rcpp::List::create(
      Rcpp::Named("step") = (double)e->step_count,
      Rcpp::Named("adam_m") = Rcpp::NumericVector(e->adam_m.data(), e->adam_m.data() + e->P),
      Rcpp::Named("adam_v") = Rcpp::NumericVector(e->adam_v.data(), e->adam_v.data() + e->P),
      Rcpp::Named("muon_buffer") = Rcpp::NumericVector(e->muon_buf.data(), e->muon_buf.data() + e->P));
}

// Mean cross-entropy of one batch without gradients (evaluation).
// [[Rcpp::export]]
double owt_loss(SEXP ptr, Rcpp::IntegerMatrix x, Rcpp::IntegerMatrix y) {
  Engine* e = engine(ptr);
  if (x.nrow() != y.nrow() || x.ncol() != y.ncol()) throw std::invalid_argument("x and y differ in shape");
  e->prepare(x.nrow(), x.ncol(), false);
  e->load_batch(x, &y);
  e->no_targets = false;
  return e->forward(false);
}

// Loss and gradient (no update). Returns the loss; the gradient stays in the engine.
// [[Rcpp::export]]
double owt_forward_backward(SEXP ptr, Rcpp::IntegerMatrix x, Rcpp::IntegerMatrix y) {
  Engine* e = engine(ptr);
  if (x.nrow() != y.nrow() || x.ncol() != y.ncol()) throw std::invalid_argument("x and y differ in shape");
  e->prepare(x.nrow(), x.ncol(), true);
  e->load_batch(x, &y);
  e->no_targets = false;
  const double loss = e->forward(true);
  e->backward();
  return loss;
}

// Gradient clipping and one optimizer update with the stored gradient.
// [[Rcpp::export]]
double owt_clip_and_step(SEXP ptr, double lr_factor, double ppgp_lr_factor = -1.0,
                         double time_lr_factor = -1.0) {
  return engine(ptr)->clip_and_step(lr_factor, ppgp_lr_factor, time_lr_factor);
}

// One training update. Returns loss, gradient norm (before clipping) and the
// seconds of the forward pass, backward pass and clipping plus optimizer.
// [[Rcpp::export]]
Rcpp::NumericVector owt_train_step(SEXP ptr, Rcpp::IntegerMatrix x, Rcpp::IntegerMatrix y,
                                   double lr_factor, double ppgp_lr_factor = -1.0,
                                   double time_lr_factor = -1.0) {
  Engine* e = engine(ptr);
  if (x.nrow() != y.nrow() || x.ncol() != y.ncol()) throw std::invalid_argument("x and y differ in shape");
  auto t0 = std::chrono::steady_clock::now();
  e->prepare(x.nrow(), x.ncol(), true);
  e->load_batch(x, &y);
  e->no_targets = false;
  const double loss = e->forward(true);
  const double t_forward = seconds_since(t0);
  auto t1 = std::chrono::steady_clock::now();
  double norm = NA_REAL, t_backward = 0.0, t_opt = 0.0;
  if (std::isfinite(loss)) {
    e->backward();
    t_backward = seconds_since(t1);
    auto t2 = std::chrono::steady_clock::now();
    norm = e->clip_and_step(lr_factor, ppgp_lr_factor, time_lr_factor);
    t_opt = seconds_since(t2);
  }
  return Rcpp::NumericVector::create(loss, norm, t_forward, t_backward, t_opt);
}

// One training update from A micro-batches of the same shape (gradient accumulation). The
// returned loss and the gradient before clipping are the means over the micro-batches, that is
// the loss and gradient of the batch that stacks them (every micro-batch holds the same number
// of tokens). Returns loss, gradient norm (before clipping) and the seconds of the forward
// passes, backward passes and clipping plus optimizer.
// [[Rcpp::export]]
Rcpp::NumericVector owt_train_step_accum(SEXP ptr, Rcpp::List xs, Rcpp::List ys,
                                         double lr_factor, double ppgp_lr_factor = -1.0,
                                         double time_lr_factor = -1.0) {
  Engine* e = engine(ptr);
  const int A = xs.size();
  if (A < 1 || ys.size() != A) throw std::invalid_argument("xs and ys must hold the same positive number of micro-batches");
  double loss = 0.0, t_forward = 0.0, t_backward = 0.0;
  int rows = -1, cols = -1;
  for (int a = 0; a < A; ++a) {
    Rcpp::IntegerMatrix x = xs[a], y = ys[a];
    if (x.nrow() != y.nrow() || x.ncol() != y.ncol()) throw std::invalid_argument("x and y differ in shape");
    if (a == 0) { rows = x.nrow(); cols = x.ncol(); }
    else if (x.nrow() != rows || x.ncol() != cols) throw std::invalid_argument("Micro-batches differ in shape");
    auto t0 = std::chrono::steady_clock::now();
    e->prepare(x.nrow(), x.ncol(), true);
    e->load_batch(x, &y);
    e->no_targets = false;
    const double la = e->forward(true);
    t_forward += seconds_since(t0);
    if (!std::isfinite(la)) return Rcpp::NumericVector::create(la, NA_REAL, t_forward, t_backward, 0.0);
    auto t1 = std::chrono::steady_clock::now();
    e->backward();
    if (a == 0) e->grad_acc = e->grad;
    else e->grad_acc += e->grad;
    t_backward += seconds_since(t1);
    loss += la;
  }
  auto t2 = std::chrono::steady_clock::now();
  e->grad = e->grad_acc / (double)A;
  const double norm = e->clip_and_step(lr_factor, ppgp_lr_factor, time_lr_factor);
  return Rcpp::NumericVector::create(loss / A, norm, t_forward, t_backward, seconds_since(t2));
}

// GPT-2 byte-level BPE (gpt2_bpe_core.h). tokens: the byte strings (raw vectors) of the token
// ids 0, 1, ..., used as merge ranks (encoder.json without <|endoftext|>).
// [[Rcpp::export]]
SEXP owt_bpe_create(Rcpp::List tokens) {
  Rcpp::XPtr<gpt2_bpe::Tokenizer> t(new gpt2_bpe::Tokenizer(), true);
  t->ranks.reserve((size_t)tokens.size());
  for (R_xlen_t i = 0; i < tokens.size(); ++i) {
    Rcpp::RawVector r = tokens[i];
    if (!t->ranks.emplace(std::string(r.begin(), r.end()), (int)i).second)
      throw std::invalid_argument("Duplicate byte string in the BPE ranks");
  }
  return t;
}

// Token ids (0-based, as tiktoken) of every document, each followed by eot if eot >= 0
// (enc.encode_ordinary(text) + [eot] of nanoGPT). Attribute "lengths": tokens per document.
// [[Rcpp::export]]
Rcpp::IntegerVector owt_bpe_encode(SEXP ptr, Rcpp::CharacterVector docs, int eot) {
  Rcpp::XPtr<gpt2_bpe::Tokenizer> t(ptr);
  if (!t.get()) throw std::runtime_error("The tokenizer is no longer available; create it again");
  std::vector<int> out;
  Rcpp::IntegerVector lengths(docs.size());
  for (R_xlen_t d = 0; d < docs.size(); ++d) {
    if (docs[d] == NA_STRING) throw std::invalid_argument("Missing document text");
    const size_t before = out.size();
    t->encode(std::string(Rf_translateCharUTF8(docs[d])), out);
    if (eot >= 0) out.push_back(eot);
    lengths[d] = (int)(out.size() - before);
  }
  Rcpp::IntegerVector ids(out.begin(), out.end());
  ids.attr("lengths") = lengths;
  return ids;
}

// Logits of the next token after a single context (generation).
// [[Rcpp::export]]
Rcpp::NumericVector owt_next_logits(SEXP ptr, Rcpp::IntegerVector ids) {
  Engine* e = engine(ptr);
  const int t = ids.size();
  Rcpp::IntegerMatrix x(1, t);
  for (int j = 0; j < t; ++j) x(0, j) = ids[j];
  e->prepare(1, t, false);
  e->load_batch(x, nullptr);
  e->no_targets = true;
  e->forward(false);
  e->no_targets = false;
  Vec logits = MapM(e->theta.data() + e->off_wte, e->V, e->C) * e->hf.col(e->n - 1);
  return Rcpp::NumericVector(logits.data(), logits.data() + e->V);
}
