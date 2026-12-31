// Causal zero-mean parallel-partial GP predictive-mean attention.
// Here beta is the independent ALiBi time rate. The spatial coefficients
// are stored in Spatial for new families or in gamma for isotropic Gaussian.
// Each prefix t uses its own leading principal submatrix C_t of K + nugget I.
// With LL^T = C, R^T[j,t] = cov(q_t,k_j) for j<=t and zero elsewhere,
// Z = triu(L^-1 R^T), W = L^-1 V, Y = Z^T W. The mask makes column t
// of Z exactly the forward solve on prefix t, padded by zeros.
// Per head O(N^3 + N^2(Dk + Dv)) time and O(N^2 + N(Dk+Dv)) space.
// Copyright (c) 2026. Original implementation for this comparison package.
#pragma once
#include <Eigen/Dense>
#include <cmath>
#include <cstddef>
#include <algorithm>
#include <stdexcept>

namespace ppgp_core {
using Mat = Eigen::MatrixXd;
using Vec = Eigen::VectorXd;
using Factor = Eigen::Map<const Mat>;
constexpr int prefix_block = 64;

// The legacy isotropic Gaussian uses the optimized Gram-matrix path below.
// Other families use contiguous coordinate pairs. No N x N x Dk array is
// needed. Rates are immutable for a complete forward/backward pass.
enum class Family { Gaussian, Matern52, Matern32, Exponential };

struct Spatial {
  Family family = Family::Gaussian;
  bool product = false;
  Vec rate;   // Gaussian beta or inverse range (including sqrt(3) or sqrt(5))

  void update(Family f,bool separable,int width,const double* xi) {
    family=f;
    product=separable;
    const int m=product ? width : 1;
    rate.resize(m);
    const double c=f==Family::Matern52 ? std::sqrt(5.0) :
                   f==Family::Matern32 ? std::sqrt(3.0) : 1.0;
    for (int l=0;l<m;++l) {
      rate[l]=c*std::exp(xi[l]);
      if (!(rate[l]>0.0) || !std::isfinite(rate[l]))
        throw std::invalid_argument("Nonfinite or underflowed PPGP kernel coefficient");
    }
  }

  // The Matérn polynomial can overflow when accumulated over many dimensions.
  // Use the log form only for extreme exponents. A single t > 800 already
  // makes even the 5/2 correlation smaller than a representable double.
  double large_matern(const double* x,const double* y,int d,double time) const {
    double z=-time;
    for (int l=0;l<d;++l) {
      const double t=rate[l]*std::abs(x[l]-y[l]);
      if (t>800.0) return 0.0;
      z+=std::log1p(family==Family::Matern52 ? t+t*t/3.0 : t)-t;
    }
    return std::exp(z);
  }

  // RobustGaSP, Eq. (3) and Table 1. For Gaussian the requested beta
  // multiplies squared distance directly (the squared inverse range).
  inline double cov(const double* x,const double* y,int d,double time) const {
    double sum=time, poly=1.0;
    if (!product) {
      const double r=(Eigen::Map<const Vec>(x,d)-Eigen::Map<const Vec>(y,d)).norm();
      const double t=rate[0]*r;
      if (t>800.0) return 0.0;
      sum+=t;
      if (family==Family::Matern32) poly+=t;
      else if (family==Family::Matern52) poly+=t+t*t/3.0;
    } else if (family==Family::Gaussian) {
      for (int l=0;l<d;++l) {
        const double diff=x[l]-y[l];
        sum+=rate[l]*diff*diff;
      }
    } else if (family==Family::Exponential) {
      for (int l=0;l<d;++l) sum+=rate[l]*std::abs(x[l]-y[l]);
    } else {
      // One transcendental call per pair in the usual case.
      for (int l=0;l<d;++l) {
        const double t=rate[l]*std::abs(x[l]-y[l]);
        sum+=t;
        poly*=family==Family::Matern52 ? 1.0+t+t*t/3.0 : 1.0+t;
      }
      if (sum>600.0) return large_matern(x,y,d,time);
    }
    return poly*std::exp(-sum);
  }

  // g is the adjoint of log(cov). For the radial families, if z = beta*r,
  // d/dlog(beta) = z*d/dz. A zero difference uses the symmetric zero
  // subgradient of the exponential kernel.
  template<Family F>
  inline void product_grad(const double* x,const double* y,int d,double g,
                           double* dx,double* dy,double* dxi) const {
    for (int l=0;l<d;++l) {
      const double delta=x[l]-y[l], a=rate[l];
      double v;
      if (F==Family::Gaussian) {
        v=-2.0*g*a*delta;
        dxi[l]+=0.5*v*delta;
      } else {
        if (F==Family::Exponential) {
          v=-g*a*double((delta>0.0)-(delta<0.0));
        } else {
          const double t=a*std::abs(delta);
          const double b=F==Family::Matern32 ? 1.0/(1.0+t) : (1.0+t)/(3.0+3.0*t+t*t);
          v=-g*a*(a*delta)*b;
        }
        dxi[l]+=v*delta;
      }
      dx[l]+=v;
      dy[l]-=v;
    }
  }

  inline void add_grad(const double* x,const double* y,int d,double g,
                       double* dx,double* dy,double* dxi) const {
    if (g==0.0) return;
    if (!product) {
      const auto diff=Eigen::Map<const Vec>(x,d)-Eigen::Map<const Vec>(y,d);
      const double r=diff.norm();
      if (r==0.0) return;
      const double a=rate[0], t=a*r;
      double v=-g*a;
      if (family==Family::Matern32) v*=t/(1.0+t);
      if (family==Family::Matern52) v*=t*(1.0+t)/(3.0+3.0*t+t*t);
      dxi[0]+=v*r;
      v/=r;
      Eigen::Map<Vec>(dx,d).noalias()+=v*diff;
      Eigen::Map<Vec>(dy,d).noalias()-=v*diff;
      return;
    }
    switch (family) {
      case Family::Gaussian:    return product_grad<Family::Gaussian>(x,y,d,g,dx,dy,dxi);
      case Family::Matern52:    return product_grad<Family::Matern52>(x,y,d,g,dx,dy,dxi);
      case Family::Matern32:    return product_grad<Family::Matern32>(x,y,d,g,dx,dy,dxi);
      case Family::Exponential: return product_grad<Family::Exponential>(x,y,d,g,dx,dy,dxi);
    }
  }
};

// Optional training state for one layer, sequence and head. Each square
// buffer stores both causal triangles: query-key in the upper triangle,
// off-diagonal key-key below. Z is packed by columns, retaining its diagonal.
// Additional doubles per head: N*N + N*(N+1)/2 + N*Dv, plus N*N distances
// for the isotropic Gaussian path only. The uncached path
// recomputes these intermediates. Inference passes nullptr throughout.
// The engine keeps Q, K, V unchanged between a training forward and its
// backward. The factor pointer tags a single valid pair and owns no memory.
struct TrainCache {
  Mat cov, dist, white;
  Vec z;
  const double* factor = nullptr;
  const Spatial* spatial = nullptr;
  int key_width = 0;
  double gamma = 0, beta = 0, nugget = 0, eps = 0;
  bool normalize = false;

  void resize(int n,bool distances=true) {
    cov.resize(n,n);
    if (distances) dist.resize(n,n);
    else dist.resize(0,0);
    z.resize(Eigen::Index(n)*(Eigen::Index(n)+1)/2);
  }
  std::size_t bytes() const {
    return sizeof(double)*(std::size_t(cov.size()) + dist.size() + white.size() + z.size());
  }
};

struct Work {
  bool skip_zero=true;
  // One workspace per worker. The same buffers serve all heads and steps.
  Mat q, k, white;
  Mat qt, kt, dqt, dkt; // contiguous coordinates, reused across all pairs
  Vec knorm, qnorm, rowsum, colsum;
  // scratch holds the in-place LLT in forward. In backward it holds cross
  // distances, then key dot products. rt holds transposed kernel/adjoint.
  Mat scratch, rt, umat, bmat, dc;
};

inline void validate(const Mat& q,const Mat& k,const Mat& v,
                     double gamma,double beta,double nugget,double norm_eps) {
  if (q.rows()<1 || q.cols()<1 || k.rows()!=q.rows() || k.cols()!=q.cols() ||
      v.rows()!=q.rows() || v.cols()<1 || !(gamma>0.0) || !(beta>=0.0) ||
      !(nugget>0.0) || !(norm_eps>0.0) || !std::isfinite(gamma) ||
      !std::isfinite(beta) || !std::isfinite(nugget) || !std::isfinite(norm_eps) ||
      !q.allFinite() || !k.allFinite() || !v.allFinite())
    throw std::invalid_argument("Nonfinite or incorrectly shaped PPGP inputs/hyperparameters");
}

inline void normalize_rows(Mat& result,const Mat& raw,double eps,bool normalize) {
  result=raw;
  if (!normalize) return;
  for (int i=0;i<raw.rows();++i) {
    const double nrm=std::max(eps,raw.row(i).norm());
    result.row(i)/=nrm;
  }
}
inline void pullback_normalization(Mat& grad,const Mat& raw,const Mat& normalized,
                                   double eps,bool normalize) {
  if (!normalize) return;
  for (int i=0;i<raw.rows();++i) {
    const double norm=raw.row(i).norm(), denom=std::max(eps,norm);
    if (norm>eps) grad.row(i)-=normalized.row(i)*normalized.row(i).dot(grad.row(i));
    grad.row(i)/=denom;
  }
}

inline double kernel(double distance2,double gamma,double beta,int lag) {
  return beta == 0.0 ? std::exp(-gamma*distance2)
                     : std::exp(-gamma*distance2-beta*double(lag));
}

// Scalar kernels used by the independent per-prefix checks.
inline void key_covariance(const Mat& k, double gamma,double beta,double nugget, Mat& c) {
  const int n=k.rows(); c.resize(n,n);
  for (int i=0;i<n;++i) {
    c(i,i)=1.0+nugget;
    for (int j=0;j<i;++j) {
      const double norm2=(k.row(i)-k.row(j)).squaredNorm();
      const double a=kernel(norm2,gamma,beta,i-j);
      c(i,j)=c(j,i)=a;
    }
  }
}

// Build the current r(q_t, k_0..k_t) including the same-time token.
inline void cross_covariance(const Mat& q,const Mat& k,int t,
                             double gamma,double beta,Vec& r) {
  r.resize(t+1);
  for (int j=0;j<=t;++j)
    r(j)=kernel((q.row(t)-k.row(j)).squaredNorm(),gamma,beta,t-j);
}

// Use a direct difference when the dot product identity loses precision.
inline double distance2(const Mat& x,int i,const Mat& y,int j,double norms,double dot) {
  const double d=norms-2.0*dot;
  return d<1e-10*std::max(1.0,norms) ? (x.row(i)-y.row(j)).squaredNorm() : d;
}

// Only the upper triangle of rt is causal. Optionally save its squared
// distances in scratch during backward for the log-gamma derivative.
inline void cross_kernel(Work& w,double gamma,double beta,bool save_distances,TrainCache* cache=nullptr) {
  const int n=w.q.rows();
  w.rt.noalias()=w.k*w.q.transpose();
  if (save_distances) w.scratch.resize(n,n);
  for (int t=0;t<n;++t)
    for (int j=0;j<=t;++j) {
      const double d=distance2(w.q,t,w.k,j,w.qnorm(t)+w.knorm(j),w.rt(j,t));
      if (save_distances) w.scratch(j,t)=d;
      w.rt(j,t)=kernel(d,gamma,beta,t-j);
      if (cache) {
        cache->cov(j,t)=w.rt(j,t);
        cache->dist(j,t)=d;
      }
    }
  w.rt.triangularView<Eigen::StrictlyLower>().setZero();
}

// A block of columns ending at t only needs the leading t+1 rows.
// Keep the upper-triangular support when switching solve direction.
inline void solve_prefixes(const Factor& ll,Mat& rhs,bool lower) {
  const int n=ll.rows();
  for (int j=0;j<n;j+=prefix_block) {
    const int end=std::min(j+prefix_block,n);
    auto part=rhs.block(0,j,end,end-j);
    if (lower) ll.topLeftCorner(end,end).triangularView<Eigen::Lower>().solveInPlace(part);
    else ll.topLeftCorner(end,end).transpose().triangularView<Eigen::Upper>().solveInPlace(part);
  }
  if (lower) rhs.triangularView<Eigen::StrictlyLower>().setZero();
}

// U and B are upper triangular. Entry (i,j) of U B^T can only receive
// terms from columns k >= max(i,j). Extend the result one diagonal block
// at a time: write its whole block row through the diagonal, then the
// block column above it. Both off-diagonal triangles are needed below.
inline void prefix_product(Work& w) {
  const int n=w.umat.rows();
  if (!w.skip_zero || n<=prefix_block) {
    w.dc.noalias()=w.umat*w.bmat.transpose();
    return;
  }
  w.dc.resize(n,n);
  for (int i=0;i<n;i+=prefix_block) {
    const int m=std::min(n-i,prefix_block), end=i+m;
    w.dc.block(i,0,m,end).noalias() =
      w.umat.block(i,i,m,n-i)*w.bmat.block(0,i,end,n-i).transpose();
    if (i>0)
      w.dc.block(0,i,i,m).noalias() =
        w.umat.block(0,i,i,n-i)*w.bmat.block(i,i,m,n-i).transpose();
  }
}

inline void prepare(Work& w,const Mat& q,const Mat& k,bool normalize,double eps) {
  normalize_rows(w.k,k,eps,normalize);
  normalize_rows(w.q,q,eps,normalize);
  w.knorm=w.k.rowwise().squaredNorm();
  w.qnorm=w.q.rowwise().squaredNorm();
}

inline void spatial_cross(const Spatial& spec,Work& w,double time,TrainCache* cache) {
  const int n=w.q.rows(), d=w.q.cols();
  w.rt.resize(n,n);
  for (int t=0;t<n;++t)
    for (int j=0;j<=t;++j) {
      const double c=spec.cov(w.qt.col(t).data(),w.kt.col(j).data(),d,time*(t-j));
      w.rt(j,t)=c;
      if (cache) cache->cov(j,t)=c;
    }
  w.rt.triangularView<Eigen::StrictlyLower>().setZero();
}

inline void spatial_prepare(Work& w,const Mat& q,const Mat& k,bool normalize,double eps) {
  normalize_rows(w.k,k,eps,normalize);
  normalize_rows(w.q,q,eps,normalize);
  w.kt=w.k.transpose();
  w.qt=w.q.transpose();
}

// Build one head's key covariance before factorization.
inline void build_keys(const Mat& qraw,const Mat& kraw,double gamma,double beta,
                       double nugget,bool normalize,double eps,Work& w,
                       TrainCache* cache,const Spatial* spatial) {
  const int n=kraw.rows();
  if (spatial) {
    spatial_prepare(w,qraw,kraw,normalize,eps);
    w.scratch.resize(n,n);
    for (int j=0;j<n;++j) {
      w.scratch(j,j)=1.0+nugget;
      for (int i=j+1;i<n;++i) {
        const double c=spatial->cov(w.kt.col(i).data(),w.kt.col(j).data(),kraw.cols(),beta*(i-j));
        w.scratch(i,j)=c;
        if (cache) cache->cov(i,j)=c;
      }
    }
  } else {
    prepare(w,qraw,kraw,normalize,eps);
    w.scratch.noalias()=w.k*w.k.transpose();
    for (int j=0;j<n;++j) {
      w.scratch(j,j)=1.0+nugget;
      for (int i=j+1;i<n;++i) {
        const double d=distance2(w.k,i,w.k,j,w.knorm(i)+w.knorm(j),w.scratch(i,j));
        w.scratch(i,j)=kernel(d,gamma,beta,i-j);
        if (cache) {
          cache->cov(i,j)=w.scratch(i,j);
          cache->dist(i,j)=d;
        }
      }
    }
  }
}

// chol_store is an optional N by N column-major buffer owned by the engine.
inline void forward(const Mat& qraw,const Mat& kraw,const Mat& v,
                    double gamma,double beta,double nugget,bool normalize,double eps,
                    double* chol_store,Mat& out,Work& w,TrainCache* cache=nullptr,
                    const Spatial* spatial=nullptr) {
  if (cache) {
    cache->factor=nullptr; // A failed forward must never leave a valid cache.
    if (!chol_store) throw std::invalid_argument("PPGP training cache requires factor storage");
  }
  validate(qraw,kraw,v,gamma,beta,nugget,eps);
  const int n=kraw.rows();
  if (cache) cache->resize(n,!spatial);
  build_keys(qraw,kraw,gamma,beta,nugget,normalize,eps,w,cache,spatial);
  Eigen::LLT<Eigen::Ref<Mat>> chol(w.scratch);
  if (chol.info()!=Eigen::Success)
    throw std::runtime_error("PPGP covariance Cholesky failed: increase nugget");
  w.scratch.triangularView<Eigen::StrictlyUpper>().setZero();
  const Factor ll(w.scratch.data(),n,n);
  if (chol_store) Eigen::Map<Mat>(chol_store,n,n)=ll;
  if (spatial) spatial_cross(*spatial,w,beta,cache);
  else cross_kernel(w,gamma,beta,false,cache);
  solve_prefixes(ll,w.rt,true);
  if (cache) {
    Eigen::Index start=0;
    for (int t=0;t<n;++t) {
      cache->z.segment(start,t+1)=w.rt.col(t).head(t+1);
      start+=t+1;
    }
  }
  Mat& white=cache ? cache->white : w.white;
  white=ll.triangularView<Eigen::Lower>().solve(v);
  out.noalias()=w.rt.transpose()*white;
  if (!out.allFinite()) throw std::runtime_error("PPGP nonfinite attention output");
  if (cache) {
    cache->key_width=kraw.cols();
    cache->spatial=spatial;
    cache->gamma=gamma;
    cache->beta=beta;
    cache->nugget=nugget;
    cache->normalize=normalize;
    cache->eps=eps;
    cache->factor=chol_store;
  }
}

// Pairwise pullback for the additional kernels. The cross entries are
// upper triangular, while the off-diagonal key entries are stored below.
// Each pair contributes to both vector arguments and this head's log rates.
inline void spatial_grad(const Spatial& kernel,double time,Work& w,TrainCache* cache,
                         Mat& dq,Mat& dk,double* dxi,double& dlog_time) {
  const int n=w.q.rows(), d=w.q.cols();
  w.dqt.setZero(d,n);
  w.dkt.setZero(d,n);
  std::fill_n(dxi,kernel.rate.size(),0.0);
  double dt=0.0;
  const Mat& cross=cache ? cache->cov : w.rt;
  for (int t=0;t<n;++t) {
    const double* q=w.qt.col(t).data();
    const double* k=w.kt.col(t).data();
    double* gq=w.dqt.col(t).data();
    double* gk=w.dkt.col(t).data();
    for (int j=0;j<=t;++j) {
      const double* kj=w.kt.col(j).data();
      double* gkj=w.dkt.col(j).data();
      const double g=cross(j,t)*w.bmat(j,t);
      kernel.add_grad(q,kj,d,g,gq,gkj,dxi);
      if (j<t) {
        const double c=cache ? cache->cov(t,j) : kernel.cov(k,kj,d,time*(t-j));
        const double z=-(w.dc(t,j)+w.dc(j,t))*c;
        kernel.add_grad(k,kj,d,z,gk,gkj,dxi);
        if (time>0.0) dt-=(g+z)*(t-j);
      }
    }
  }
  dq=w.dqt.transpose();
  dk=w.dkt.transpose();
  dlog_time=time*dt;
  if (!Eigen::Map<const Vec>(dxi,kernel.rate.size()).allFinite())
    throw std::runtime_error("PPGP nonfinite log-coefficient gradient");
}

// Common derivative of the two kernel matrices. bmat contains the
// query-key adjoint, dc the negative key-key adjoint (before symmetrizing).
inline void kernel_pullback(const Mat& qraw,const Mat& kraw,double gamma,double beta,
                            bool normalize,double eps,Mat& dq,Mat& dk,
                            double& dlog_gamma,double& dlog_beta,Work& w,
                            TrainCache* cache,const Spatial* spatial,double* dxi) {
  const int n=qraw.rows();
  if (spatial) {
    spatial_grad(*spatial,beta,w,cache,dq,dk,dxi,dlog_beta);
    dlog_gamma=dxi[0];
  } else {
    // Turn each cross covariance into its log-kernel adjoint in place.
    const Mat& cross=cache ? cache->cov : w.rt;
    const Mat& distances=cache ? cache->dist : w.scratch;
    double dg=0.0,db=0.0;
    for (int t=0;t<n;++t)
      for (int j=0;j<=t;++j) {
        const double g=cross(j,t)*w.bmat(j,t);
        w.rt(j,t)=g;
        dg-=g*distances(j,t);
        if (beta>0.0) db-=g*double(t-j);
      }
    w.rowsum=w.rt.rowwise().sum();
    w.colsum=w.rt.colwise().sum().transpose();
    dq.noalias()=(2.0*gamma)*(w.rt.transpose()*w.k);
    dk.noalias()=(2.0*gamma)*(w.rt*w.q);
    for (int i=0;i<n;++i) {
      dq.row(i).noalias()-=(2.0*gamma*w.colsum(i))*w.q.row(i);
      dk.row(i).noalias()-=(2.0*gamma*w.rowsum(i))*w.k.row(i);
    }

    // The key covariance is symmetric. Sum each pair of adjoints once
    // and overwrite dc with symmetric weights for the key gradients.
    if (!cache) w.scratch.noalias()=w.k*w.k.transpose();
    for (int j=0;j<n;++j) {
      w.dc(j,j)=0.0;
      for (int i=j+1;i<n;++i) {
        const double d=cache ? cache->dist(i,j) :
          distance2(w.k,i,w.k,j,w.knorm(i)+w.knorm(j),w.scratch(i,j));
        const double cov=cache ? cache->cov(i,j) : kernel(d,gamma,beta,i-j);
        const double g=-(w.dc(i,j)+w.dc(j,i))*cov;
        dg-=g*d;
        if (beta>0.0) db-=g*double(i-j);
        w.dc(i,j)=w.dc(j,i)=g;
      }
    }
    w.rowsum=w.dc.rowwise().sum();
    dk.noalias()+=(2.0*gamma)*(w.dc*w.k);
    for (int i=0;i<n;++i) dk.row(i).noalias()-=(2.0*gamma*w.rowsum(i))*w.k.row(i);
    dlog_gamma=gamma*dg;
    dlog_beta=beta==0.0 ? 0.0 : beta*db;
  }
  pullback_normalization(dq,qraw,w.q,eps,normalize);
  pullback_normalization(dk,kraw,w.k,eps,normalize);
}

// U = L^-T Z, B = L^-T triu(W G^T). Each column t gives C_t^-1 r_t
// and C_t^-1 V_t g_t, padded by zeros. The kernel adjoints are B and
// -sym(U B^T), and dV = U G. No per-prefix inverse is stored.
inline void backward(const Mat& qraw,const Mat& kraw,const Mat& v,const Mat& gout,
                     double gamma,double beta,double nugget,bool normalize,double eps,
                     const double* chol_store,Mat& dq,Mat& dk,Mat& dv,
                     double& dlog_gamma,double& dlog_beta,double& dlog_nugget,Work& w,
                     TrainCache* cache=nullptr,const Spatial* spatial=nullptr,
                     double* dxi=nullptr) {
  if (spatial && !dxi) throw std::invalid_argument("Missing log-coefficient gradient storage");
  if (cache) {
    const double* saved=cache->factor;
    const Eigen::Index n=qraw.rows();
    cache->factor=nullptr;  // Consume once, even if this backward fails.
    if (!saved || saved!=chol_store || cache->key_width!=kraw.cols() ||
        cache->gamma!=gamma || cache->beta!=beta || cache->nugget!=nugget ||
        cache->normalize!=normalize || cache->eps!=eps ||
        cache->cov.rows()!=n || cache->cov.cols()!=n ||
        cache->spatial!=spatial ||
        (!spatial && (cache->dist.rows()!=n || cache->dist.cols()!=n)) ||
        cache->z.size()!=n*(n+1)/2 ||
        cache->white.rows()!=n || cache->white.cols()!=v.cols())
      throw std::invalid_argument("PPGP missing or mismatched training cache");
  }
  validate(qraw,kraw,v,gamma,beta,nugget,eps);
  const int n=qraw.rows();
  if (gout.rows()!=n || gout.cols()!=v.cols() || !gout.allFinite() || !chol_store)
    throw std::invalid_argument("PPGP backward missing factor or incorrectly shaped upstream");
  const Factor ll(chol_store,n,n);
  if (!ll.allFinite() || (ll.diagonal().array()<=0.0).any())
    throw std::runtime_error("PPGP invalid cached Cholesky factor");
  if (spatial) spatial_prepare(w,qraw,kraw,normalize,eps);
  if (cache) {
    if (!spatial) {
      normalize_rows(w.k,kraw,eps,normalize);
      normalize_rows(w.q,qraw,eps,normalize);
    }
    w.umat.resize(n,n);
    Eigen::Index start=0;
    for (int t=0;t<n;++t) {
      w.umat.col(t).head(t+1)=cache->z.segment(start,t+1);
      start+=t+1;
    }
    w.umat.triangularView<Eigen::StrictlyLower>().setZero();
    w.rt.resize(n,n);
    w.rt.triangularView<Eigen::StrictlyLower>().setZero();
  } else {
    if (spatial) spatial_cross(*spatial,w,beta,nullptr);
    else {
      prepare(w,qraw,kraw,normalize,eps);
      cross_kernel(w,gamma,beta,true);
    }
    w.umat=w.rt;
    solve_prefixes(ll,w.umat,true);
    w.white=ll.triangularView<Eigen::Lower>().solve(v);
  }
  solve_prefixes(ll,w.umat,false);
  dv.noalias()=w.umat*gout;
  const Mat& white=cache ? cache->white : w.white;
  w.bmat.noalias()=white*gout.transpose();
  w.bmat.triangularView<Eigen::StrictlyLower>().setZero();
  solve_prefixes(ll,w.bmat,false);
  prefix_product(w);
  dlog_nugget=-nugget*w.dc.trace();

  kernel_pullback(qraw,kraw,gamma,beta,normalize,eps,dq,dk,dlog_gamma,dlog_beta,
                  w,cache,spatial,dxi);
  if (!dq.allFinite() || !dk.allFinite() || !dv.allFinite() ||
      !std::isfinite(dlog_gamma) || !std::isfinite(dlog_beta) || !std::isfinite(dlog_nugget))
    throw std::runtime_error("PPGP nonfinite attention gradient");
}
} // namespace ppgp_core
