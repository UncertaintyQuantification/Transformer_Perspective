// [[Rcpp::depends(RcppEigen)]]
// [[Rcpp::plugins(cpp14)]]
#define EIGEN_DONT_PARALLELIZE
#include <RcppEigen.h>
#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>
#include <vector>

// All arrays belong to stack objects, Eigen matrices or std::vectors.
// There are no external pointers or static workspaces. Only the current
// context/query episode has an attention tape. All arithmetic uses doubles.
namespace fp {
using Mat = Eigen::MatrixXd;
using Vec = Eigen::VectorXd;
using Indices = std::vector<int>;
using Rcpp::List;
using Rcpp::as;
using Rcpp::Named;
using Rcpp::stop;
struct Layer {
    Mat W, aux;        // fused embedding and per-head biases, log gains and feedback
    Mat u, b;          // value encoder, one column per head
    Vec w, out_bias;   // affine readout of concatenated head outputs
};
using Net = std::vector<Layer>;
inline void require(bool ok, const char* s) { if (!ok) stop("%s", s); }

Net read_net(const List& params, int p) {
    require(params.size()>0 && params.size()<=16, "Invalid depth.");
    Net net;
    int width=0, heads=0, extra=0;
    for (int l=0; l<params.size(); ++l) {
        List a=params[l];
        Mat W=as<Mat>(a["W"]), aux=as<Mat>(a["aux"]);
        Mat u=as<Mat>(a["u"]), bias=as<Mat>(a["b"]);
        Vec w=as<Vec>(a["w"]), out_bias=as<Vec>(a["out_bias"]);
        if (l==0) { width=W.cols(); heads=aux.cols(); extra=u.rows(); }
        require(heads>0 && width>0 && width%heads==0 && W.rows()==(l==0?p:width)
                && W.cols()==width && aux.cols()==heads && aux.rows()==width/heads+1+(l>0)
                && W.allFinite() && aux.allFinite(), "Invalid embedding parameters.");
        require(u.rows()==extra && bias.rows()==extra && u.cols()==heads && bias.cols()==heads
                && w.size()==heads*(u.rows()+1) && out_bias.size()==1 && u.allFinite()
                && bias.allFinite() && w.allFinite() && out_bias.allFinite(),
                "Invalid value encoder or affine readout.");
        net.push_back({W,aux,u,bias,w,out_bias});
    }
    return net;
}
List export_net(const Net& net) {
    List out(net.size());
    for (size_t l=0; l<net.size(); ++l) {
        out[l]=List::create(Named("W")=net[l].W,Named("aux")=net[l].aux,
            Named("u")=net[l].u,Named("b")=net[l].b,Named("w")=net[l].w,
            Named("out_bias")=net[l].out_bias);
    }
    return out;
}
Net zeros_like(const Net& net) {
    Net a=net;
    for (auto& l:a) {
        l.W.setZero(); l.aux.setZero(); l.u.setZero(); l.b.setZero();
        l.w.setZero(); l.out_bias.setZero();
    }
    return a;
}
void check_xy(const Mat& X, const Vec& y) {
    require(X.rows()>=2 && X.cols()>0 && X.rows()==y.size() &&
            X.allFinite() && y.allFinite(), "Invalid input or response.");
}
struct Head {
    Mat A, V;
    Vec invnorm, gain;
};
struct Cache {
    Mat act, H, O;
    Vec feedback;
    std::vector<Head> heads;
};
// Each head sees only the context responses. Its first value coordinate is
// the raw response and any additional coordinates are learned functions of z.
struct Episode {
    Mat X;
    Vec y;
    int n, b;
    std::vector<Cache> tape;
    Vec run(const Net& net, const Vec* targets=nullptr, Net* grad=nullptr,
            double loss_scale=1.0) {
        const int depth=net.size(), width=net[0].W.cols(), heads=net[0].aux.cols();
        const int dk=width/heads, extra=net[0].u.rows(), dv=extra+1;
        require(n>0 && b>0 && X.rows()==n+b && y.size()==n,"Invalid episode.");
        const double mean=y.mean();
        const double sd=std::max(1e-12,std::sqrt((y.array()-mean).square().mean()));
        Vec z;
        if (extra) z=((y.array()-mean)/sd).matrix();
        // Prediction needs only the preceding embedding and one head's attention map.
        const int slots=grad?depth:std::min(depth,2);
        tape.resize(slots);
        Vec pred(b);
        for (int l=0;l<depth;++l) {
            const Layer& par=net[l];
            const Mat& input=l?tape[(l-1)%slots].H:X;
            Cache& c=tape[l%slots];
            c.heads.resize(grad?heads:1);
            c.act.noalias()=input*par.W;
            for (int h=0;h<heads;++h)
                c.act.middleCols(h*dk,dk).rowwise()+=par.aux.col(h).head(dk).transpose();
            c.act=c.act.array().tanh().matrix();
            c.H=c.act;
            if (l) {
                c.H+=input;
                c.feedback=((pred.array()-mean)/sd).tanh().matrix();
            }
            c.O.resize(b,heads*dv);
            for (int h=0;h<heads;++h) {
                Head& a=c.heads[grad?h:0];
                auto E=c.H.middleCols(h*dk,dk);
                if (dk>1) {
                    a.invnorm=(E.rowwise().squaredNorm().array()+1e-12).rsqrt().matrix();
                    E.array().colwise()*=a.invnorm.array();
                }
                a.gain=Vec::Constant(b,par.aux(dk,h));
                if (l) a.gain+=par.aux(dk+1,h)*c.feedback;
                a.gain=a.gain.array().exp().matrix();
                // Query and key rows are disjoint. Each head has its own softmax.
                a.A.noalias()=E.bottomRows(b)*E.topRows(n).transpose();
                a.A.array().colwise()*=a.gain.array();
                Vec mx=a.A.rowwise().maxCoeff();
                a.A.colwise()-=mx;
                a.A=a.A.array().exp().matrix();
                Vec den=a.A.rowwise().sum();
                a.A.array().colwise()/=den.array();
                a.V.resize(n,dv);
                a.V.col(0)=y;
                if (extra) {
                    auto F=a.V.rightCols(extra);
                    F.noalias()=z*par.u.col(h).transpose();
                    F.rowwise()+=par.b.col(h).transpose();
                    F=F.array().tanh().matrix();
                }
                c.O.middleCols(h*dv,dv).noalias()=a.A*a.V;
            }
            // O = [A_1 V_1, ..., A_H V_H]. No activation or fixed bypass.
            pred.noalias()=c.O*par.w;
            pred.array()+=par.out_bias[0];
            require(pred.allFinite(),"Nonfinite attention output. Reduce learning rates.");
        }
        if (!grad) return pred;
        require(targets && targets->size()==b && loss_scale>0,"Invalid loss.");
        Vec dp=(pred-*targets)*(2.0/(b*loss_scale*loss_scale));
        Mat dh=Mat::Zero(n+b,width);
        for (int l=depth-1;l>=0;--l) {
            const Mat& input=l?tape[l-1].H:X;
            const Cache& c=tape[l];
            const Layer& par=net[l];
            Layer& g=(*grad)[l];
            g.w.noalias()=c.O.transpose()*dp;
            g.out_bias[0]=dp.sum();
            Vec prev=Vec::Zero(b);
            for (int h=0;h<heads;++h) {
                const Head& a=c.heads[h];
                const auto E=c.H.middleCols(h*dk,dk);
                Mat dO=dp*par.w.segment(h*dv,dv).transpose();
                Mat ds=dO*a.V.transpose();
                if (extra) {
                    Mat dF=a.A.transpose()*dO.rightCols(extra);
                    dF.array()*=1.-a.V.rightCols(extra).array().square();
                    g.u.col(h).noalias()=dF.transpose()*z;
                    g.b.col(h)=dF.colwise().sum().transpose();
                }
                Vec avg=(ds.array()*a.A.array()).rowwise().sum();
                ds.colwise()-=avg;
                ds.array()*=a.A.array();
                ds.array().colwise()*=a.gain.array();
                Mat dq=ds*E.topRows(n);
                Vec dt=(dq.array()*E.bottomRows(b).array()).rowwise().sum();
                g.aux(dk,h)=dt.sum();
                if (l) {
                    g.aux(dk+1,h)=dt.dot(c.feedback);
                    prev+=par.aux(dk+1,h)*dt;
                }
                auto de=dh.middleCols(h*dk,dk);
                de.bottomRows(b)+=dq;
                de.topRows(n).noalias()+=ds.transpose()*E.bottomRows(b);
                if (dk>1) {
                    Vec dot=(de.array()*E.array()).rowwise().sum();
                    de.array()-=E.array().colwise()*dot.array();
                    de.array().colwise()*=a.invnorm.array();
                }
            }
            if (l) dp=(prev.array()/sd*(1.-c.feedback.array().square())).matrix();
            Mat dz=(dh.array()*(1.0-c.act.array().square())).matrix();
            g.W.noalias()=input.transpose()*dz;
            for (int h=0;h<heads;++h)
                g.aux.col(h).head(dk)=dz.middleCols(h*dk,dk).colwise().sum().transpose();
            if (l) dh.noalias()+=dz*par.W.transpose();
        }
        return pred;
    }
    void gather(const Mat& x, const Vec& v, const Indices& order, int count, Vec& truth) {
        n=static_cast<int>(order.size())-count; b=count;
        require(n>=2 && b>0, "Use a smaller query batch.");
        X.resize(n+b,x.cols()); y.resize(n); truth.resize(b);
        for (int i=0;i<n+b;++i) {
            X.row(i)=x.row(order[i]);
            if (i<n) y[i]=v[order[i]]; else truth[i-n]=v[order[i]];
        }
    }
};

// Newton-Schulz quintic used by Muon. Here W is input-by-output, i.e.
// transposed relative to the usual output-by-input optimizer convention.
Mat muon_dir(const Mat& direction) {
    const bool flip=direction.rows()>direction.cols();
    Mat Z;
    if (flip) Z=direction.transpose(); else Z=direction;
    Z/=Z.norm()+1e-7;
    for (int j=0;j<5;++j) {
        Mat A=Z*Z.transpose();
        Mat P=(-4.7750)*A+2.0315*(A*A);
        Z=(3.4445*Z+P*Z).eval();
    }
    Z*=std::sqrt(std::max(1.0,double(direction.cols())/direction.rows()));
    if (flip) return Z.transpose().eval();
    return Z;
}
struct Settings {
    int steps,batch,check,patience,threshold;
    double lr_m,lr_a,decay,clip,momentum;
    explicit Settings(const List& opt) :
        steps(as<int>(opt["steps"])),batch(as<int>(opt["batch"])),
        check(as<int>(opt["check_every"])),patience(as<int>(opt["patience"])),
        threshold(as<int>(opt["muon_min"])),lr_m(as<double>(opt["lr_muon"])),
        lr_a(as<double>(opt["lr_adamw"])),decay(as<double>(opt["weight_decay"])),
        clip(as<double>(opt["grad_clip"])),momentum(as<double>(opt["momentum"])) {
        require(steps>0 && steps<=10000000 && check>0 && batch>0 &&
                threshold>=1 && patience>=0 && lr_m>0 && lr_a>0 &&
                decay>=0 && clip>0 && momentum>0 && momentum<1 &&
                std::isfinite(lr_m+lr_a+decay+clip), "Invalid training settings.");
    }
};
template<typename M>
void adamw(M& p, const M& g, M& m, M& v, double lr, double wd, int t) {
    const double b1=0.90,b2=0.999;
    m=b1*m+(1.-b1)*g;
    v.array()=b2*v.array()+(1.-b2)*g.array().square();
    p*=1.0-lr*wd;
    p.array()-=lr*(m.array()/(1.-std::pow(b1,t)))/
        ((v.array()/(1.-std::pow(b2,t))).sqrt()+1e-8);
}
void step(Net& net, Net& grad, Net& m, Net& v, const Settings& o, int t) {
    double norm2=0.;
    for (const auto& g:grad) {
        norm2+=g.W.squaredNorm()+g.aux.squaredNorm();
        norm2+=g.u.squaredNorm()+g.b.squaredNorm()+g.w.squaredNorm()+g.out_bias.squaredNorm();
    }
    require(std::isfinite(norm2),"Nonfinite gradients. Check inputs and learning rates.");
    const double scale=std::min(1.,o.clip/(std::sqrt(norm2)+1e-16));
    const int warm=std::max(1,std::min(o.steps/10,40));
    const double progress=double(t-warm)/std::max(1,o.steps-warm);
    const double mult=t<=warm?double(t)/warm:.05+.475*(1.+std::cos(3.141592653589793*progress));
    const double lm=o.lr_m*mult, la=o.lr_a*mult;
    for (size_t l=0;l<net.size();++l) {
        Layer& a=net[l]; Layer& g=grad[l];
        g.W*=scale; g.aux*=scale;
        if (a.W.size()>=o.threshold) {
            m[l].W=o.momentum*m[l].W+(1.-o.momentum)*g.W;
            Mat dir=(1.-o.momentum)*g.W+o.momentum*m[l].W;
            a.W*=1.-lm*o.decay;
            a.W-=lm*muon_dir(dir);
        } else adamw(a.W,g.W,m[l].W,v[l].W,la,o.decay,t);
        adamw(a.aux,g.aux,m[l].aux,v[l].aux,la,o.decay,t);
        if (a.u.size()) {
            g.u*=scale; g.b*=scale;
            adamw(a.u,g.u,m[l].u,v[l].u,la,o.decay,t);
            adamw(a.b,g.b,m[l].b,v[l].b,la,o.decay,t);
        }
        g.w*=scale; g.out_bias*=scale;
        adamw(a.w,g.w,m[l].w,v[l].w,la,o.decay,t);
        adamw(a.out_bias,g.out_bias,m[l].out_bias,v[l].out_bias,la,o.decay,t);
        require(a.u.allFinite() && a.b.allFinite() && a.w.allFinite()
                && a.out_bias.allFinite() && a.W.allFinite() && a.aux.allFinite(),
                "Nonfinite parameters.");
        const int dk=a.W.cols()/a.aux.cols();
        for (int h=0;h<a.aux.cols();++h) {
            a.aux(dk,h)=std::max(-2.,std::min(8.5,a.aux(dk,h)));
            if (l) a.aux(dk+1,h)=std::max(-2.,std::min(2.,a.aux(dk+1,h)));
        }
    }
}
} // namespace fp

// [[Rcpp::export]]
Rcpp::List fp_fit(const Eigen::Map<Eigen::MatrixXd> X,
                  const Eigen::Map<Eigen::VectorXd> y, Rcpp::IntegerVector is_val,
                  Rcpp::List params, Rcpp::List options, int seed) {
    using namespace fp;
    check_xy(X,y);
    require(is_val.size()==X.rows(),"Invalid split length.");
    Settings o(options);
    Indices train, val;
    for (int i=0;i<is_val.size();++i) {
        require(is_val[i]==0 || is_val[i]==1,"Split must be binary.");
        (is_val[i]?val:train).push_back(i);
    }
    require(train.size()>=3 && !val.empty(),"Need training and validation rows.");
    Mat data=X; Vec response=y;
    const int nq=std::min(o.batch,std::max(1,int(train.size()/5)));
    Indices both=train;
    both.insert(both.end(),val.begin(),val.end());
    Episode tr, hold;
    Vec yq, truth;
    hold.gather(data,response,both,val.size(),truth);
    double sd=std::sqrt((hold.y.array()-hold.y.mean()).square().mean());
    require(sd>1e-12 && std::isfinite(sd),"Training responses have no usable variation.");
    Net net=read_net(params,X.cols()),best=net,m=zeros_like(net),v=m,g=m;
    std::mt19937 engine(static_cast<unsigned int>(seed));
    std::vector<double> history;
    std::vector<int> check_steps;
    int best_step=0, stale=0, last=0;
    double best_loss=std::numeric_limits<double>::infinity();
    for (int t=0;t<=o.steps;++t) {
        if ((t%32)==0) Rcpp::checkUserInterrupt();
        if (t>0) {
            std::shuffle(train.begin(),train.end(),engine);
            tr.gather(data,response,train,nq,yq);
            tr.run(net,&yq,&g,sd);
            step(net,g,m,v,o,t);
        }
        if ((t%o.check)==0 || t==o.steps) {
            double score=std::sqrt((hold.run(net)-truth).squaredNorm()/truth.size());
            require(std::isfinite(score),"Invalid validation RMSE.");
            history.push_back(score);
            check_steps.push_back(t); last=t;
            if (score<best_loss) {
                best_loss=score; best_step=t; best=net; stale=0;
            } else ++stale;
            if (o.patience>0 && stale>=o.patience) break;
        }
    }
    return List::create(Named("params")=export_net(best),Named("best_step")=best_step,
        Named("steps_run")=last,Named("best_val_rmse")=best_loss,
        Named("validation_step")=check_steps,Named("validation_rmse")=history,
        Named("query_batch")=nq);
}

// [[Rcpp::export]]
Eigen::VectorXd fp_predict(const Eigen::Map<Eigen::MatrixXd> X,
                           const Eigen::Map<Eigen::VectorXd> y,
                           const Eigen::Map<Eigen::MatrixXd> Xnew,
                           Rcpp::List params, int chunk) {
    using namespace fp;
    check_xy(X,y);
    require(Xnew.rows()>0 && Xnew.cols()==X.cols() && Xnew.allFinite() && chunk>0,
            "Invalid prediction matrix or chunk size.");
    Net net=read_net(params,X.cols());
    Episode e; e.n=X.rows(); e.y=y;
    Vec out(Xnew.rows());
    for (int i=0;i<Xnew.rows();i+=e.b) {
        Rcpp::checkUserInterrupt();
        e.b=std::min(chunk,int(Xnew.rows()-i));
        e.X.resize(e.n+e.b,X.cols());
        e.X.topRows(e.n)=X;
        e.X.bottomRows(e.b)=Xnew.middleRows(i,e.b);
        out.segment(i,e.b)=e.run(net);
    }
    return out;
}

// Validation hook used by tests/test_core.R for full finite differences.
// [[Rcpp::export]]
Rcpp::List fp_objective(const Eigen::Map<Eigen::MatrixXd> X,
                        const Eigen::Map<Eigen::VectorXd> y,
                        const Eigen::Map<Eigen::MatrixXd> Xq,
                        const Eigen::Map<Eigen::VectorXd> target,
                        Rcpp::List params) {
    using namespace fp;
    check_xy(X,y);
    require(Xq.rows()>0 && Xq.cols()==X.cols() && Xq.rows()==target.size()
            && target.allFinite() && Xq.allFinite(),"Invalid query sample.");
    Episode e; e.n=X.rows(); e.b=Xq.rows(); e.y=y;
    e.X.resize(e.n+e.b,X.cols());
    e.X.topRows(e.n)=X; e.X.bottomRows(e.b)=Xq;
    Net net=read_net(params,X.cols()),g=zeros_like(net);
    Vec truth=target;
    Vec pred=e.run(net,&truth,&g,1.);
    return List::create(Named("loss")=(pred-truth).squaredNorm()/truth.size(),
                        Named("gradient")=export_net(g),Named("pred")=pred);
}
