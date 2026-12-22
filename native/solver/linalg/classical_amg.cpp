#include "linalg/classical_amg.hpp"
#include "linalg/classical_amg_kernels.hpp"

#include <Eigen/Dense>
#ifdef __APPLE__
#include "linalg/classical_amg_svd_lp64.hpp"
#define ACCELERATE_NEW_LAPACK
#define ACCELERATE_LAPACK_ILP64
#include <Accelerate/Accelerate.h>
#endif
#include <numeric>
#include <optional>
#include <utility>

namespace tpmshx::classical_detail {
namespace {
using Vector=std::vector<double>;
struct Csr {
    int rows=0,cols=0;
    std::vector<int> ptr,col;
    Vector val;
    Csr()=default;
    Csr(int m,int n,std::size_t nnz):rows(m),cols(n),ptr(m+1),col(nnz),val(nnz) {}
    explicit Csr(const PressureSystem& a):rows(static_cast<int>(a.rhs.size())),cols(rows),
        ptr(a.row_offsets),col(a.columns),val(a.values) {}
    void trim() { col.resize(ptr.back());val.resize(ptr.back()); }
    std::size_t bytes() const {return (ptr.size()+col.size())*sizeof(int)+val.size()*sizeof(double);}
};

struct CsrView {
    int rows=0,cols=0;
    const int* ptr=nullptr;
    const int* col=nullptr;
    const double* val=nullptr;
    explicit CsrView(const PressureSystem& a)
        :rows(static_cast<int>(a.rhs.size())),cols(rows),
         ptr(a.row_offsets.data()),col(a.columns.data()),val(a.values.data()) {}
    explicit CsrView(const Csr& a)
        :rows(a.rows),cols(a.cols),ptr(a.ptr.data()),col(a.col.data()),val(a.val.data()) {}
};

int index_count(std::size_t n) {
    if(n>static_cast<std::size_t>(std::numeric_limits<int>::max()))
        throw std::length_error("classical AMG CSR index range exceeded");
    return static_cast<int>(n);
}

void finite(const Vector& x) {
    for(double value:x)if(!std::isfinite(value))throw std::domain_error("nonfinite classical AMG arithmetic");
}

void multiply_into(const CsrView& a,const Vector& x,Vector& result) {
    const double* xp=x.data();
    double* rp=result.data();
    for(int i=0;i<a.rows;++i) {
        double sum=0.;
        const int begin=a.ptr[i],end=a.ptr[i+1];
        for(int k=begin;k<end;++k) sum+=a.val[k]*xp[a.col[k]];
        rp[i]=sum;
    }
}

void residual_into(const CsrView& a,const Vector& x,const Vector& b,Vector& result) {
    const double* xp=x.data();
    const double* bp=b.data();
    double* rp=result.data();
    for(int i=0;i<a.rows;++i) {
        double sum=0.;
        const int begin=a.ptr[i],end=a.ptr[i+1];
        for(int k=begin;k<end;++k) sum+=a.val[k]*xp[a.col[k]];
        rp[i]=bp[i]-sum;
    }
}

void multiply_add_into(const CsrView& a,const Vector& x,Vector& target) {
    const double* xp=x.data();
    double* tp=target.data();
    for(int i=0;i<a.rows;++i) {
        double sum=0.;
        const int begin=a.ptr[i],end=a.ptr[i+1];
        for(int k=begin;k<end;++k) sum+=a.val[k]*xp[a.col[k]];
        tp[i]+=sum;
    }
}

Csr transpose(const Csr& a) {
    Csr result(a.cols,a.rows,a.val.size());
    original::csr_tocsc(a.rows,a.cols,a.ptr.data(),a.col.data(),a.val.data(),
                       result.ptr.data(),result.col.data(),result.val.data());
    return result;
}

Csr product(const Csr& a,const Csr& b) {
    const auto nnz=original::csr_matmat_maxnnz(a.rows,b.cols,a.ptr.data(),a.col.data(),b.ptr.data(),b.col.data());
    index_count(static_cast<std::size_t>(nnz));
    Csr result(a.rows,b.cols,static_cast<std::size_t>(nnz));
    original::csr_matmat(a.rows,b.cols,a.ptr.data(),a.col.data(),a.val.data(),
        b.ptr.data(),b.col.data(),b.val.data(),result.ptr.data(),result.col.data(),result.val.data());
    result.trim();finite(result.val);return result;
}

Csr without_zeros(const Csr& a,bool diagonal=false,bool sort=false) {
    Csr result(a.rows,a.cols,0);
    std::vector<std::pair<int,double>> row;
    for(int i=0;i<a.rows;++i) {
        row.clear();
        for(int k=a.ptr[i];k<a.ptr[i+1];++k)
            if(a.val[k]!=0. && (!diagonal || a.col[k]!=i))row.emplace_back(a.col[k],a.val[k]);
        if(sort)std::sort(row.begin(),row.end());
        for(const auto& item:row) {result.col.push_back(item.first);result.val.push_back(item.second);}
        result.ptr[i+1]=index_count(result.col.size());
    }
    return result;
}

Csr strength(const Csr& a) {
    Csr s(a.rows,a.cols,a.val.size());
    original::classical_strength_of_connection_abs(a.rows,.25,a.ptr.data(),index_count(a.ptr.size()),
        a.col.data(),index_count(a.col.size()),a.val.data(),index_count(a.val.size()),
        s.ptr.data(),index_count(s.ptr.size()),s.col.data(),index_count(s.col.size()),s.val.data(),index_count(s.val.size()));
    s.trim();
    // pyamg.strength: magnitude, reciprocal maximum row scaling, then eliminate zeros.
    for(int i=0;i<s.rows;++i) {
        double maximum=0.;
        for(int k=s.ptr[i];k<s.ptr[i+1];++k) {s.val[k]=std::abs(s.val[k]);maximum=std::max(maximum,s.val[k]);}
        const double inverse=maximum!=0.?1./maximum:0.;
        for(int k=s.ptr[i];k<s.ptr[i+1];++k)s.val[k]*=inverse;
    }
    return without_zeros(s);
}

std::vector<int> splitting(const Csr& s) {
    // remove_diagonal goes through COO -> CSR, sorting this graph only.
    const Csr graph=without_zeros(s,true,true), back=transpose(graph);
    std::vector<int> influence(s.rows,0),split(s.rows);
    original::rs_cf_splitting(s.rows,graph.ptr.data(),index_count(graph.ptr.size()),
        graph.col.data(),index_count(graph.col.size()),back.ptr.data(),index_count(back.ptr.size()),
        back.col.data(),index_count(back.col.size()),influence.data(),s.rows,split.data(),s.rows);
    return split;
}

Csr interpolation(const Csr& a,Csr s,const std::vector<int>& split,int coarse_count) {
    original::remove_strong_FF_connections(a.rows,s.ptr.data(),index_count(s.ptr.size()),
        s.col.data(),index_count(s.col.size()),s.val.data(),index_count(s.val.size()),split.data(),a.rows);
    s=without_zeros(s);
    std::fill(s.val.begin(),s.val.end(),1.);
    Csr masked(a.rows,a.cols,s.val.size()+a.val.size());
    original::csr_binop_csr(a.rows,a.cols,s.ptr.data(),s.col.data(),s.val.data(),
        a.ptr.data(),a.col.data(),a.val.data(),masked.ptr.data(),masked.col.data(),masked.val.data(),std::multiplies<double>{});
    masked.trim();
    Csr p(a.rows,coarse_count,0);
    original::rs_classical_interpolation_pass1(a.rows,masked.ptr.data(),index_count(masked.ptr.size()),
        masked.col.data(),index_count(masked.col.size()),split.data(),a.rows,p.ptr.data(),index_count(p.ptr.size()));
    p.col.resize(p.ptr.back());p.val.resize(p.ptr.back());
    original::rs_classical_interpolation_pass2(a.rows,a.ptr.data(),index_count(a.ptr.size()),
        a.col.data(),index_count(a.col.size()),a.val.data(),index_count(a.val.size()),
        masked.ptr.data(),index_count(masked.ptr.size()),masked.col.data(),index_count(masked.col.size()),
        masked.val.data(),index_count(masked.val.size()),split.data(),a.rows,p.ptr.data(),index_count(p.ptr.size()),
        p.col.data(),index_count(p.col.size()),p.val.data(),index_count(p.val.size()),true);
    finite(p.val);return p;
}

void symmetric_gauss_seidel(const Csr& a,const Vector& diag,const Vector& inv_diag,const Vector& b,Vector& x) {
    const int n=a.rows;
    const int* ptr=a.ptr.data();
    const int* col=a.col.data();
    const double* val=a.val.data();
    const double* dp=diag.data();
    const double* idp=inv_diag.data();
    const double* bp=b.data();
    double* xp=x.data();
    for(int i=0;i<n;++i) {
        const double inv_d=idp[i];
        if(inv_d==0.)continue;
        double sum=0.;
        const int begin=ptr[i],end=ptr[i+1];
        for(int k=begin;k<end;++k) sum+=val[k]*xp[col[k]];
        xp[i]=(bp[i]-(sum-dp[i]*xp[i]))*inv_d;
    }
    for(int i=n-1;i>=0;--i) {
        const double inv_d=idp[i];
        if(inv_d==0.)continue;
        double sum=0.;
        const int begin=ptr[i],end=ptr[i+1];
        for(int k=begin;k<end;++k) sum+=val[k]*xp[col[k]];
        xp[i]=(bp[i]-(sum-dp[i]*xp[i]))*inv_d;
    }
}

double dot(const Vector& a,const Vector& b) {
#ifdef __APPLE__
    double result=cblas_ddot(static_cast<__LAPACK_int>(a.size()),a.data(),1,b.data(),1);
#else
    const Eigen::Map<const Eigen::VectorXd> va(a.data(),static_cast<Eigen::Index>(a.size()));
    const Eigen::Map<const Eigen::VectorXd> vb(b.data(),static_cast<Eigen::Index>(b.size()));
    const double result=va.dot(vb);
#endif
    if(!std::isfinite(result))throw std::domain_error("nonfinite classical BiCGStab dot product");
    return result;
}
double norm(const Vector& a) {return std::sqrt(dot(a,a));}
} // namespace

struct ClassicalAmg::Impl {
    struct Level {
        Csr a,p,r;
        Vector diag,inv_diag,x,res,coarse_b;
    };
    std::vector<Level> levels;
    using CoarseMatrix=Eigen::Matrix<double,Eigen::Dynamic,Eigen::Dynamic,Eigen::RowMajor>;
    std::optional<CoarseMatrix> coarse_inverse;
    Vector r_buf,shadow_buf,p_buf,v_buf,phat_buf,s_buf,shat_buf,t_buf;
    explicit Impl(const PressureSystem& system) {
        levels.push_back({Csr(system),{},{},{},{},{},{},{}});
        // Locked pyamg.ruge_stuben_solver: max_levels=30, max_coarse=200.
        while(levels.size()<30 && levels.back().a.rows>200) {
            auto& level=levels.back();
            Csr s=strength(level.a);const auto cf=splitting(s);
            const int count=std::accumulate(cf.begin(),cf.end(),0);
            if(count==0 || count==level.a.rows)break;
            level.p=interpolation(level.a,std::move(s),cf,count);level.r=transpose(level.p);
            // Original Python expression is (R @ A) @ P. Preserve its unsorted CSR order.
            Csr next=product(product(level.r,level.a),level.p);
            levels.push_back({std::move(next),{},{},{},{},{},{},{}});
        }
        for(std::size_t i=0;i<levels.size();++i) {
            auto& lv=levels[i];
            const int rows=lv.a.rows;
            lv.x.resize(rows);
            if(i+1<levels.size()) {
                lv.res.resize(rows);
                lv.coarse_b.resize(lv.r.rows);
                lv.diag.assign(rows,0.);
                lv.inv_diag.assign(rows,0.);
                for(int r=0;r<rows;++r) {
                    for(int k=lv.a.ptr[r];k<lv.a.ptr[r+1];++k) {
                        if(lv.a.col[k]==r) {
                            const double d=lv.a.val[k];
                            lv.diag[r]=d;
                            lv.inv_diag[r]=d!=0.?1./d:0.;
                            break;
                        }
                    }
                }
            }
        }
    }
    void cycle(std::size_t index,const Vector& b) {
        auto& level=levels[index];
        std::fill(level.x.begin(),level.x.end(),0.);
        if(index+1==levels.size()) {
            if(!coarse_inverse) {
                Eigen::MatrixXd dense=Eigen::MatrixXd::Zero(level.a.rows,level.a.cols);
                for(int i=0;i<level.a.rows;++i)
                    for(int k=level.a.ptr[i];k<level.a.ptr[i+1];++k)dense(i,level.a.col[k])=level.a.val[k];
#ifdef __APPLE__
                // SciPy's DGESDD uses LP64; the NumPy BLAS operations use ILP64.
                // Keep the SVD in its own translation unit and preserve pinv's layout.
                const __LAPACK_int n=static_cast<__LAPACK_int>(dense.rows());
                Eigen::MatrixXd u(n,n),vt(n,n);Eigen::VectorXd singular(n);
                coarse_svd_lp64(dense,u,singular,vt);
                const double threshold=static_cast<double>(n)*std::numeric_limits<double>::epsilon()*singular[0];
                for(__LAPACK_int j=0;j<n;++j) {
                    const double inverse=singular[j]>threshold?1./singular[j]:0.;
                    for(__LAPACK_int i=0;i<n;++i)u(i,j)*=inverse;
                }
                // SciPy 1.18 pinv: Vh.T @ ((1/s)[:,None] * U.T), in C order.
                CoarseMatrix inverse_matrix=CoarseMatrix::Zero(n,n);
                cblas_dgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,n,n,n,1.,vt.data(),n,
                            u.data(),n,0.,inverse_matrix.data(),n);
#else
                CoarseMatrix inverse_matrix;
                Eigen::PartialPivLU<Eigen::MatrixXd> lu(dense);
                if(lu.rcond()>1e-10) {
                    inverse_matrix=lu.inverse();
                } else {
                    Eigen::BDCSVD<Eigen::MatrixXd,Eigen::ComputeThinU|Eigen::ComputeThinV> svd(dense);
                    const auto singular=svd.singularValues();
                    const double threshold=static_cast<double>(std::max(dense.rows(),dense.cols()))*
                        std::numeric_limits<double>::epsilon()*singular[0];
                    Eigen::MatrixXd left=svd.matrixU();
                    for(Eigen::Index j=0;j<singular.size();++j)
                        left.col(j)*=singular[j]>threshold?1./singular[j]:0.;
                    inverse_matrix=svd.matrixV()*left.transpose();
                }
#endif
                if(!inverse_matrix.allFinite())throw std::domain_error("nonfinite classical AMG coarse pseudo-inverse");
                coarse_inverse.emplace(std::move(inverse_matrix));
            }
            const Eigen::Map<const Eigen::VectorXd> rhs(b.data(),static_cast<Eigen::Index>(b.size()));
            Eigen::Map<Eigen::VectorXd> solved(level.x.data(),static_cast<Eigen::Index>(level.x.size()));
#ifdef __APPLE__
            cblas_dgemv(CblasRowMajor,CblasNoTrans,static_cast<__LAPACK_int>(rhs.size()),
                static_cast<__LAPACK_int>(rhs.size()),1.,coarse_inverse->data(),
                static_cast<__LAPACK_int>(rhs.size()),rhs.data(),1,0.,solved.data(),1);
#else
            solved.noalias()=(*coarse_inverse)*rhs;
#endif
            return;
        }
        symmetric_gauss_seidel(level.a,level.diag,level.inv_diag,b,level.x);
        residual_into(CsrView(level.a),level.x,b,level.res);
        multiply_into(CsrView(level.r),level.res,level.coarse_b);
        cycle(index+1,level.coarse_b);
        multiply_add_into(CsrView(level.p),levels[index+1].x,level.x);
        symmetric_gauss_seidel(level.a,level.diag,level.inv_diag,b,level.x);
    }
    const Vector& apply(const Vector& b) {cycle(0,b);return levels.front().x;}
};

ClassicalAmg::ClassicalAmg(const PressureSystem& a):impl_(std::make_unique<Impl>(a)) {}
ClassicalAmg::ClassicalAmg(const ClassicalAmg& other):impl_(std::make_unique<Impl>(*other.impl_)) {}
ClassicalAmg::~ClassicalAmg()=default;
PressureSystem ClassicalAmg::construction_system() const {
    const auto& a=impl_->levels.front().a;
    return {a.ptr,a.col,a.val,Vector(static_cast<std::size_t>(a.rows),0.),{}};
}

std::size_t ClassicalAmg::bytes() const {
    std::size_t total=0;
    for(const auto& level:impl_->levels)total+=level.a.bytes()+level.p.bytes()+level.r.bytes()+level.x.size()*sizeof(double);
    if(impl_->coarse_inverse)total+=static_cast<std::size_t>(impl_->coarse_inverse->size())*sizeof(double);
    return total;
}

KrylovResult ClassicalAmg::solve(const PressureSystem& system,const Vector& rhs,double tolerance,std::size_t maximum) {
    // Translation of SciPy bicgstab using zero-copy CSR view and pre-allocated workspace.
    const CsrView a(system);
    const std::size_t n=rhs.size();
    KrylovResult result;result.x.assign(n,0.);
    const double bnorm=norm(rhs),atol=tolerance*bnorm;
    if(bnorm==0.)return result;
    const double tiny=std::numeric_limits<double>::epsilon()*std::numeric_limits<double>::epsilon();
    auto& r=impl_->r_buf;
    auto& shadow=impl_->shadow_buf;
    auto& p=impl_->p_buf;
    auto& v=impl_->v_buf;
    auto& phat=impl_->phat_buf;
    auto& s=impl_->s_buf;
    auto& shat=impl_->shat_buf;
    auto& t=impl_->t_buf;
    r=rhs;shadow=rhs;p.resize(n);v.resize(n);phat.resize(n);s.resize(n);shat.resize(n);t.resize(n);
    double previous=0.,omega=0.,alpha=0.;
    for(std::size_t iteration=0;iteration<maximum;++iteration) {
        result.iterations=iteration;
        if(norm(r)<atol) {finite(result.x);return result;}
        const double rho=dot(shadow,r);
        if(std::abs(rho)<tiny) {result.info=-10;return result;}
        if(iteration>0) {
            if(std::abs(omega)<tiny) {result.info=-11;return result;}
            const double beta=(rho/previous)*(alpha/omega);
            for(std::size_t i=0;i<n;++i) p[i]=r[i]+beta*(p[i]-omega*v[i]);
        } else {
            std::copy_n(r.data(),n,p.data());
        }
        const auto& phat_ref=impl_->apply(p);
        std::copy_n(phat_ref.data(),n,phat.data());
        multiply_into(a,phat,v);
        const double rv=dot(shadow,v);
        if(rv==0.) {result.info=-11;return result;}
        alpha=rho/rv;
        for(std::size_t i=0;i<n;++i) {
            const double ri=r[i]-alpha*v[i];
            r[i]=ri;s[i]=ri;
        }
        result.iterations=iteration+1;
        if(norm(s)<atol) {
            for(std::size_t i=0;i<n;++i) result.x[i]+=alpha*phat[i];
            finite(result.x);return result;
        }
        const auto& shat_ref=impl_->apply(s);
        std::copy_n(shat_ref.data(),n,shat.data());
        multiply_into(a,shat,t);
        omega=dot(t,s)/dot(t,t);
        if(!std::isfinite(omega))throw std::domain_error("nonfinite classical BiCGStab omega");
        for(std::size_t i=0;i<n;++i) {
            result.x[i]+=alpha*phat[i]+omega*shat[i];
            r[i]-=omega*t[i];
        }
        previous=rho;
    }
    finite(result.x);finite(r);
    result.info=static_cast<int>(maximum);return result;
}
} // namespace tpmshx::classical_detail
