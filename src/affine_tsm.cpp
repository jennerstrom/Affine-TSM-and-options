#include "affine_tsm.hpp"
#include "math_utils.hpp"
#include <cmath>
#include <complex>
#include <stdexcept>
#include <functional>
#include <limits>
#include <algorithm>

using namespace vecops;
using std::complex;

namespace {

template <typename T>
using TVector = std::vector<T>;

template <typename T>
TVector<T> zeros_like(std::size_t n) {
    return TVector<T>(n, T(0));
}

template <typename T>
TVector<T> vec_add(const TVector<T>& a, const TVector<T>& b) {
    if (a.size() != b.size()) throw std::runtime_error("vec_add: size mismatch");
    TVector<T> out(a.size());
    for (std::size_t i = 0; i < a.size(); ++i) out[i] = a[i] + b[i];
    return out;
}

template <typename T>
TVector<T> vec_axpy(double scalar, const TVector<T>& x, const TVector<T>& y) {
    // out = y + scalar * x
    if (x.size() != y.size()) throw std::runtime_error("vec_axpy: size mismatch");
    TVector<T> out(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) out[i] = y[i] + T(scalar) * x[i];
    return out;
}

template <typename T>
TVector<T> vec_scale(const TVector<T>& x, double s) {
    TVector<T> out(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) out[i] = T(s) * x[i];
    return out;
}

template <typename T>
T dot_TT(const TVector<T>& a, const TVector<T>& b) {
    if (a.size() != b.size()) throw std::runtime_error("dot_TT: size mismatch");
    T acc = T(0);
    for (std::size_t i = 0; i < a.size(); ++i) acc += a[i] * b[i]; // no conjugation
    return acc;
}

template <typename T>
T dot_real_T(const Vector& a, const TVector<T>& b) {
    if (a.size() != b.size()) throw std::runtime_error("dot_real_T: size mismatch");
    T acc = T(0);
    for (std::size_t i = 0; i < a.size(); ++i) acc += T(a[i]) * b[i];
    return acc;
}

template <typename T>
TVector<T> mat_vec(const Matrix& A, const TVector<T>& x) {
    std::size_t rows = A.size();
    if (rows == 0) return {};

    std::size_t cols = A[0].size();
    if (x.size() != cols) throw std::runtime_error("mat_vec: dimension mismatch");

    TVector<T> y(rows, T(0));
    for (std::size_t i = 0; i < rows; ++i) {
        if (A[i].size() != cols) throw std::runtime_error("mat_vec: jagged matrix not supported");
        T sum = T(0);
        for (std::size_t j = 0; j < cols; ++j) {
            sum += T(A[i][j]) * x[j];
        }
        y[i] = sum;
    }
    return y;
}

// Compute A^T * x for real A and T-valued vector x (avoid forming explicit transpose)
template <typename T>
TVector<T> transposed_mat_vec(const Matrix& A, const TVector<T>& x) {
    std::size_t rows = A.size();
    if (rows == 0) return {};
    std::size_t cols = A[0].size();
    if (x.size() != rows) throw std::runtime_error("transposed_mat_vec: dimension mismatch");

    TVector<T> y(cols, T(0));
    for (std::size_t i = 0; i < rows; ++i) {
        if (A[i].size() != cols) throw std::runtime_error("transposed_mat_vec: jagged matrix not supported");
        for (std::size_t j = 0; j < cols; ++j) {
            y[j] += T(A[i][j]) * x[i];
        }
    }
    return y;
}

// beta^T H1 beta (T-valued). H1 is real-valued Tensor3 with shape (d x d x d).
template <typename T>
TVector<T> tensor_prod_beta_T(const Tensor3& H, const TVector<T>& beta, std::size_t d) {
    TVector<T> out(d, T(0));
    for (std::size_t i = 0; i < d; ++i) {
        for (std::size_t j = 0; j < d; ++j) {
            T coeff = beta[i] * beta[j];
            const Vector& hij = H[i][j]; // length d, real
            if (hij.size() != d) throw std::runtime_error("tensor_prod_beta_T: inner length mismatch");
            for (std::size_t k = 0; k < d; ++k) {
                out[k] += coeff * T(hij[k]);
            }
        }
    }
    return out;
}

// theta for T-valued input
template <typename T>
T theta_T(const AffineTSM* self, const TVector<T>& input) {
    const Vector& mu_z = self->getMuZ();
    const Matrix& sigma_z = self->getSigmaZ();
    // mu_z^T * input + 1/2 * input^T * sigma_z * input
    T term1 = dot_real_T(mu_z, input);
    TVector<T> sigx = mat_vec<T>(sigma_z, input);
    T term2 = T(0.5) * dot_TT(input, sigx);
    return std::exp(term1 + term2);
}

// beta RHS for T-valued input (complex path)
template <typename T>
TVector<T> beta_rhs_T(const AffineTSM* self, const TVector<T>& input) {
    const std::size_t d = self->dimension();
    const Matrix& K1    = self->getK1();
    const Tensor3& H1   = self->getH1();
    const Vector& rho1  = self->getRho1();
    const Vector& ell1  = self->getEll1();

    TVector<T> term1 = transposed_mat_vec<T>(K1, input);
    TVector<T> term2 = tensor_prod_beta_T<T>(H1, input, d);
    term2 = vec_scale(term2, 0.5);

    T th  = theta_T(self, input);
    T s   = th - T(1.0);

    TVector<T> term3(d);
    for (std::size_t i = 0; i < d; ++i) term3[i] = T(ell1[i]) * s;

    TVector<T> out(d);
    for (std::size_t i = 0; i < d; ++i)
        out[i] = term1[i] + term2[i] + term3[i] - T(rho1[i]);

    return out;
}

// alpha RHS for T-valued input (complex path)
template <typename T>
T alpha_rhs_T(const AffineTSM* self, const TVector<T>& input) {
    const Vector& K0   = self->getK0();
    const Matrix& H0   = self->getH0();
    const double& rho0 = self->getRho0();
    const double& ell0 = self->getEll0();

    T term1 = dot_real_T(K0, input);
    TVector<T> H0x = mat_vec<T>(H0, input);
    T term2 = T(0.5) * dot_TT(input, H0x);

    T th = theta_T(self, input);
    T term3 = T(ell0) * (th - T(1.0));

    return term1 + term2 + term3 - T(rho0);
}

// Generic RK4 Riccati solver (only used for the complex path now)
template <typename T>
std::pair<T, TVector<T>> riccati_impl(const AffineTSM* self,
                                      TVector<T> w,
                                      double h,
                                      double capT)
{
    TVector<T> beta = std::move(w);
    T alpha = T(0);

    const int steps = static_cast<int>(std::round(capT / h));
    for (int n = 0; n < steps; ++n) {
        TVector<T> k1_b = beta_rhs_T<T>(self, beta);
        T          k1_a = alpha_rhs_T<T>(self, beta);

        TVector<T> k2_b = beta_rhs_T<T>(self, vec_axpy<T>(h * 0.5, k1_b, beta));
        T          k2_a = alpha_rhs_T<T>(self, vec_axpy<T>(h * 0.5, k1_b, beta));

        TVector<T> k3_b = beta_rhs_T<T>(self, vec_axpy<T>(h * 0.5, k2_b, beta));
        T          k3_a = alpha_rhs_T<T>(self, vec_axpy<T>(h * 0.5, k2_b, beta));

        TVector<T> k4_b = beta_rhs_T<T>(self, vec_axpy<T>(h, k3_b, beta));
        T          k4_a = alpha_rhs_T<T>(self, vec_axpy<T>(h, k3_b, beta));

        alpha += T(h / 6.0) * (k1_a + T(2) * k2_a + T(2) * k3_a + k4_a);

        TVector<T> incr = vec_add(
            vec_add(vec_scale(k1_b, h / 6.0), vec_scale(k2_b, h / 3.0)),
            vec_add(vec_scale(k3_b, h / 3.0), vec_scale(k4_b, h / 6.0))
        );
        beta = vec_add(beta, incr);
    }
    return {alpha, beta};
}

// Psi implementation (T-valued)
template <typename T>
T psi_impl(const AffineTSM* self,
           const TVector<T>& u,
           const Vector& X_t,
           double capT) {
    auto ric = riccati_impl<T>(self, u, 0.01, capT);
    // dot between real X_t and T-valued beta
    return std::exp(ric.first + dot_real_T(X_t, ric.second));
}

/* ------------------- Complex adaptive Simpson over [a,b] ------------------- */

static inline std::complex<double>
simpson_estimate_c(const std::function<std::complex<double>(double)>& f,
                   double a, double b,
                   const std::complex<double>& fa,
                   const std::complex<double>& fm,
                   const std::complex<double>& fb)
{
    return (b - a) * (fa + 4.0 * fm + fb) / 6.0;
}

static std::complex<double>
adaptive_simpson_rec_c(const std::function<std::complex<double>(double)>& f,
                       double a, double b,
                       const std::complex<double>& fa,
                       const std::complex<double>& fm,
                       const std::complex<double>& fb,
                       const std::complex<double>& whole,
                       double eps, int depth)
{
    const double m  = 0.5 * (a + b);
    const double lm = 0.5 * (a + m);
    const double rm = 0.5 * (m + b);

    const std::complex<double> flm = f(lm);
    const std::complex<double> frm = f(rm);

    const std::complex<double> left  = simpson_estimate_c(f, a, m,  fa,  flm, fm);
    const std::complex<double> right = simpson_estimate_c(f, m, b,  fm,  frm, fb);
    const std::complex<double> sum   = left + right;

    const double err = std::abs(sum - whole);

    if (depth <= 0 || err <= 15.0 * eps) {
        return sum + (sum - whole) / 15.0; // Richardson
    }

    return adaptive_simpson_rec_c(f, a, m, fa, flm, fm, left,  eps * 0.5, depth - 1)
         + adaptive_simpson_rec_c(f, m, b, fm, frm, fb, right, eps * 0.5, depth - 1);
}

static std::complex<double>
adaptive_simpson_c(const std::function<std::complex<double>(double)>& f,
                   double a, double b,
                   double abs_eps, double rel_eps, int max_depth)
{
    const std::complex<double> fa = f(a);
    const std::complex<double> fb = f(b);
    const double m = 0.5 * (a + b);
    const std::complex<double> fm = f(m);
    const std::complex<double> whole = simpson_estimate_c(f, a, b, fa, fm, fb);

    const double target = std::max(abs_eps, rel_eps * std::abs(whole));
    return adaptive_simpson_rec_c(f, a, b, fa, fm, fb, whole, target, max_depth);
}

} // anonymous namespace

// ----------------------------------------------------
//              Constructors / Assign / Dtor
// ----------------------------------------------------

// Constructor with dimension d (zeros everywhere)
AffineTSM::AffineTSM(size_t d)
    : AffineModel(d),
      rho0_(0.0),
      rho1_(d, 0.0),
      ell0_(0.0),
      ell1_(d, 0.0),
      mu_z_(d, 0.0),
      sigma_z_(vecops::zeros(d, d)) {}

// Constructor with full arguments
AffineTSM::AffineTSM(const Vector& K0,
                     const Matrix& K1,
                     const Matrix& H0,
                     const Tensor3& H1,
                     const double& rho0,
                     const Vector& rho1,
                     const double& ell0,
                     const Vector& ell1,
                     const Vector& mu_z,
                     const Matrix& sigma_z)
    : AffineModel(K0, K1, H0, H1),
      rho0_(rho0),
      rho1_(rho1),
      ell0_(ell0),
      ell1_(ell1),
      mu_z_(mu_z),
      sigma_z_(sigma_z) {}

// Copy constructor
AffineTSM::AffineTSM(const AffineTSM& other)
    : AffineModel(other),
      rho0_(other.rho0_),
      rho1_(other.rho1_),
      ell0_(other.ell0_),
      ell1_(other.ell1_),
      mu_z_(other.mu_z_),
      sigma_z_(other.sigma_z_) {}

// Copy assignment
AffineTSM& AffineTSM::operator=(const AffineTSM& other) {
    if (this != &other) {
        AffineModel::operator=(other);
        rho0_    = other.rho0_;
        rho1_    = other.rho1_;
        ell0_    = other.ell0_;
        ell1_    = other.ell1_;
        mu_z_    = other.mu_z_;
        sigma_z_ = other.sigma_z_;
    }
    return *this;
}

// Destructor
AffineTSM::~AffineTSM() = default;

// ----------------------------------------------------
//                     Accessors / Mutators
// ----------------------------------------------------
const double& AffineTSM::getRho0()   const { return rho0_; }
const Vector& AffineTSM::getRho1()   const { return rho1_; }
const double& AffineTSM::getEll0()   const { return ell0_; }
const Vector& AffineTSM::getEll1()   const { return ell1_; }
const Vector& AffineTSM::getMuZ()    const { return mu_z_; }
const Matrix& AffineTSM::getSigmaZ() const { return sigma_z_; }

void AffineTSM::setRho0(const double& rho0)     { rho0_ = rho0; }
void AffineTSM::setRho1(const Vector& rho1)     { rho1_ = rho1; }
void AffineTSM::setEll0(const double& ell0)     { ell0_ = ell0; }
void AffineTSM::setEll1(const Vector& ell1)     { ell1_ = ell1; }
void AffineTSM::setMuZ(const Vector& mu_z)      { mu_z_ = mu_z; }
void AffineTSM::setSigmaZ(const Matrix& sigmaZ) { sigma_z_ = sigmaZ; }

// ----------------------------------------------------
//                 Real-valued helpers (kept)
// ----------------------------------------------------

// Compute sum_{i,j} beta[i] * beta[j] * H[i][j]  (result is a Vector of length d)
// *** FIXED: explicit component-wise accumulation (no vector operator chaining) ***
std::vector<double>
AffineTSM::tensor_prod_beta(const Tensor3& H, std::vector<double>& beta_, size_t d) {
    std::vector<double> sum(d, 0.0);
    for (size_t i = 0; i < d; ++i) {
        for (size_t j = 0; j < d; ++j) {
            const double coeff = beta_[i] * beta_[j];
            const Vector& hij = H[i][j]; // length d
            if (hij.size() != d) throw std::runtime_error("tensor_prod_beta: inner length mismatch");
            // accumulate directly to avoid any operator* / operator+= surprises
            for (size_t k = 0; k < d; ++k) {
                sum[k] += coeff * hij[k];
            }
        }
    }
    return sum;
}

// MGF of jump sizes (real)
double AffineTSM::theta(Vector input) const {
    const Vector& mu_z = this->getMuZ();
    const Matrix& sigma_z = this->getSigmaZ();
    return std::exp(vecops::dot(mu_z, input) + 0.5 * vecops::dot(input, sigma_z * input));
}

Vector AffineTSM::beta_rhs(Vector input) const {
    const size_t d   = this->dimension();
    const Matrix& K1 = this->getK1();
    const Tensor3& H1 = this->getH1();
    const Vector& rho1 = this->getRho1();
    const Vector& ell1 = this->getEll1();

    return vecops::transpose(K1) * input
         + 0.5 * AffineTSM::tensor_prod_beta(H1, input, d)
         + ell1 * (theta(input) - 1.0)
         - rho1;
}

double AffineTSM::alpha_rhs(Vector input) const {
    const Vector& K0  = this->getK0();
    const Matrix& H0  = this->getH0();
    const double& rho0 = this->getRho0();
    const double& ell0 = this->getEll0();

    return vecops::dot(K0, input)
         + 0.5 * vecops::dot(input, H0 * input)
         + ell0 * (theta(input) - 1.0)
         - rho0;
}

// ----------------------------------------------------
//                 Riccati (real & complex)
// ----------------------------------------------------

// REAL OVERLOAD: original implementation preserved
std::pair<double, Vector>
AffineTSM::riccati_functions(Vector w, double h, double capT) const {
    const size_t d = this->dimension();
    Vector beta = w;
    double alpha = 0.0;

    // Keep these lines to mirror your original code structure
    const Vector&  K0 = this->getK0();
    const Matrix&  K1 = this->getK1();
    const Matrix&  H0 = this->getH0();
    const Tensor3& H1 = this->getH1();

    const int steps = static_cast<int>(std::round(capT / h));
    for (int n = 0; n < steps; ++n) {
        Vector k1_b = beta_rhs(beta);
        double k1_a = alpha_rhs(beta);

        Vector k2_b = beta_rhs(beta + h * k1_b * 0.5);
        double k2_a = alpha_rhs(beta + h * k1_b * 0.5);

        Vector k3_b = beta_rhs(beta + h * k2_b * 0.5);
        double k3_a = alpha_rhs(beta + h * k2_b * 0.5);

        Vector k4_b = beta_rhs(beta + h * k3_b);
        double k4_a = alpha_rhs(beta + h * k3_b);

        alpha += h / 6 * (k1_a + 2 * k2_a + 2 * k3_a + k4_a);
        beta   = beta + h / 6 * (k1_b + 2 * k2_b + 2 * k3_b + k4_b);
    }
    return {alpha, beta};
}

// COMPLEX OVERLOAD: uses the generic templated path
std::pair<complex<double>, CVector>
AffineTSM::riccati_functions(const CVector& w, double h, double capT) const {
    return riccati_impl<complex<double>>(this, w, h, capT);
}

// ----------------------------------------------------
//                         Psi
// ----------------------------------------------------

double AffineTSM::psi(Vector u, Vector X_t, double capT) const {
    // Keep real path identical to original numeric behavior
    auto ric = riccati_functions(u, 0.01, capT);
    return std::exp(ric.first + vecops::dot(ric.second, X_t));
}

complex<double> AffineTSM::psi(const CVector& u, Vector X_t, double capT) const {
    // Complex path via templated implementation
    return psi_impl<complex<double>>(this, u, X_t, capT);
}

// ----------------------------------------------------
//                   G-transform pieces
// ----------------------------------------------------

std::complex<double>
AffineTSM::G_integrand(Vector a, Vector b, Vector X_t, double v, double y, double capT) const {
    using vecops::make_complex;
    using vecops::operator*; // for (double * Vector)

    // make_complex(real=a, imag=v*b), then multiply by e^{i v y} and 1/v
    return psi(make_complex(a, v * b), X_t, capT)
         * std::exp(std::complex<double>(0.0, -v * y))
         * (1.0 / v);
}

std::complex<double>
AffineTSM::G_transform(Vector a, Vector b, Vector X_t, double y, double capT) const {
    // --- Integration settings (tweak if needed) ---
    const double ABS_EPS       = 1e-8;   // absolute tolerance
    const double REL_EPS       = 1e-6;   // relative tolerance
    const int    MAX_RECURSION = 22;     // recursion depth for adaptive Simpson
    const double V_MIN         = 1e-8;   // start slightly above 0 to avoid 1/v singularity
    const double ETA_DAMP      = 1e-3;   // small exponential damping e^{-eta v} for tail stability

    // If y≈0, the oscillatory factor is absent and the original integral is ill-posed.
    // Keep a minimally larger damping to stabilize numerics in that case.
    const double eta = (std::abs(y) < 1e-12) ? std::max(ETA_DAMP, 5e-3) : ETA_DAMP;

    // Map v in [V_MIN, ∞) to x in [x_lo, 1)
    auto v_of_x = [](double x) -> double {
        // v = x/(1-x), with dv/dx = 1/(1-x)^2
        const double omx = 1.0 - x;
        return (omx <= 0.0) ? std::numeric_limits<double>::infinity() : x / omx;
    };
    auto jac_of_x = [](double x) -> double {
        const double omx = 1.0 - x;
        return (omx <= 0.0) ? std::numeric_limits<double>::infinity() : 1.0 / (omx * omx);
    };

    const double x_lo = V_MIN / (1.0 + V_MIN);
    const double x_hi = 1.0 - 1e-12;

    // Compose the transformed integrand f(x) = G_integrand(v(x)) * e^{-eta v(x)} * dv/dx
    auto f = [&](double x) -> std::complex<double> {
        double v = v_of_x(x);
        if (!std::isfinite(v)) return std::complex<double>(0.0, 0.0);
        std::complex<double> g = G_integrand(a, b, X_t, v, y, capT);
        if (eta > 0.0) g *= std::exp(-eta * v);
        return g * jac_of_x(x);
    };
    // Proposition 2 in Duffie, Pan, Singleton (2000)
    auto integral = adaptive_simpson_c(f, x_lo, x_hi, ABS_EPS, REL_EPS, MAX_RECURSION);
    return 0.5 * psi(a, X_t, capT) - (1.0 / M_PI) * std::imag(integral);
}

// ----------------------------------------------------
//                    Pricing helpers
// ----------------------------------------------------

double AffineTSM::ZCB_put(double K, double delta, Vector X_t, double capT) const {
    const size_t d = this->dimension();
    Vector ze = vecops::zeros(d);

    auto ric_delta = riccati_functions(ze, 0.01, delta);
    auto ric = riccati_functions(ze, 0.01, capT);
    const double alpha = ric.first;
    const Vector& beta = ric.second;

    const double shift = std::log(K) - ric_delta.first;

    // NOTE: pass 'delta' (capT) through to G_transform
    std::complex<double> term1 = G_transform(ze,   beta, X_t, shift, capT);
    std::complex<double> term2 = G_transform(beta, beta, X_t, shift, capT);

    return K*std::real(term1) - std::exp(ric_delta.first) * std::real(term2);
}

double AffineTSM::ZCB_call(double K, double delta, Vector X_t, double capT) const {
    const size_t d = this->dimension();
    Vector ze = vecops::zeros(d);

    auto ric_delta = riccati_functions(ze, 0.01, delta);
    auto ric = riccati_functions(ze, 0.01, capT);
    const double alpha = ric.first;
    const Vector& beta = ric.second;

    const double shift =  ric_delta.first - std::log(K);

    // NOTE: pass 'delta' (capT) through to G_transform
    std::complex<double> term1 = G_transform(beta,   (-1)*beta, X_t, shift, capT);
    std::complex<double> term2 = G_transform(ze, (-1)*beta, X_t, shift, capT);

    return std::exp(ric_delta.first) * std::real(term1) - K * std::real(term2);
}