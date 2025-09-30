#ifndef AffineTSM_HPP
#define AffineTSM_HPP

#include "affine_model.hpp"
#include "math_utils.hpp"   // for vecops::Vector/Matrix/Tensor3 and vecops::CVector
#include <complex>
#include <utility>

class AffineTSM : public AffineModel {
public:
    // Constructors & Destructor
    // Constructs a d-dimensional model; vectors/matrices will be sized to d (implementation in .cpp).
    AffineTSM(size_t d);

    // Fully-specified constructor (extended with ell_0, ell_1, mu_z, sigma_z)
    AffineTSM(const Vector& K0,
              const Matrix& K1,
              const Matrix& H0,
              const Tensor3& H1,
              const double& rho0,
              const Vector& rho1,
              const double& ell0,
              const Vector& ell1,
              const Vector& mu_z,
              const Matrix& sigma_z);

    AffineTSM(const AffineTSM& other);
    AffineTSM& operator=(const AffineTSM& other);
    ~AffineTSM();

    // Accessors
    const double& getRho0() const;
    const Vector& getRho1() const;

    const double& getEll0()   const;
    const Vector& getEll1()   const;
    const Vector& getMuZ()    const;
    const Matrix& getSigmaZ() const;

    // Mutators
    void setRho0(const double& rho0);
    void setRho1(const Vector& rho1);

    void setEll0(const double& ell0);
    void setEll1(const Vector& ell1);
    void setMuZ(const Vector& mu_z);
    void setSigmaZ(const Matrix& sigma_z);

    // Function to compute beta^T H_1 beta in Riccati (returns a Vector)
    // (Real-valued helper kept for backwards compatibility.)
    static std::vector<double> tensor_prod_beta(const Tensor3& H, std::vector<double>& beta, size_t d);

    // ===== Real-valued API (unchanged) =====
    // MGF of jump sizes (real input)
    double theta(Vector input) const;

    // RHS for alpha and beta (real input)
    Vector beta_rhs(Vector input) const;
    double alpha_rhs(Vector input) const;

    // Riccati (real input/output)
    std::pair<double, Vector> riccati_functions(Vector w, double h, double capT) const;

    // Psi (real input/output)
    double psi(Vector u, Vector X_t, double capT) const;

    // ===== Complex-enabled API (NEW overloads) =====
    // Riccati (complex input/output)
    std::pair<std::complex<double>, vecops::CVector>
    riccati_functions(const vecops::CVector& w, double h, double capT) const;

    // Psi (complex input/output)
    std::complex<double> psi(const vecops::CVector& u, Vector X_t, double capT) const;

    // The G-transform and related functions to value ZCB options
    // These naturally operate in the complex domain.
    std::complex<double> G_integrand(Vector a, Vector b, Vector X_t, double v, double y, double capT) const;

    // NOTE: Added capT to the signature so the integrator can pass maturity to psi().
    std::complex<double> G_transform(Vector a, Vector b, Vector X_t, double y, double capT) const;

    // Pricing helpers
    double ZCB_put(double K, double delta, Vector X_t, double capT) const;
    double ZCB_call(double K, double delta, Vector X_t, double capT) const;

private:
    // Existing params
    double rho0_;
    Vector rho1_;

    // New params
    double ell0_;    // scalar
    Vector ell1_;    // d-dimensional vector
    Vector mu_z_;    // d-dimensional vector
    Matrix sigma_z_; // d x d matrix
};

#endif // AffineTSM_HPP
