#include "affine_model.hpp"

// Construct with dimension d (initializes with zeros)
AffineModel::AffineModel(size_t d) : d_(d),
    K0_(d, 0.0),
    K1_(d, std::vector<double>(d, 0.0)),
    H0_(d, std::vector<double>(d, 0.0)),
    H1_(d, std::vector<std::vector<double>>(d, std::vector<double>(d, 0.0))) {}

// Construct with provided objects
AffineModel::AffineModel(const Vector& K0,
                         const Matrix& K1,
                         const Matrix& H0,
                         const Tensor3& H1)
    : d_(K0.size()), K0_(K0), K1_(K1), H0_(H0), H1_(H1) {}

// Copy constructor
AffineModel::AffineModel(const AffineModel& other)
    : d_(other.d_), K0_(other.K0_), K1_(other.K1_),
      H0_(other.H0_), H1_(other.H1_) {}

// Copy assignment operator
AffineModel& AffineModel::operator=(const AffineModel& other) {
    if (this != &other) {
        d_  = other.d_;
        K0_ = other.K0_;
        K1_ = other.K1_;
        H0_ = other.H0_;
        H1_ = other.H1_;
    }
    return *this;
}

// Destructor
AffineModel::~AffineModel() = default;

// Accessors
const AffineModel::Vector&  AffineModel::getK0() const { return K0_; }
const AffineModel::Matrix&  AffineModel::getK1() const { return K1_; }
const AffineModel::Matrix&  AffineModel::getH0() const { return H0_; }
const AffineModel::Tensor3& AffineModel::getH1() const { return H1_; }

// Mutators
void AffineModel::setK0(const Vector& K0) { K0_ = K0; }
void AffineModel::setK1(const Matrix& K1) { K1_ = K1; }
void AffineModel::setH0(const Matrix& H0) { H0_ = H0; }
void AffineModel::setH1(const Tensor3& H1) { H1_ = H1; }

// Utility
size_t AffineModel::dimension() const { return d_; }

