#ifndef AffineModel_HPP
#define AffineModel_HPP

#include <vector>
#include <cstddef> // for size_t

class AffineModel {
public:
    using Vector  = std::vector<double>;
    using Matrix  = std::vector<std::vector<double>>;
    using Tensor3 = std::vector<std::vector<std::vector<double>>>;

    // Constructors & Destructor
    AffineModel(size_t d);
    AffineModel(const Vector& K0,
                const Matrix& K1,
                const Matrix& H0,
                const Tensor3& H1);
    AffineModel(const AffineModel& other);
    AffineModel& operator=(const AffineModel& other);
    ~AffineModel();

    // Accessors
    const Vector&  getK0() const;
    const Matrix&  getK1() const;
    const Matrix&  getH0() const;
    const Tensor3& getH1() const;

    // Mutators
    void setK0(const Vector& K0);
    void setK1(const Matrix& K1);
    void setH0(const Matrix& H0);
    void setH1(const Tensor3& H1);

    // Utility
    size_t dimension() const;

private:
    size_t d_;
    Vector  K0_;
    Matrix  K1_;
    Matrix  H0_;
    Tensor3 H1_;
};

#endif // AffineModel_HPP