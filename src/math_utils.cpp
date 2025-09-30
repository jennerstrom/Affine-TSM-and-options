#include "math_utils.hpp"
#include <stdexcept>

namespace vecops {

// Addition
std::vector<double> operator+(const std::vector<double>& a, const std::vector<double>& b) {
    if (a.size() != b.size())
        throw std::runtime_error("operator+: vector sizes must match");
    std::vector<double> result(a.size());
    for (std::size_t i = 0; i < a.size(); ++i)
        result[i] = a[i] + b[i];
    return result;
}

std::vector<double> operator-(const std::vector<double>& a, const std::vector<double>& b) {
    if (a.size() != b.size())
        throw std::runtime_error("operator-: vector sizes must match");
    std::vector<double> result(a.size());
    for (std::size_t i = 0; i < a.size(); ++i)
        result[i] = a[i] - b[i];
    return result;
}

std::vector<double>& operator+=(std::vector<double>& a, const std::vector<double>& b) {
    if (a.size() != b.size())
        throw std::runtime_error("operator+=: vector sizes must match");
    for (std::size_t i = 0; i < a.size(); ++i)
        a[i] += b[i];
    return a;
}

std::vector<double>& operator-=(std::vector<double>& a, const std::vector<double>& b) {
    if (a.size() != b.size())
        throw std::runtime_error("operator-=: vector sizes must match");
    for (std::size_t i = 0; i < a.size(); ++i)
        a[i] -= b[i];
    return a;
}

// Scalar multiplication
std::vector<double> operator*(const std::vector<double>& v, double scalar) {
    std::vector<double> result(v.size());
    for (std::size_t i = 0; i < v.size(); ++i)
        result[i] = v[i] * scalar;
    return result;
}

std::vector<double> operator*(double scalar, const std::vector<double>& v) {
    return v * scalar; // reuse the other overload
}

std::vector<double>& operator*=(std::vector<double>& v, double scalar) {
    for (double& elem : v)
        elem *= scalar;
    return v;
}

// Zeros
std::vector<double> zeros(std::size_t n) {
    return std::vector<double>(n, 0.0);
}

// Matrix–vector product
Vector operator*(const Matrix& A, const Vector& x) {
    std::size_t rows = A.size();
    if (rows == 0) return {};

    std::size_t cols = A[0].size();
    if (x.size() != cols)
        throw std::runtime_error("operator*: dimension mismatch in Matrix * Vector");

    Vector result(rows, 0.0);
    for (std::size_t i = 0; i < rows; ++i) {
        if (A[i].size() != cols)
            throw std::runtime_error("operator*: jagged matrix not supported");
        for (std::size_t j = 0; j < cols; ++j) {
            result[i] += A[i][j] * x[j];
        }
    }
    return result;
}

// Matrix–matrix product
Matrix operator*(const Matrix& A, const Matrix& B) {
    std::size_t rows = A.size();
    if (rows == 0) return {};

    std::size_t inner = A[0].size();
    std::size_t colsB = B[0].size();

    // Check dimensions
    for (const auto& row : A)
        if (row.size() != inner)
            throw std::runtime_error("operator*: jagged matrix A not supported");

    for (const auto& row : B)
        if (row.size() != colsB)
            throw std::runtime_error("operator*: jagged matrix B not supported");

    if (B.size() != inner)
        throw std::runtime_error("operator*: dimension mismatch in Matrix * Matrix");

    Matrix result(rows, Vector(colsB, 0.0));

    for (std::size_t i = 0; i < rows; ++i) {
        for (std::size_t k = 0; k < inner; ++k) {
            for (std::size_t j = 0; j < colsB; ++j) {
                result[i][j] += A[i][k] * B[k][j];
            }
        }
    }
    return result;
}

// Zeros matrix
Matrix zeros(std::size_t rows, std::size_t cols) {
    return Matrix(rows, Vector(cols, 0.0));
}

Matrix transpose(const Matrix& A) {
    if (A.empty()) return {};

    std::size_t rows = A.size();
    std::size_t cols = A[0].size();

    // Check for jagged input
    for (const auto& row : A)
        if (row.size() != cols)
            throw std::runtime_error("transpose: jagged matrix not supported");

    Matrix result(cols, Vector(rows, 0.0));

    for (std::size_t i = 0; i < rows; ++i) {
        for (std::size_t j = 0; j < cols; ++j) {
            result[j][i] = A[i][j];
        }
    }
    return result;
}

double dot(const Vector& a, const Vector& b) {
    if (a.size() != b.size()) {
        throw std::runtime_error("dot: vector sizes must match");
    }
    double result = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        result += a[i] * b[i];
    }
    return result;
}

CVector make_complex(const Vector& re, const Vector& im) {
    if (re.size() != im.size())
        throw std::runtime_error("make_complex: real and imaginary sizes must match");
    CVector out;
    out.reserve(re.size());
    for (std::size_t i = 0; i < re.size(); ++i) {
        out.emplace_back(re[i], im[i]);
    }
    return out;
}

CVector make_complex(const Vector& re) {
    CVector out;
    out.reserve(re.size());
    for (double r : re) {
        out.emplace_back(r, 0.0);
    }
    return out;
}

Vector real(const CVector& z) {
    Vector out;
    out.reserve(z.size());
    for (const auto& c : z) out.push_back(std::real(c));
    return out;
}

Vector imag(const CVector& z) {
    Vector out;
    out.reserve(z.size());
    for (const auto& c : z) out.push_back(std::imag(c));
    return out;
}

CVector operator*(const Vector& v, const std::complex<double>& scalar) {
    CVector result(v.size());
    for (std::size_t i = 0; i < v.size(); ++i)
        result[i] = v[i] * scalar;
    return result;
}

CVector operator*(const std::complex<double>& scalar, const Vector& v) {
    return v * scalar; // reuse
}

CVector& operator*=(CVector& v, const std::complex<double>& scalar) {
    for (auto& elem : v)
        elem *= scalar;
    return v;
}

CVector operator*(const CVector& v, const std::complex<double>& scalar) {
    CVector result(v.size());
    for (std::size_t i = 0; i < v.size(); ++i)
        result[i] = v[i] * scalar;
    return result;
}

CVector operator*(const std::complex<double>& scalar, const CVector& v) {
    return v * scalar; // reuse
}

} // namespace vecops