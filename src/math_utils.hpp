#pragma once
#include <vector>
#include <cstddef> // for std::size_t
#include <complex> // NEW

namespace vecops {

using Vector  = std::vector<double>;
using Matrix  = std::vector<std::vector<double>>;
using Tensor3 = std::vector<std::vector<std::vector<double>>>;
using CVector = std::vector<std::complex<double>>; // NEW

// Element-wise addition / subtraction for std::vector<double>
std::vector<double> operator+(const std::vector<double>& a, const std::vector<double>& b);
std::vector<double> operator-(const std::vector<double>& a, const std::vector<double>& b);

// In-place variants
std::vector<double>& operator+=(std::vector<double>& a, const std::vector<double>& b);
std::vector<double>& operator-=(std::vector<double>& a, const std::vector<double>& b);

// Scalar multiplication
std::vector<double> operator*(const std::vector<double>& v, double scalar);
std::vector<double> operator*(double scalar, const std::vector<double>& v);
std::vector<double>& operator*=(std::vector<double>& v, double scalar);

// Utility: vector of zeros of length n
std::vector<double> zeros(std::size_t n);

// Matrix utilities
Vector operator*(const Matrix& A, const Vector& x); // matrix–vector
Matrix operator*(const Matrix& A, const Matrix& B); // matrix–matrix

Matrix zeros(std::size_t rows, std::size_t cols);

Matrix transpose(const Matrix& A);

double dot(const Vector& a, const Vector& b);

// ===== Complex vector helpers (NEW) =====

// Build a complex vector from separate real and imaginary parts
CVector make_complex(const Vector& real, const Vector& imag);

// Build a complex vector from only real parts (imag = 0)
CVector make_complex(const Vector& real);

// Extract element-wise real and imaginary parts
Vector real(const CVector& z);
Vector imag(const CVector& z);

// Multiply a real Vector by a complex scalar → CVector
CVector operator*(const Vector& v, const std::complex<double>& scalar);
CVector operator*(const std::complex<double>& scalar, const Vector& v);
CVector operator*(const CVector& v, const std::complex<double>& scalar);
CVector operator*(const std::complex<double>& scalar, const CVector& v);
CVector& operator*=(CVector& v, const std::complex<double>& scalar);

} // namespace vecops
