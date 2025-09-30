#include <iostream>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>
#include <complex>
#include <iomanip> 
#include <limits>
#include <cmath>
#include <sstream>

#include "math_utils.hpp"
#include "affine_tsm.hpp"
#include "json.hpp"

using json = nlohmann::json;
using namespace vecops; // Vector/Matrix/Tensor3/CVector + helpers

// ---- Pretty printers ----
static void print_vector(const Vector& v, const std::string& name, int precision = 6) {
    std::cout << name << " (len=" << v.size() << "): [";
    std::cout << std::fixed << std::setprecision(precision);
    for (std::size_t i = 0; i < v.size(); ++i) {
        std::cout << v[i];
        if (i + 1 < v.size()) std::cout << ", ";
    }
    std::cout << "]\n";
}

static void print_matrix(const Matrix& M, const std::string& name, int precision = 6) {
    std::cout << name << " (rows=" << M.size() << ", cols=" << (M.empty() ? 0 : M[0].size()) << "):\n";
    std::cout << std::fixed << std::setprecision(precision);
    for (const auto& row : M) {
        std::cout << "  [";
        for (std::size_t j = 0; j < row.size(); ++j) {
            std::cout << row[j];
            if (j + 1 < row.size()) std::cout << ", ";
        }
        std::cout << "]\n";
    }
}

static void print_tensor3(const Tensor3& T, const std::string& name, int precision = 6) {
    std::size_t I = T.size();
    std::size_t J = I ? T[0].size() : 0;
    std::size_t K = (I && J) ? T[0][0].size() : 0;
    std::cout << name << " (I=" << I << ", J=" << J << ", K=" << K << "):\n";
    std::cout << std::fixed << std::setprecision(precision);
    for (std::size_t i = 0; i < I; ++i) {
        std::cout << "  plane " << i << ":\n";
        for (const auto& row : T[i]) {
            std::cout << "    [";
            for (std::size_t k = 0; k < row.size(); ++k) {
                std::cout << row[k];
                if (k + 1 < row.size()) std::cout << ", ";
            }
            std::cout << "]\n";
        }
    }
}

static void print_list(const std::vector<double>& xs, const std::string& name, int precision = 6) {
    std::cout << name << " (len=" << xs.size() << "): [";
    std::cout << std::fixed << std::setprecision(precision);
    for (std::size_t i = 0; i < xs.size(); ++i) {
        std::cout << xs[i];
        if (i + 1 < xs.size()) std::cout << ", ";
    }
    std::cout << "]\n";
}

// ---- Helpers to convert JSON -> Vector/Matrix/Tensor3 ----
static Vector json_to_vector(const json& j) {
    if (!j.is_array()) throw std::runtime_error("Expected JSON array for Vector");
    Vector v;
    v.reserve(j.size());
    for (const auto& x : j) {
        if (!x.is_number()) throw std::runtime_error("Vector elements must be numbers");
        v.push_back(x.get<double>());
    }
    return v;
}

static Matrix json_to_matrix(const json& j) {
    if (!j.is_array()) throw std::runtime_error("Expected JSON array of arrays for Matrix");
    Matrix M;
    M.reserve(j.size());
    std::size_t cols = 0;
    bool first = true;
    for (const auto& row : j) {
        if (!row.is_array()) throw std::runtime_error("Matrix rows must be arrays");
        Vector r = json_to_vector(row);
        if (first) { cols = r.size(); first = false; }
        else if (r.size() != cols) throw std::runtime_error("Matrix is jagged (rows have different sizes)");
        M.push_back(std::move(r));
    }
    return M;
}

static Tensor3 json_to_tensor3(const json& j) {
    if (!j.is_array()) throw std::runtime_error("Expected JSON array of array-of-arrays for Tensor3");
    Tensor3 T;
    T.reserve(j.size());
    std::size_t J = 0, K = 0;
    bool firstI = true;
    for (const auto& plane : j) {
        if (!plane.is_array()) throw std::runtime_error("Tensor3 first-level entries must be arrays");
        Matrix M = json_to_matrix(plane);
        if (firstI) {
            J = M.size();
            K = J ? M[0].size() : 0;
            firstI = false;
        } else {
            if (M.size() != J) throw std::runtime_error("Tensor3 is jagged (varying J dimension)");
            for (const auto& row : M)
                if (row.size() != K) throw std::runtime_error("Tensor3 is jagged (varying K dimension)");
        }
        T.push_back(std::move(M));
    }
    return T;
}

static std::vector<double> json_to_double_list_or_default(const json& j, const char* key, std::initializer_list<double> fallback) {
    if (!j.contains(key)) return std::vector<double>(fallback);
    if (!j.at(key).is_array()) throw std::runtime_error(std::string(key) + " must be an array of numbers");
    std::vector<double> out;
    for (const auto& x : j.at(key)) {
        if (!x.is_number()) throw std::runtime_error(std::string(key) + " elements must be numbers");
        out.push_back(x.get<double>());
    }
    return out;
}

// Build complex vector from two JSON arrays of equal size
static CVector json_to_cvector_from_parts(const json& j_real, const json& j_imag) {
    Vector r = json_to_vector(j_real);
    Vector i = json_to_vector(j_imag);
    if (r.size() != i.size()) throw std::runtime_error("w_real and w_imag must have the same length");
    return make_complex(r, i);
}

// ---- Basic schema check to ensure dimensions are consistent ----
static void validate_dims(const Vector& K0, const Matrix& K1, const Matrix& H0,
                          const Tensor3& H1, const Vector& rho1, const Vector& ell1,
                          const Vector& mu_z, const Matrix& sigma_z, const Vector& x_t) {
    const std::size_t d = K0.size();
    if (d == 0) throw std::runtime_error("K0 must be non-empty");

    // K1: d x d
    if (K1.size() != d) throw std::runtime_error("K1 must have d rows");
    for (const auto& row : K1)
        if (row.size() != d) throw std::runtime_error("K1 must be d x d");

    // H0: d x d
    if (H0.size() != d) throw std::runtime_error("H0 must have d rows");
    for (const auto& row : H0)
        if (row.size() != d) throw std::runtime_error("H0 must be d x d");

    // H1: d x d x d
    if (H1.size() != d) throw std::runtime_error("H1 must have size d on first dimension");
    for (const auto& M : H1) {
        if (M.size() != d) throw std::runtime_error("H1 must have size d on second dimension");
        for (const auto& v : M)
            if (v.size() != d) throw std::runtime_error("H1 must have size d on third dimension");
    }

    // rho1: d
    if (rho1.size() != d) throw std::runtime_error("rho1 must have length d");

    // Sigma_z: d x d
    if (sigma_z.size() != d) throw std::runtime_error("sigma_z must have d rows");
    for (const auto& row : sigma_z)
        if (row.size() != d) throw std::runtime_error("sigma_z must be d x d");

    // mu_z: d
    if (mu_z.size() != d) throw std::runtime_error("mu_z must have length d");

    // ell1: d
    if (ell1.size() != d) throw std::runtime_error("ell1 must have length d");

    // x_t: d
    if (x_t.size() != d) throw std::runtime_error("x_t must have length d");
}

int main(int argc, char** argv) {
    try {
        std::string filename = (argc > 1) ? argv[1]
                                          : "/Users/jensauguststrom/Affine model derivative valuation/src/params.json";
        std::ifstream in(filename);
        if (!in) {
            std::cerr << "Failed to open JSON file: " << filename << "\n";
            return 1;
        }

        json j;
        in >> j;

        // Expect these keys to be present
        for (const char* key : {"K0","K1","H0","H1","rho0","rho1","ell0","ell1","mu_z","sigma_z"}) {
            if (!j.contains(key)) throw std::runtime_error(std::string("JSON missing key: ") + key);
        }

        // ---- Parse all parameters ----
        Vector  K0      = json_to_vector(j.at("K0"));
        Matrix  K1      = json_to_matrix(j.at("K1"));
        Matrix  H0      = json_to_matrix(j.at("H0"));
        Tensor3 H1      = json_to_tensor3(j.at("H1"));
        double  rho0    = j.at("rho0").get<double>();
        Vector  rho1    = json_to_vector(j.at("rho1"));
        double  ell0    = j.at("ell0").get<double>();
        Vector  ell1    = json_to_vector(j.at("ell1"));
        Vector  mu_z    = json_to_vector(j.at("mu_z"));
        Matrix  sigma_z = json_to_matrix(j.at("sigma_z"));
        double  strike  = j.value("strike", std::numeric_limits<double>::quiet_NaN());
        double  delta   = j.value("delta",  std::numeric_limits<double>::quiet_NaN());
        Vector  x_t     = json_to_vector(j.at("x_t"));

        // Step size (allow override via JSON later if desired)
        double h = 0.001;

        // Maturities (allow override via JSON)
        std::vector<double> maturities = json_to_double_list_or_default(j, "maturities", {1.0, 5.0, 10.0, 20.0});

        // ---- Validate and print everything we read ----
        validate_dims(K0, K1, H0, H1, rho1, ell1, mu_z, sigma_z, x_t);

        std::cout << "=== Loaded parameters from: " << filename << " ===\n";
        const std::size_t d = K0.size();
        std::cout << "State dimension d = " << d << "\n\n";

        print_vector(K0,     "K0");
        std::cout << "\n";
        print_matrix(K1,     "K1");
        std::cout << "\n";
        print_matrix(H0,     "H0");
        std::cout << "\n";
        print_tensor3(H1,    "H1");
        std::cout << "\n";

        std::cout << "rho0: " << std::fixed << std::setprecision(6) << rho0 << "\n";
        print_vector(rho1,   "rho1");
        std::cout << "\n";

        std::cout << "ell0: " << std::fixed << std::setprecision(6) << ell0 << "\n";
        print_vector(ell1,   "ell1");
        std::cout << "\n";

        print_vector(mu_z,   "mu_z");
        std::cout << "\n";
        print_matrix(sigma_z,"sigma_z");
        std::cout << "\n";

        if (j.contains("strike")) {
            std::cout << "strike: " << std::fixed << std::setprecision(6) << strike << "\n";
        } else {
            std::cout << "strike: <not provided>\n";
        }
        if (j.contains("delta")) {
            std::cout << "delta:  " << std::fixed << std::setprecision(6) << delta << "\n";
        } else {
            std::cout << "delta:  <not provided>\n";
        }

        std::cout << "h (step size): " << std::fixed << std::setprecision(6) << h << "\n";
        print_list(maturities, "maturities");
        std::cout << "\n";

        // ---- Construct the model (uses the full-args constructor) ----
        AffineTSM model(K0, K1, H0, H1, rho0, rho1, ell0, ell1, mu_z, sigma_z);

        // ---- Compute ZCB prices and collect results ----
        json results = json::object();

        const bool have_strike_delta = !std::isnan(strike) && !std::isnan(delta);
        if (!have_strike_delta) {
            std::cout << "WARNING: strike or delta not provided — will skip call/put pricing.\n\n";
        }

        std::cout << "=== Riccati (real inputs) & ZCB prices ===\n";
        for (double T : maturities) {
            auto ric = model.riccati_functions(zeros(d), h, T);
            const double alpha = ric.first;
            const Vector& beta = ric.second;

            const double beta_dot_x = dot(beta, x_t);
            const double zcb_price  = std::exp(alpha + beta_dot_x);

            std::cout << "Maturity T = " << T << "\n";
            std::cout << "  alpha = " << alpha << "\n";
            std::cout << "  beta  = [";
            for (size_t i = 0; i < beta.size(); ++i) {
                std::cout << beta[i];
                if (i + 1 < beta.size()) std::cout << ", ";
            }
            std::cout << "]\n";
            std::cout << "  beta·x_t = " << beta_dot_x << "\n";
            std::cout << "  ZCB(T)   = exp(alpha + beta·x_t) = " << zcb_price << "\n";

            results[std::to_string(T)] = zcb_price;

            // ---- Call/Put prices for this maturity, if inputs are available ----
            if (have_strike_delta) {
                const double call_price = model.ZCB_call(strike, delta, x_t, T);
                const double put_price  = model.ZCB_put (strike, delta, x_t, T);

                std::cout << "  Call(T)  = " << call_price << "\n";
                std::cout << "  Put(T)   = " << put_price  << "\n\n";

                const std::string key = std::to_string(T);
                results["call_" + key] = call_price;
                results["put_"  + key] = put_price;
            } else {
                std::cout << "  (Skipping call/put: strike or delta not provided)\n\n";
            }
        }

        // ---- Write results.json into current working directory ----
        std::ofstream out("/Users/jensauguststrom/Affine model derivative valuation/src/results.json");
        if (!out) {
            std::cerr << "Failed to open output file for writing: results.json\n";
            return 1;
        }
        out << results.dump(4) << "\n";
        out.close();

        std::cout << "Wrote ZCB prices"
                  << (have_strike_delta ? ", call and put prices " : " ")
                  << "to results.json in the current working directory.\n";

        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}
