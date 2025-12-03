#pragma once
#include <vector>   // std::vector (temporary workspace)
#include <cmath>    // std::fabs
#include <cassert>  // assert

// Compute det(A) for a D×D row-major matrix A (double*), without modifying A.
// Returns a finite double; if the matrix is (near-)singular, returns 0.0 by thresholding.
inline double det_DxD(const double* A, int D) {
    assert(A != nullptr);
    assert(D > 0);

    // Make a local copy to work in-place (no modification of input).
    std::vector<double> M(static_cast<size_t>(D) * D);
    for (int i = 0; i < D*D; ++i) M[i] = A[i];

    int sign = 1;            // row-swap parity
    const double tol = 1e-15; // pivot tolerance to detect (near) singularity

    // LU decomposition with partial pivoting (Doolittle-style, store in M).
    for (int k = 0; k < D; ++k) {
        // Find pivot row p (max |M[p,k]| over p = k..D-1)
        int p = k;
        double maxabs = std::fabs(M[k*D + k]);
        for (int r = k+1; r < D; ++r) {
            double v = std::fabs(M[r*D + k]);
            if (v > maxabs) { maxabs = v; p = r; }
        }

        // If pivot is tiny, matrix is singular (within tol): det ~ 0
        if (maxabs < tol) return 0.0;

        // Swap rows if needed (affects determinant sign)
        if (p != k) {
            for (int c = 0; c < D; ++c) {
                double tmp = M[k*D + c];
                M[k*D + c] = M[p*D + c];
                M[p*D + c] = tmp;
            }
            sign = -sign;
        }

        // Eliminate below the pivot in column k
        const double pivot = M[k*D + k];
        for (int i = k+1; i < D; ++i) {
            double f = M[i*D + k] / pivot;       // L(i,k)
            M[i*D + k] = 0.0;                    // explicitly zero for cleanliness
            for (int j = k+1; j < D; ++j) {
                M[i*D + j] -= f * M[k*D + j];    // U update
            }
        }
    }

    // det(A) = sign * product(diag(U)) — U is now on M’s diagonal
    double det = static_cast<double>(sign);
    for (int i = 0; i < D; ++i) det *= M[i*D + i];
    return det;
}
