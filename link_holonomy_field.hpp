#pragma once
#include <vector>
#include <cassert>
#include "lattice.hpp"
#include "gamma_field.hpp"
#include "wilson_ricci_compute.hpp"  // For optimized holonomy computation

// Simple field to store link holonomies U_μ(s) and U_μ^(-1)(s) 
// Follows same pattern as GammaField and RicciField
class LinkHolonomyField {
public:
    int D, V;
    std::vector<double> a;  // Storage: [site][direction][forward/inverse][matrix_elements]

    LinkHolonomyField(int D_, int V_) : D(D_), V(V_) {
        a.resize(static_cast<size_t>(V) * D * 2 * D * D, 0.0);
        assert(D > 0 && V > 0);
    }

    // Access U_μ(s)^λ_ν or U_μ^(-1)(s)^λ_ν
    inline double& operator()(int s, int mu, bool inverse, int lam, int nu) {
        assert(s >= 0 && s < V);
        assert(mu >= 0 && mu < D);
        assert(lam >= 0 && lam < D && nu >= 0 && nu < D);
        size_t idx = ((static_cast<size_t>(s) * D + mu) * 2 + (inverse ? 1 : 0)) * D * D + lam * D + nu;
        return a[idx];
    }

    inline double operator()(int s, int mu, bool inverse, int lam, int nu) const {
        assert(s >= 0 && s < V);
        assert(mu >= 0 && mu < D);
        assert(lam >= 0 && lam < D && nu >= 0 && nu < D);
        size_t idx = ((static_cast<size_t>(s) * D + mu) * 2 + (inverse ? 1 : 0)) * D * D + lam * D + nu;
        return a[idx];
    }

    // Compute holonomies at one site/direction from current Gamma field
    void compute_at(const Lattice& lat, const GammaField& G, int s, int mu) {
        const double eps = lat.a;
        const int s_plus_mu = lat.nbr_plus(s, mu);

        // Initialize as identity matrices
        for (int lam = 0; lam < D; ++lam) {
            for (int nu = 0; nu < D; ++nu) {
                (*this)(s, mu, false, lam, nu) = (lam == nu) ? 1.0 : 0.0;  // U_μ(s)
                (*this)(s, mu, true, lam, nu) = (lam == nu) ? 1.0 : 0.0;   // U_μ^(-1)(s)
            }
        }

        // First-order terms: ±ε·Γ_μ(s)
        for (int lam = 0; lam < D; ++lam) {
            for (int nu = 0; nu < D; ++nu) {
                const double gamma = G(s, lam, nu, mu);
                (*this)(s, mu, false, lam, nu) -= eps * gamma;  // U = I - ε·Γ
                (*this)(s, mu, true, lam, nu) += eps * gamma;   // U^(-1) = I + ε·Γ
            }
        }

        // Second-order terms: (ε²/2)·[Γ² ± ∂Γ]
        const double eps2_half = 0.5 * eps * eps;
        for (int lam = 0; lam < D; ++lam) {
            for (int nu = 0; nu < D; ++nu) {
                double second_order = 0.0;
                // Quadratic term: Γ^λ_κμ(s) · Γ^κ_νμ(s)
                for (int kappa = 0; kappa < D; ++kappa) {
                    second_order += G(s, lam, kappa, mu) * G(s, kappa, nu, mu);
                }
                // Derivative term: (Γ^λ_νμ(s+μ̂) - Γ^λ_νμ(s)) / ε
                const double deriv_term = (G(s_plus_mu, lam, nu, mu) - G(s, lam, nu, mu)) / eps;

                (*this)(s, mu, false, lam, nu) += eps2_half * (second_order + deriv_term);
                (*this)(s, mu, true, lam, nu) += eps2_half * (second_order - deriv_term);
            }
        }
    }

    // Compute all holonomies from current Gamma field 
    void compute_all(const Lattice& lat, const GammaField& G) {
        for (int s = 0; s < V; ++s) {
            for (int mu = 0; mu < D; ++mu) {
                compute_at(lat, G, s, mu);
            }
        }
    }
};