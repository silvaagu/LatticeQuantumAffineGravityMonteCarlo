#pragma once
#include <cassert>
#include "lattice.hpp"
#include "gamma_field.hpp"

// Finite-difference central derivative for a single Gamma component:
// ∂_eta Γ^lam_{ mu nu }(s) ≈ [Γ(sp,lam,mu,nu) - Γ(sm,lam,mu,nu)] / (2 a),
// where sp = s + e_eta (periodic), sm = s - e_eta.
inline double d_eta_central(const Lattice& lat,
                            const GammaField& G,
                            int s, int eta,
                            int lam, int mu, int nu)
{
    const int sp = lat.nbr_plus (s, eta);
    const int sm = lat.nbr_minus(s, eta);
    const double gp = G(sp, lam, mu, nu);
    const double gm = G(sm, lam, mu, nu);
    return (gp - gm) / (2.0 * lat.a);
}

// Compute the (optionally symmetric) Ricci tensor R_(rho sigma) at site s,
// directly from Gamma, and write it to outR[ rho*D + sigma ].
// If symmetrize==true, returns R_(rho sigma) = (B_{rho sigma}+B_{sigma rho})/2,
// where
//   B_{rho sigma} = ∂_eta Γ^eta_{ rho sigma }
//                 - ∂_sigma Γ^eta_{ rho eta }
//                 + Γ^eta_{ eta k } Γ^k_{ rho sigma }
//                 - Γ^eta_{ sigma k } Γ^k_{ rho eta }
//
// Notes:
// - Uses central differences for all ∂ terms.
// - Quadratic ΓΓ terms use on-site values only (no neighbors).
// - No allocations, no copies; Gamma is passed by const-ref, result via raw pointer.
inline void compute_ricci_site(const Lattice& lat,
                               const GammaField& G,
                               int s,
                               double* outR,
                               bool symmetrize = true)
{
    const int D = lat.D;
    assert(s >= 0 && s < lat.V);
    assert(outR != nullptr);

    // First compute the non-symmetrized B_{rho sigma}
    // We'll store B in outR temporarily, then symmetrize in-place if requested.
    for (int rho = 0; rho < D; ++rho) {
        for (int sigma = 0; sigma < D; ++sigma) {

            double term1 = 0.0; // ∂_eta Γ^eta_{ rho sigma } (sum over eta)
            double term2 = 0.0; // - ∂_sigma Γ^eta_{ rho eta } (sum over eta)
            double term3 = 0.0; // + Γ^eta_{ eta k } Γ^k_{ rho sigma } (sum over eta,k)
            double term4 = 0.0; // - Γ^eta_{ sigma k } Γ^k_{ rho eta } (sum over eta,k)

            for (int eta = 0; eta < D; ++eta) {
                // ∂_eta Γ^eta_{rho sigma}
                term1 += d_eta_central(lat, G, s, eta, /*lam=*/eta, /*mu=*/rho, /*nu=*/sigma);

                // ∂_sigma Γ^eta_{rho eta}
                term2 += d_eta_central(lat, G, s, /*eta=*/sigma, /*lam=*/eta, /*mu=*/rho, /*nu=*/eta);

                // Quadratic terms: on-site G only (no derivatives)
                for (int k = 0; k < D; ++k) {
                    // Γ^eta_{eta k} Γ^k_{rho sigma}
                    term3 += G(s, /*lam=*/eta, /*mu=*/eta, /*nu=*/k) *
                             G(s, /*lam=*/k,   /*mu=*/rho, /*nu=*/sigma);

                    // Γ^eta_{sigma k} Γ^k_{rho eta}
                    term4 += G(s, /*lam=*/eta, /*mu=*/sigma, /*nu=*/k) *
                             G(s, /*lam=*/k,   /*mu=*/rho,   /*nu=*/eta);
                }
            }

            const double B = term1 - term2 + term3 - term4;
            outR[rho*D + sigma] = B; // temporarily store B
        }
    }

    if (symmetrize) {
        // R_(rho sigma) = (B_{rho sigma} + B_{sigma rho}) / 2
        for (int rho = 0; rho < D; ++rho) {
            for (int sigma = rho; sigma < D; ++sigma) {
                const double Bij = outR[rho*D + sigma];
                const double Bji = outR[sigma*D + rho];
                const double S = 0.5 * (Bij + Bji);
                outR[rho*D + sigma] = S;
                outR[sigma*D + rho] = S;
            }
        }
    }
}
