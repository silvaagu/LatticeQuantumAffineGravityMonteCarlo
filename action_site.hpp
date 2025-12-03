#pragma once
#include <vector>   // std::vector (only for the convenience wrapper)
#include <cmath>    // std::sqrt, std::abs
#include <cassert>  // assert

#include "lattice.hpp"
#include "gamma_field.hpp"
#include "ricci_compute.hpp"
#include "wilson_ricci_compute.hpp"  // Wilson loop implementation
#include "determinant.hpp"

// Result type that holds both action and computed Ricci tensor
struct ActionWithRicci {
    double action;
    std::vector<double> ricci;  // D×D Ricci tensor in row-major order
};

// Main workhorse function: computes action and Ricci tensor at a site.
// Caller provides workspace buffer to avoid allocations in hot loops.
inline ActionWithRicci action_at_site_ws(const Lattice& lat,
                                const GammaField& G,
                                int s,
                                double alpha,
                                double* Rws,         // workspace buffer (size >= D*D)
                                bool symmetrize=true, // compute R_(rho sigma) if true
                                bool use_wilson=false // use Wilson loop method instead of finite differences
)
{
    const int D = lat.D;
    assert(Rws != nullptr);
    
    // 1) Build Ricci at site s into Rws (row-major: Rws[rho*D + sigma])
    if (use_wilson) {
        compute_ricci_site_wilson(lat, G, s, Rws, symmetrize);
    } else {
        compute_ricci_site(lat, G, s, Rws, symmetrize);
    }

    // 2) det(R)
    const double detR = det_DxD(Rws, D);

    // 3) action contribution: alpha * sqrt(|detR|)
    const double det_term = alpha * std::sqrt(std::abs(detR));

    // 4) lattice-spacing-quartic regulator: a^4 * sum_{lam,mu,nu} Gamma^4 at site s
    double gamma_sumqt = 0.0;
    double reg_term = 0.0;
    //// UNCOMMENT TO ENABLE REGULATOR
    // for (int lam = 0; lam < D; ++lam) {
    //     for (int mu = 0; mu < D; ++mu) {
    //         for (int nu = 0; nu < D; ++nu) {
    //             const double v = G(s, lam, mu, nu);
    //             gamma_sumqt += v * v * v * v;
    //         }
    //     }
    // }
    // reg_term = 0*(lat.a * lat.a * lat.a * lat.a) * gamma_sumqt;

    // Copy Ricci tensor to return value
    std::vector<double> ricci(Rws, Rws + D*D);
    
    return ActionWithRicci{det_term + reg_term, std::move(ricci)};
}

// Convenience wrapper: allocates workspace internally and returns just the action.
// Use this only for non-performance-critical code or tests.
inline double action_at_site(const Lattice& lat,
                             const GammaField& G,
                             int s,
                             double alpha,
                             bool symmetrize=true,
                             bool use_wilson=false)
{
    const int D = lat.D;
    std::vector<double> R(static_cast<size_t>(D) * D, 0.0);
    return action_at_site_ws(lat, G, s, alpha, R.data(), symmetrize, use_wilson).action;
}
