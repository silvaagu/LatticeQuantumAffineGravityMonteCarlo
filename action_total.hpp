#pragma once
#include <vector>   // std::vector (only in the convenience wrapper)
#include <cassert>  // assert
#include "lattice.hpp"
#include "gamma_field.hpp"
#include "ricci_compute.hpp"
#include "determinant.hpp"
#include "action_site.hpp"

// Fast total action: sum_s alpha * sqrt(|det R_(s)|).
// Uses a caller-provided workspace buffer Rws (size >= D*D) to avoid allocations.
inline double action_sum_ws(const Lattice& lat,
                            const GammaField& G,
                            double alpha,
                            double* Rws,          // workspace: D*D doubles
                            bool symmetrize=true, // pass through to Ricci compute
                            bool use_wilson=false) // use Wilson loop method
{
    assert(Rws != nullptr);
    double S = 0.0;
    for (int s = 0; s < lat.V; ++s) {
        // action_at_site_ws fills Rws with Ricci(s) and returns an ActionWithRicci
        const auto ar = action_at_site_ws(lat, G, s, alpha, Rws, symmetrize, use_wilson);
        S += ar.action;
    }
    return S;
}

// Convenience total action: allocates a tiny D*D buffer internally.
// Handy for quick tests; for performance-critical loops, prefer action_sum_ws.
inline double action_sum(const Lattice& lat,
                         const GammaField& G,
                         double alpha,
                         bool symmetrize=true,
                         bool use_wilson=false)
{
    const int D = lat.D;
    std::vector<double> R(static_cast<size_t>(D) * D, 0.0);
    return action_sum_ws(lat, G, alpha, R.data(), symmetrize, use_wilson);
}
