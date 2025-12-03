#pragma once
#include <random>    // for std::mt19937_64, std::normal_distribution
#include <cstdint>  // for std::uint64_t
#include "gamma_field.hpp"

// Explicitly set all Γ components to zero (constructor already does this)
// and ensure tracelessness
inline void init_gamma_zero(GammaField& G) {
    G.fill_zero();
    // Zero field is already traceless, but for completeness:
    for (int s = 0; s < G.V; ++s) {
        G.make_traceless_at_site(s);
    }
}

// inline void init_gamma_random(GammaField& G, double sigma) {
//     std::mt19937_64 rng(1234567ULL);  // fixed seed for reproducibility
//     std::normal_distribution<double> N01(0.0, sigma);

//     // For each site
//     for (int s = 0; s < G.V; ++s) {
//         // Random values for off-diagonal elements
//         for (int lam = 0; lam < G.D; ++lam) {
//             for (int mu = 0; mu < G.D; ++mu) {
//                 for (int nu = 0; nu < G.D; ++nu) {
//                     G(s,lam,mu,nu) = N01(rng);
//                 }
//             }
//         }
//         // Make the configuration traceless at this site
//         G.make_traceless_at_site(s);
//     }
// }