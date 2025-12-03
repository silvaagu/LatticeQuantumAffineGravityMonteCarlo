#pragma once
#include "lattice.hpp"
#include "gamma_field.hpp"
#include "metropolis_site.hpp"  // metropolis_site_full, MCParams

// Simple stats container
struct SweepStats {
    int accepted;
    int total;
};

// One full sweep: visit every site once (in order), propose full-site Γ update.
inline SweepStats sweep_once(const Lattice& lat,
                             GammaField& G,
                             RicciField* R,     // Optional: nullptr if no Ricci tracking needed
                             LinkHolonomyField* H,  // Optional: nullptr if no holonomy tracking needed  
                             MCParams& P,
                             bool symmetrize = true,
                             bool use_wilson = false)
{
    SweepStats st{0, 0};
    double dS = 0.0; // throwaway; keep if you want diagnostics
    
    for (int s = 0; s < lat.V; ++s) {
        const bool acc = metropolis_site_full(lat, G, R, H, s, P, dS, symmetrize, use_wilson);
        ++st.total;
        if (acc) ++st.accepted;
    }
    return st;
}
