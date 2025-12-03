#pragma once
#include <vector>
#include <random>
#include <cmath>
#include <cassert>
#include <algorithm> // std::copy

#include "lattice.hpp"
#include "gamma_field.hpp"
#include "action_site.hpp"   // action_at_site_ws (uses ricci + det)
#include "wilson_ricci_compute.hpp"  // Optimized holonomy computations
#include "link_holonomy_field.hpp"  // LinkHolonomyField

// Holds action computation results including Ricci tensors
struct LocalActionResult {
    double action;                     // Total action contribution
    std::vector<int> sites;           // Affected sites
    std::vector<std::vector<double>> ricci_tensors;  // Ricci tensor for each site
};

// Monte Carlo parameters (kept minimal)
struct MCParams {
    double alpha = 1.0;   // action prefactor
    double sigma = 0.01;  // proposal stddev for each Γ component
    std::mt19937_64 rng{0xC0FFEEULL};
};

// --- 1) Affected sites by changing Γ at site s ---
// With central differences, R(t) depends on Γ at t and at t±ê_eta.
// So modifying Γ(s) affects R at { s } ∪ { s±ê_rho for all rho }.
inline void affected_sites_finite_diff(const Lattice& lat, int s, std::vector<int>& out) {
    out.clear();
    out.reserve(1 + 2*lat.D);
    out.push_back(s);
    for (int rho = 0; rho < lat.D; ++rho) {
        out.push_back(lat.nbr_minus(s, rho));
        out.push_back(lat.nbr_plus (s, rho));
    }
    // Optional: de-dup if N=2 along some axis; skipped for speed.
}

// --- Wilson loop affected sites (CORRECT PLAQUETTE ENUMERATION) ---
// When you change Γ at site s, you affect all plaquettes that contain s as a corner.
// Find all such plaquettes, then include all their corner sites.
inline void affected_sites_wilson_loops(const Lattice& lat, int s, std::vector<int>& out) {
    const int D = lat.D;
    out.clear();
    out.reserve(1 + 4*D); // Conservative upper bound
    
    std::vector<bool> visited(lat.V, false);
    auto add_site = [&](int site) {
        if (!visited[site]) {
            visited[site] = true;
            out.push_back(site);
        }
    };
    
    // Find all plaquettes that contain s as a corner
    // For each plaquette base t and directions (μ,ν), check if s is a corner
    
    // A plaquette W_μν(t) has corners {t, t+μ, t+ν, t+μ+ν}
    // Site s is in this plaquette if s ∈ {t, t+μ, t+ν, t+μ+ν}
    // This means the plaquette base t ∈ {s, s-μ, s-ν, s-μ-ν}
    
    for (int mu = 0; mu < D; ++mu) {
        for (int nu = mu + 1; nu < D; ++nu) {  // Only upper triangular to avoid duplication
            // Find all plaquette bases t where s is a corner
            std::vector<int> plaquette_bases = {
                s,                                                    // s = t
                lat.nbr_minus(s, mu),                                // s = t+μ → t = s-μ
                lat.nbr_minus(s, nu),                                // s = t+ν → t = s-ν
                lat.nbr_minus(lat.nbr_minus(s, mu), nu)              // s = t+μ+ν → t = s-μ-ν
            };
            
            // For each plaquette base, add all its corners
            for (int t : plaquette_bases) {
                add_site(t);                                      // Corner: t
                add_site(lat.nbr_plus(t, mu));                   // Corner: t+μ
                add_site(lat.nbr_plus(t, nu));                   // Corner: t+ν
                add_site(lat.nbr_plus(lat.nbr_plus(t, mu), nu)); // Corner: t+μ+ν
            }
        }
    }
    
    // Final safety check: remove any duplicates that might have slipped through
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
}

// Unified affected sites function that dispatches based on method
inline void affected_sites(const Lattice& lat, int s, std::vector<int>& out, bool use_wilson = false) {
    if (use_wilson) {
        affected_sites_wilson_loops(lat, s, out);
    } else {
        affected_sites_finite_diff(lat, s, out);
    }
}

// --- 2) Local action on a given set of sites (workspace version) ---
inline LocalActionResult local_action_on(const Lattice& lat,
                              const GammaField& G,
                              const std::vector<int>& sites,
                              double alpha,
                              double* Rws,          // D*D workspace
                              bool symmetrize = true,
                              bool use_wilson = false)
{
    LocalActionResult result;
    result.action = 0.0;
    result.sites = sites;  // Store affected sites
    result.ricci_tensors.reserve(sites.size());
    
    for (int s : sites) {
        auto ar = action_at_site_ws(lat, G, s, alpha, Rws, symmetrize, use_wilson);
        result.action += ar.action;
        result.ricci_tensors.push_back(std::move(ar.ricci));
    }
    return result;
}

// --- 3) Metropolis update: perturb the whole Γ(s,:,:,:) in one proposal ---
inline bool metropolis_site_full(const Lattice& lat,
                                 GammaField& G,
                                 RicciField* R,      // Optional: nullptr if no Ricci tracking needed
                                 LinkHolonomyField* H,  // Optional: nullptr if no holonomy tracking needed
                                 int s,
                                 MCParams& P,
                                 double& dS_out,           // ΔS for diagnostics
                                 bool symmetrize = true,   // pass-through to Ricci
                                 bool use_wilson = false)  // use Wilson loops or finite differences
{
    const int D = lat.D;
    assert(s >= 0 && s < lat.V);

    // Workspace for Ricci (reused across evaluations)
    std::vector<double> Rws(static_cast<size_t>(D) * D, 0.0);

    // Affected stencil (depends on whether using Wilson loops or finite differences)
    std::vector<int> sites;
    affected_sites(lat, s, sites, use_wilson);
    
    // // Debug output - print affected sites count for first few updates
    // static int debug_count = 0;
    // if (debug_count < 3 && use_wilson) {
    //     std::cout << "Site: " << s << " -> Wilson affected sites: " << sites.size() 
    //               << " (vs " << (1 + 2*lat.D) << " for finite diff)\n";
    //     debug_count++;
    // }

    // Compute old local action and Ricci tensors on affected sites
    LocalActionResult old_result = local_action_on(lat, G, sites, P.alpha, Rws.data(), symmetrize, use_wilson);
    const double S_old = old_result.action;

    // Backup old Γ at site s
    const size_t block = static_cast<size_t>(D)*D*D;
    const size_t base  = static_cast<size_t>(s) * block;
    std::vector<double> backup(block);
    std::copy(G.a.begin() + base, G.a.begin() + base + block, backup.begin());

    // Propose: add i.i.d. N(0, sigma) noise to every component at site s
    std::normal_distribution<double> N01(0.0, P.sigma);
    for (size_t t = 0; t < block; ++t) {
        G.a[base + t] = backup[t] + N01(P.rng);
    }
    
    
    // // Propose: modify a single random component of the block (less aggressive)
    // std::normal_distribution<double> N01(0.0, P.sigma);
    // std::uniform_int_distribution<int> pick(0, static_cast<int>(block) - 1);
    // const int t = pick(P.rng);
    // const size_t ti = static_cast<size_t>(t);
    // G.a[base + ti] = backup[ti] + N01(P.rng);

    // Make symmetric only samples to delete torsion from the integration degrees of freedom
    G.make_symmetric_at_site(s);

    // // Project to traceless subspace (keeps configuration in constrained space)
    // G.make_traceless_at_site(s);

    // Compute new local action and Ricci tensors
    LocalActionResult new_result = local_action_on(lat, G, sites, P.alpha, Rws.data(), symmetrize, use_wilson);
    const double S_new = new_result.action;
    const double dS = S_new - S_old;

    // Metropolis accept/reject
    std::uniform_real_distribution<double> U(0.0, 1.0);
    const bool accept = (dS <= 0.0) || (U(P.rng) < std::exp(-dS));
    dS_out = dS;

    if (!accept) {
        // Revert Γ(s) from backup
        std::copy(backup.begin(), backup.end(), G.a.begin() + base);
        // No need to recompute Ricci or holonomies on reject - old values still valid
    } else {
        // On accept: update Ricci and Holonomy fields
        if (R != nullptr) {
            // Copy our already-computed Ricci tensors to the field
            for (size_t i = 0; i < sites.size(); i++) {
                R->set_tensor_at(sites[i], new_result.ricci_tensors[i]);
            }
        }
        
        if (H != nullptr) {
            // Update holonomies affected by Γ(s) change
            H->compute_at(lat, G, s, 0);  // Update all directions at site s
            for (int mu = 1; mu < lat.D; ++mu) {
                H->compute_at(lat, G, s, mu);
            }
            // Also update holonomies where s appears in derivative terms
            for (int mu = 0; mu < lat.D; ++mu) {
                int s_minus = lat.nbr_minus(s, mu);
                H->compute_at(lat, G, s_minus, mu);
            }
        }
    }
    return accept;
}
