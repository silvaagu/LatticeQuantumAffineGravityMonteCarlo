#pragma once
#include <cassert>
#include <cmath>
#include "lattice.hpp"
#include "gamma_field.hpp"

inline void compute_holonomy_pair(const Lattice& lat,
                                  const GammaField& G,
                                  int s, int mu,
                                  double* outU,     // U_μ(s)
                                  double* outU_inv) // U_μ^(-1)(s)
{
    const int D = lat.D;
    const double eps = lat.a;
    const int s_plus_mu = lat.nbr_plus(s, mu);
    const double eps2_half = 0.5 * eps * eps;
    const double inv_eps = 1.0 / eps;
    
    // Initialize both as identity matrices
    for (int lam = 0; lam < D; ++lam) {
        for (int nu = 0; nu < D; ++nu) {
            const int idx = lam*D + nu;
            const bool is_diag = (lam == nu);
            outU[idx] = is_diag ? 1.0 : 0.0;
            outU_inv[idx] = is_diag ? 1.0 : 0.0;
        }
    }
    
    // Process all matrix elements
    for (int lam = 0; lam < D; ++lam) {
        for (int nu = 0; nu < D; ++nu) {
            const int idx = lam*D + nu;
            
            // Get current Gamma values (only access each once)
            const double gamma_curr = G(s, lam, nu, mu);
            const double gamma_next = G(s_plus_mu, lam, nu, mu);
            
            // First-order terms: ±ε·Γ_μ(s)
            outU[idx] -= eps * gamma_curr;      // U = I - ε·Γ
            outU_inv[idx] += eps * gamma_curr;  // U^(-1) = I + ε·Γ
            
            // Compute shared quadratic term once: Γ^λ_κμ(s) · Γ^κ_νμ(s)
            double quadratic_term = 0.0;
            for (int kappa = 0; kappa < D; ++kappa) {
                quadratic_term += G(s, lam, kappa, mu) * G(s, kappa, nu, mu);
            }
            
            // Compute derivative term once: (Γ^λ_νμ(s+μ̂) - Γ^λ_νμ(s)) / ε
            const double deriv_term = (gamma_next - gamma_curr) * inv_eps;
            
            // Second-order terms with shared computation
            outU[idx] += eps2_half * (quadratic_term + deriv_term);      // +deriv for U
            outU_inv[idx] += eps2_half * (quadratic_term - deriv_term);  // -deriv for U^(-1)
        }
    }
}

// Second-order approximation of link holonomy U_μ(s) according to the draft
// Ũ_μ(x) = I - ε·Γ_μ(x) + (ε²/2)·[Γ_μ(x)² + (1/ε)·(Γ_μ(x+ε·μ̂) - Γ_μ(x))]
inline void compute_holonomy_link(const Lattice& lat,
                                  const GammaField& G,
                                  int s, int mu,
                                  double* outU)
{
    const int D = lat.D;
    const double eps = lat.a;
    const int s_plus_mu = lat.nbr_plus(s, mu);
    
    // Initialize as identity matrix
    for (int lam = 0; lam < D; ++lam) {
        for (int nu = 0; nu < D; ++nu) {
            outU[lam*D + nu] = (lam == nu) ? 1.0 : 0.0;
        }
    }
    
    // First-order term: -ε·Γ^λ_νμ(s)
    for (int lam = 0; lam < D; ++lam) {
        for (int nu = 0; nu < D; ++nu) {
            outU[lam*D + nu] -= eps * G(s, lam, nu, mu);
        }
    }
    
    // Second-order terms: (ε²/2)·[Γ^λ_κμ(s)·Γ^κ_νμ(s) + (1/ε)·(Γ^λ_νμ(s+μ̂) - Γ^λ_νμ(s))]
    const double eps2_half = 0.5 * eps * eps;
    for (int lam = 0; lam < D; ++lam) {
        for (int nu = 0; nu < D; ++nu) {
            double second_order = 0.0;
            
            // Quadratic term: Γ^λ_κμ(s) · Γ^κ_νμ(s)
            for (int kappa = 0; kappa < D; ++kappa) {
                second_order += G(s, lam, kappa, mu) * G(s, kappa, nu, mu);
            }
            
            // Derivative term: (1/ε) · (Γ^λ_νμ(s+μ̂) - Γ^λ_νμ(s))
            const double deriv_term = (G(s_plus_mu, lam, nu, mu) - G(s, lam, nu, mu)) / eps;
            second_order += deriv_term;
            
            outU[lam*D + nu] += eps2_half * second_order;
        }
    }
}

// Second-order approximation of inverse link holonomy U_μ^(-1)(s) according to the draft
// Ũ_μ^(-1)(x) = I + ε·Γ_μ(x) + (ε²/2)·[Γ_μ(x)² - (1/ε)·(Γ_μ(x+ε·μ̂) - Γ_μ(x))]
inline void compute_inverse_holonomy_link(const Lattice& lat,
                                          const GammaField& G,
                                          int s, int mu,
                                          double* outU_inv)
{
    const int D = lat.D;
    const double eps = lat.a;
    const int s_plus_mu = lat.nbr_plus(s, mu);
    
    // Initialize as identity matrix
    for (int lam = 0; lam < D; ++lam) {
        for (int nu = 0; nu < D; ++nu) {
            outU_inv[lam*D + nu] = (lam == nu) ? 1.0 : 0.0;
        }
    }
    
    // First-order term: +ε·Γ^λ_νμ(s) (note the plus sign!)
    for (int lam = 0; lam < D; ++lam) {
        for (int nu = 0; nu < D; ++nu) {
            outU_inv[lam*D + nu] += eps * G(s, lam, nu, mu);
        }
    }
    
    // Second-order terms: (ε²/2)·[Γ^λ_κμ(s)·Γ^κ_νμ(s) - (1/ε)·(Γ^λ_νμ(s+μ̂) - Γ^λ_νμ(s))]
    const double eps2_half = 0.5 * eps * eps;
    for (int lam = 0; lam < D; ++lam) {
        for (int nu = 0; nu < D; ++nu) {
            double second_order = 0.0;
            
            // Quadratic term: Γ^λ_κμ(s) · Γ^κ_νμ(s)
            for (int kappa = 0; kappa < D; ++kappa) {
                second_order += G(s, lam, kappa, mu) * G(s, kappa, nu, mu);
            }
            
            // Derivative term: -(1/ε) · (Γ^λ_νμ(s+μ̂) - Γ^λ_νμ(s)) (note the minus sign!)
            const double deriv_term = -(G(s_plus_mu, lam, nu, mu) - G(s, lam, nu, mu)) / eps;
            second_order += deriv_term;
            
            outU_inv[lam*D + nu] += eps2_half * second_order;
        }
    }
}

// Compute Wilson loop W̃_μν(s) around elementary plaquette (μ,ν) at site s using the approximated holonomies
// W̃_μν(s) = Ũ_μ(s) · Ũ_ν(s+μ) · Ũ_μ^(-1)(s+ν) · Ũ_ν^(-1)(s)
inline void compute_wilson_loop_plaquette(const Lattice& lat,
                                         const GammaField& G,
                                         int s, int mu, int nu,
                                         double* outW)  // Wilson loop W̃_μν
{
    const int D = lat.D;
    
    // Get the four corner sites of the plaquette
    const int s_plus_mu = lat.nbr_plus(s, mu);
    const int s_plus_nu = lat.nbr_plus(s, nu);
    
    // Allocate workspace for link matrices
    std::vector<double> U_mu_s(D*D), U_nu_s_plus_mu(D*D), U_mu_inv_s_plus_nu(D*D), U_nu_inv_s(D*D);
    std::vector<double> temp1(D*D), temp2(D*D), temp3(D*D);
    
    // Compute the four link holonomies for Wilson loop W̃_μν
    compute_holonomy_link(lat, G, s, mu, U_mu_s.data());                              // Ũ_μ(s)
    compute_holonomy_link(lat, G, s_plus_mu, nu, U_nu_s_plus_mu.data());             // Ũ_ν(s+μ)
    compute_inverse_holonomy_link(lat, G, s_plus_nu, mu, U_mu_inv_s_plus_nu.data()); // Ũ_μ^(-1)(s+ν)
    compute_inverse_holonomy_link(lat, G, s, nu, U_nu_inv_s.data());                 // Ũ_ν^(-1)(s)
    
    // Compute Wilson loop: W̃ = Ũ_μ(s) · Ũ_ν(s+μ) · Ũ_μ^(-1)(s+ν) · Ũ_ν^(-1)(s)
    // Step 1: temp1 = Ũ_μ(s) · Ũ_ν(s+μ)
    for (int i = 0; i < D; ++i) {
        for (int j = 0; j < D; ++j) {
            temp1[i*D + j] = 0.0;
            for (int k = 0; k < D; ++k) {
                temp1[i*D + j] += U_mu_s[i*D + k] * U_nu_s_plus_mu[k*D + j];
            }
        }
    }
    
    // Step 2: temp2 = temp1 · Ũ_μ^(-1)(s+ν)
    for (int i = 0; i < D; ++i) {
        for (int j = 0; j < D; ++j) {
            temp2[i*D + j] = 0.0;
            for (int k = 0; k < D; ++k) {
                temp2[i*D + j] += temp1[i*D + k] * U_mu_inv_s_plus_nu[k*D + j];
            }
        }
    }
    
    // Step 3: outW = temp2 · Ũ_ν^(-1)(s)
    for (int i = 0; i < D; ++i) {
        for (int j = 0; j < D; ++j) {
            outW[i*D + j] = 0.0;
            for (int k = 0; k < D; ++k) {
                outW[i*D + j] += temp2[i*D + k] * U_nu_inv_s[k*D + j];
            }
        }
    }
}

// Compute the Ricci tensor R_ρν at site s using Wilson loops according to the draft
// R_ρν^lat(x) ≈ -(1/(2ε²)) · Σ_α [(W̃_αν(x) - W̃_να(x)))^α_ρ]
inline void compute_ricci_site_wilson(const Lattice& lat,
                                     const GammaField& G,
                                     int s,
                                     double* outR,
                                     bool symmetrize = true)
{
    const int D = lat.D;
    const double eps = lat.a;
    const double coeff = -1.0 / (2.0 * eps * eps);
    
    assert(s >= 0 && s < lat.V);
    assert(outR != nullptr);
    
    // Initialize Ricci tensor
    for (int rho = 0; rho < D; ++rho) {
        for (int nu = 0; nu < D; ++nu) {
            outR[rho*D + nu] = 0.0;
        }
    }
    
    // Workspace for Wilson loop matrices
    std::vector<double> W_alpha_nu(D*D), W_nu_alpha(D*D);
    
    // Sum over all α indices to build the Ricci tensor R_ρν
    for (int alpha = 0; alpha < D; ++alpha) {
        for (int nu = 0; nu < D; ++nu) {
            if (alpha != nu) {  // Skip diagonal terms (they would be zero anyway)
                
                // Compute Wilson loops W̃_αν and W̃_να (reverse direction)
                compute_wilson_loop_plaquette(lat, G, s, alpha, nu, W_alpha_nu.data());
                compute_wilson_loop_plaquette(lat, G, s, nu, alpha, W_nu_alpha.data());  // Reverse direction
                
                // Extract the Ricci tensor component: R_ρν += coeff * (W̃_αν - W̃_να)^α_ρ
                for (int rho = 0; rho < D; ++rho) {
                    double diff = W_alpha_nu[alpha*D + rho] - W_nu_alpha[alpha*D + rho];
                    outR[rho*D + nu] += coeff * diff;
                }
            }
        }
    }
    
    if (symmetrize) {
        // R_(ρν) = (R_ρν + R_νρ) / 2
        for (int rho = 0; rho < D; ++rho) {
            for (int nu = rho; nu < D; ++nu) {
                const double R_rn = outR[rho*D + nu];
                const double R_nr = outR[nu*D + rho];
                const double S = 0.5 * (R_rn + R_nr);
                outR[rho*D + nu] = S;
                outR[nu*D + rho] = S;
            }
        }
    }
}