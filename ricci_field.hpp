#pragma once
#include <vector>
#include <cassert>
#include <algorithm>
#include "lattice.hpp"
#include "gamma_field.hpp"
#include "ricci_compute.hpp"

struct RicciField {
    int D;  // dimension
    int V;  // number of lattice sites
    std::vector<double> R; // storage: R[s][mu][nu], symmetric matrix at each site

    RicciField(int D_, int V_) : D(D_), V(V_), R(static_cast<std::size_t>(V_)*D_*D_, 0.0) {
        assert(D > 0 && V > 0);
    }

    // Flat index for R_{ mu nu }(site s)
    inline std::size_t idx(int s, int mu, int nu) const {
        assert(s >= 0 && s < V);
        assert(mu >= 0 && mu < D && nu >= 0 && nu < D);
        // site-major, then mu, then nu
        return (static_cast<std::size_t>(s)*D + mu)*D + nu;
    }

    // Mutable access
    inline double& operator()(int s, int mu, int nu) {
        return R[idx(s,mu,nu)];
    }

    // Const access
    inline double operator()(int s, int mu, int nu) const {
        return R[idx(s,mu,nu)];
    }

    // Fill with zero
    inline void fill_zero() { 
        std::fill(R.begin(), R.end(), 0.0); 
    }

    // Compute Ricci tensor at site s from given Gamma field
    void compute_at_site(const Lattice& lat, const GammaField& G, int s, bool symmetrize=true) {
        assert(s >= 0 && s < V);
        compute_ricci_site(lat, G, s, &R[s*D*D], symmetrize);
    }

    // Compute the entire Ricci field from Gamma
    void compute_all(const Lattice& lat, const GammaField& G, bool symmetrize=true) {
        for (int s = 0; s < V; ++s) {
            compute_at_site(lat, G, s, symmetrize);
        }
    }

    // Update Ricci tensor for a site and all its neighbors (call after Gamma update)
    void update_site_and_affected(const Lattice& lat, const GammaField& G, int s, bool symmetrize=true) {
        // Update at site s
        compute_at_site(lat, G, s, symmetrize);
        
        // Update at all neighbors (they depend on Gamma at s through derivatives)
        for (int rho = 0; rho < D; ++rho) {
            compute_at_site(lat, G, lat.nbr_minus(s, rho), symmetrize);
            compute_at_site(lat, G, lat.nbr_plus(s, rho), symmetrize);
        }
    }

    // For debugging: check symmetry of Ricci tensor at all sites
    bool verify_symmetry(double tolerance=1e-10) const {
        for (int s = 0; s < V; ++s) {
            for (int mu = 0; mu < D; ++mu) {
                for (int nu = mu+1; nu < D; ++nu) {
                    double diff = std::abs((*this)(s,mu,nu) - (*this)(s,nu,mu));
                    if (diff > tolerance) return false;
                }
            }
        }
        return true;
    }
    
    // Set the Ricci tensor at a given site from a vector in row-major order
    // This allows callers (e.g. metropolis updates) to copy precomputed
    // Ricci tensors directly into the field without recomputing.
    void set_tensor_at(int s, const std::vector<double>& tensor) {
        assert(s >= 0 && s < V);
        assert(tensor.size() == static_cast<size_t>(D*D));
        // Copy into the flat storage for site s
        std::copy(tensor.begin(), tensor.end(), R.begin() + static_cast<size_t>(s) * D * D);
    }

};