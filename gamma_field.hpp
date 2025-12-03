#pragma once
#include <vector>
#include <cassert>
#include <algorithm>

struct GammaField {
    int D;  // dimension
    int V;  // number of lattice sites
    std::vector<double> a; // storage: Gamma[s][lam][mu][nu]

    GammaField(int D_, int V_) : D(D_), V(V_), a(static_cast<std::size_t>(V_)*D_*D_*D_, 0.0) {
        assert(D > 0 && V > 0);
    }

    // Flat index for Γ^lam_{ mu nu }(site s)
    inline std::size_t idx(int s, int lam, int mu, int nu) const {
        assert(s >= 0 && s < V);
        assert(lam >= 0 && lam < D && mu >= 0 && mu < D && nu >= 0 && nu < D);
        // site-major, then lam, then mu, then nu
        return ((static_cast<std::size_t>(s)*D + lam)*D + mu)*D + nu;
    }

    // Mutable access
    inline double& operator()(int s, int lam, int mu, int nu) {
        return a[idx(s,lam,mu,nu)];
    }

    // Const access
    inline double operator()(int s, int lam, int mu, int nu) const {
        return a[idx(s,lam,mu,nu)];
    }

    // Optional aliases to make it read like Gamma[s][lam][mu][nu]:
    // define an accessor proxy type
    struct Site {
        double* ptr; int D;
        inline double& operator()(int lam,int mu,int nu){
            return ptr[((lam*D)+mu)*D+nu];
        }
    };
    inline Site site(int s){
        return Site{ &a[static_cast<std::size_t>(s)*D*D*D], D };
    }

    // Fill with zero
    inline void fill_zero() { std::fill(a.begin(), a.end(), 0.0); }

    // Make Gamma traceless at a site (sum_lambda Gamma^lambda_{lambda nu} = 0)
    inline void make_traceless_at_site(int s) {
        assert(s >= 0 && s < V);
        
        // For each nu
        for (int nu = 0; nu < D; ++nu) {
            // Compute current trace
            double trace = 0.0;
            for (int lambda = 0; lambda < D; ++lambda) {
                trace += (*this)(s, lambda, lambda, nu);
            }
            
            // Subtract average to make traceless
            double correction = trace / static_cast<double>(D);
            for (int lambda = 0; lambda < D; ++lambda) {
                (*this)(s, lambda, lambda, nu) -= correction;
            }
        }
    }

    // Symmetrize the lower two indices (mu, nu) of the connection at site s.
    // For each lambda, replace Gamma^lambda_{mu nu} and Gamma^lambda_{nu mu}
    // with their average so that the last two indices are symmetric.
    inline void make_symmetric_at_site(int s) {
        assert(s >= 0 && s < V);
        for (int lam = 0; lam < D; ++lam) {
            for (int mu = 0; mu < D; ++mu) {
                for (int nu = mu + 1; nu < D; ++nu) {
                    double a_old = (*this)(s, lam, mu, nu);
                    double b_old = (*this)(s, lam, nu, mu);
                    double avg = 0.5 * (a_old + b_old);
                    (*this)(s, lam, mu, nu) = avg;
                    (*this)(s, lam, nu, mu) = avg;
                }
            }
        }
    }
};
