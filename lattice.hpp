#pragma once
#include <vector>    // std::vector
#include <array>     // std::array
#include <cassert>   // assert
#include <cstddef>   // std::size_t

// A D-dimensional periodic hypercubic lattice with N sites per dimension.
// Provides: site id <-> coordinates, fast neighbor lookup, and iteration helpers.
struct Lattice {
    int D;                 // number of dimensions
    std::vector<int> N;    // sites per axis (can be different in each dimension)
    int V;                 // total number of sites, V = product(N[d])
    double a;              // lattice spacing

    // For fast neighbor access:
    // For each site s and direction rho, we store the indices of the minus/plus neighbors.
    // Layout: nbr[(s*D + rho)][0 or 1], where [0]=minus neighbor, [1]=plus neighbor.
    std::vector<std::array<int,2> > nbr;

    // Lexicographic strides for converting coordinates -> id quickly:
    // stride[d] = N^d with stride[0] = 1.
    std::vector<int> stride;

    // Construct with same size N in all dimensions
    Lattice(int D_, int N_, double a_) : D(D_), N(D_, N_), V(1), a(a_) {
        assert(D > 0 && N_ > 0 && "D and N must be positive");
        init_lattice();
    }

    // Construct with different sizes per dimension
    Lattice(const std::vector<int>& N_, double a_) 
        : D(N_.size()), N(N_), V(1), a(a_) {
        assert(D > 0 && "Must specify at least one dimension");
        for (int n : N) assert(n > 0 && "All sizes must be positive");
        init_lattice();
    }

private:
    void init_lattice() {
        stride.resize(D);
        // Build strides and compute total volume V = product(N[d])
        for (int d = 0; d < D; ++d) {
            stride[d] = (d == 0 ? 1 : stride[d-1] * N[d-1]);
            V *= N[d];
        }
        // Allocate neighbor table: one entry per (site, direction)
        nbr.resize(static_cast<std::size_t>(V) * static_cast<std::size_t>(D));
        // Precompute all neighbors once (no modulo in hot loops)
        precompute_neighbors();
    }

public:

    // Convert D coordinates (x[0],...,x[D-1]) into a single site id in [0, V).
    // Accepts out-of-range coords and wraps them periodically.
    inline int id(const std::vector<int>& x) const {
        assert(static_cast<int>(x.size()) == D && "coord vector must have size D");
        int s = 0;
        for (int d = 0; d < D; ++d) {
            int xd = x[d] % N[d];      // allow large positive values
            if (xd < 0) xd += N[d];    // wrap negatives
            s += xd * stride[d];
        }
        return s;
    }

    // Convert a site id s back to coordinates x[0..D-1] (each in [0, N[d])).
    inline void coord(int s, std::vector<int>& x) const {
        assert(s >= 0 && s < V && "site id out of range");
        x.resize(D);
        // Extract each digit in base-N using the strides.
        for (int d = D - 1; d >= 0; --d) {
            x[d] = (s / stride[d]) % N[d];
        }
    }

    // Return the neighbor id of site s in direction rho (minus side).
    inline int nbr_minus(int s, int rho) const {
        assert(s >= 0 && s < V && rho >= 0 && rho < D);
        return nbr[s*D + rho][0];
    }

    // Return the neighbor id of site s in direction rho (plus side).
    inline int nbr_plus(int s, int rho) const {
        assert(s >= 0 && s < V && rho >= 0 && rho < D);
        return nbr[s*D + rho][1];
    }

    // Convenience: iterate all sites with a for-range style:
    // for (int s : lat.sites()) { ... }
    struct SiteRange {
        int V;
        struct It { int s; int operator*() const { return s; } void operator++(){ ++s; }
                    bool operator!=(const It& o) const { return s != o.s; } };
        It begin() const { return It{0}; }
        It end()   const { return It{V}; }
    };
    inline SiteRange sites() const { return SiteRange{V}; }

private:
    // Fill the neighbor table for all sites and directions, with periodic wrapping.
    void precompute_neighbors() {
        std::vector<int> x(D, 0);
        for (int s = 0; s < V; ++s) {
            coord(s, x); // decode coordinates of site s
            for (int rho = 0; rho < D; ++rho) {
                std::vector<int> xm = x; // one step minus along rho
                std::vector<int> xp = x; // one step plus  along rho
                xm[rho] = (x[rho] - 1 + N[rho]) % N[rho];
                xp[rho] = (x[rho] + 1) % N[rho];
                nbr[s*D + rho][0] = id(xm); // store minus neighbor
                nbr[s*D + rho][1] = id(xp); // store plus  neighbor
            }
        }
    }
};
