#include <iostream>
#include <iomanip>
#include <cmath>
#include <fstream>
#include <sstream>
#include <string>

#include "lattice.hpp"
#include "gamma_field.hpp"
#include "ricci_compute.hpp"
#include "ricci_field.hpp"
#include "determinant.hpp"
#include "action_site.hpp"
#include "action_total.hpp"
#include "metropolis_site.hpp"
#include "sweep.hpp"
#include "initialization_gamma_field.hpp"   // init_gamma_zero (optional clarity)
#include "tune.hpp"                       // tune_sigma
#include "link_holonomy_field.hpp"     // LinkHolonomyField for tracking holonomies

// --------- User knobs ----------
static const int    D  = 2;     // spacetime dimension
static std::vector<int> N = {100, 100};  // sites per axis (different in each dimension)
static const double a  = 1;   // lattice spacing
static const double dimlessprefactor = 2.8; // action prefactor not including the area of a point
static const double alpha = dimlessprefactor*pow(a,D); // action prefactor including the area of a point
static const int    NSWEEPS = 50000;
static const bool   SYMMETRIZE_RICCI = true;
static const bool   USE_WILSON_LOOPS = false;  // Use Wilson loop approximation instead of finite differences
// -------------------------------

// Save Ricci tensor field to binary file with metadata in filename and header
void save_ricci_field(const Lattice& lat, const RicciField& R, int sweep, const std::string& prefix="ricci") {
    std::ostringstream fname;
    fname << "OutputRicci/" << prefix
          << "_D" << lat.D
          << "_N";
    for (int d = 0; d < lat.D; ++d) fname << lat.N[d] << "-";
    fname << "a" << a
          << "_pref" << dimlessprefactor
          << "_sweep" << sweep << ".dat";
    std::ofstream out(fname.str(), std::ios::binary);
    
    // Write metadata header: D, lattice sizes, a, dimlessprefactor
    out.write(reinterpret_cast<const char*>(&lat.D), sizeof(int));
    for (int d = 0; d < lat.D; ++d) {
        out.write(reinterpret_cast<const char*>(&lat.N[d]), sizeof(int));
    }
    out.write(reinterpret_cast<const char*>(&a), sizeof(double));
    out.write(reinterpret_cast<const char*>(&dimlessprefactor), sizeof(double));
    
    // Write Ricci tensor data for each site
    out.write(reinterpret_cast<const char*>(R.R.data()), 
             sizeof(double) * R.R.size());
}

// Save Gamma connection field to binary file with metadata in filename and header
void save_gamma_field(const Lattice& lat, const GammaField& G, int sweep, const std::string& prefix="gamma") {
    std::ostringstream fname;
    fname << "OutputRicci/" << prefix
          << "_D" << lat.D
          << "_N";
    for (int d = 0; d < lat.D; ++d) fname << lat.N[d] << "-";
    fname << "a" << a
          << "_pref" << dimlessprefactor
          << "_sweep" << sweep << ".dat";
    std::ofstream out(fname.str(), std::ios::binary);
    
    // Write metadata header: D, lattice sizes, a, dimlessprefactor
    out.write(reinterpret_cast<const char*>(&lat.D), sizeof(int));
    for (int d = 0; d < lat.D; ++d) {
        out.write(reinterpret_cast<const char*>(&lat.N[d]), sizeof(int));
    }
    out.write(reinterpret_cast<const char*>(&a), sizeof(double));
    out.write(reinterpret_cast<const char*>(&dimlessprefactor), sizeof(double));
    
    // Write Gamma connection data for each site
    out.write(reinterpret_cast<const char*>(G.a.data()), 
             sizeof(double) * G.a.size());
}

int main() {
    // 1) Build lattice with different sizes per dimension
    Lattice lat(N, a);

    // 2) Allocate Gamma field, Ricci field, and Link Holonomy field (all zeros)
    GammaField G(D, lat.V);
    RicciField R(D, lat.V);
    LinkHolonomyField H(D, lat.V);  // Track holonomies for export/analysis
    
    // 3) Monte Carlo params
    MCParams P;
    P.alpha = alpha;
    P.sigma = 0.01;          // reduced proposal stddev for constrained updates
    P.rng.seed(1234567ULL);  // deterministic runs

    // init_gamma_random(G,P.sigma);  // explicit, even though constructor zeros
    init_gamma_zero(G);  // explicit, even though constructor zeros

    // 4) Initial computations
    H.compute_all(lat, G);   // Initialize holonomies from Gamma field
    double S0 = action_sum(lat, G, alpha, SYMMETRIZE_RICCI, USE_WILSON_LOOPS);
    std::cout << std::fixed << std::setprecision(8);
    std::cout << "Initial action S = " << S0 << " (using " 
              << (USE_WILSON_LOOPS ? "Wilson loops" : "finite differences") << ")\n";

    // Initial Ricci field computation
    R.compute_all(lat, G, SYMMETRIZE_RICCI);

    // 5) Run sweeps
    for (int it = 1; it <= NSWEEPS; ++it) {
        // Do one sweep, passing both Ricci and Holonomy fields to be maintained
        SweepStats st = sweep_once(lat, G, &R, &H, P, SYMMETRIZE_RICCI, USE_WILSON_LOOPS);
        double S = action_sum(lat, G, alpha, SYMMETRIZE_RICCI, USE_WILSON_LOOPS);
        double acc_rate = st.total ? double(st.accepted)/st.total : 0.0;
        tune_sigma(P, acc_rate);
        
        // Print progress
        std::cout << "Sweep " << it
                << "  acc " << st.accepted << "/" << st.total
                << " (" << 100.0*acc_rate << "%)"
                << "  sigma=" << P.sigma
                << "  S=" << S << "\n";

        // Save Ricci and Gamma fields every 100 sweeps after thermalization
        if(USE_WILSON_LOOPS){
            if (it >= 2000 && it % 100 == 0) {
                save_ricci_field(lat, R, it);
                save_gamma_field(lat, G, it);  // Also save the connection field
            }
        }else{
            if (it >= 25000 && it % 100 == 0) {
                save_ricci_field(lat, R, it);
                save_gamma_field(lat, G, it);  // Also save the connection field
            }
        }
    }

    return 0;
}
