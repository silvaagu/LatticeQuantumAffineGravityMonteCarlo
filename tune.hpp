#pragma once
#include <algorithm>
#include "metropolis_site.hpp" // for MCParams

inline void tune_sigma(MCParams& P, double acc_rate) {
    // nudge, don’t swing; keep within sane bounds
    if (acc_rate > 0.60)      P.sigma *= 1.20;
    else if (acc_rate < 0.30) P.sigma /= 1.20;
    // if (P.sigma < 1e-6) P.sigma = 1e-6;
    // if (P.sigma > 1.0)  P.sigma = 1.0;
}
