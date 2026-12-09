#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

// Exact Hamiltonian-cycle dynamic program, with city 0 fixed as the start.
extern "C" double held_karp(const double* distances, int n) {
    if (n < 2 || n > 20) return std::numeric_limits<double>::quiet_NaN();
    const int m = n - 1;
    const uint32_t count = uint32_t(1) << m;
    const double inf = std::numeric_limits<double>::infinity();
    std::vector<double> dp(static_cast<size_t>(count) * m, inf);
    for (int j = 0; j < m; ++j) dp[(size_t(1) << j) * m + j] = distances[j + 1];
    for (uint32_t mask = 1; mask < count; ++mask) {
        uint32_t remaining = mask;
        while (remaining) {
            const int j = __builtin_ctz(remaining);
            remaining &= remaining - 1;
            const uint32_t previous = mask ^ (uint32_t(1) << j);
            if (!previous) continue;
            double best = inf;
            uint32_t from = previous;
            while (from) {
                const int k = __builtin_ctz(from);
                from &= from - 1;
                best = std::min(best, dp[static_cast<size_t>(previous) * m + k]
                                     + distances[(k + 1) * n + j + 1]);
            }
            dp[static_cast<size_t>(mask) * m + j] = best;
        }
    }
    double best = inf;
    for (int j = 0; j < m; ++j)
        best = std::min(best, dp[static_cast<size_t>(count - 1) * m + j] + distances[(j + 1) * n]);
    return best / n;
}
