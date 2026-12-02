#include "agents/gumbel.h"

#include <algorithm>
#include <cfloat>
#include <cmath>

namespace riftbound::gumbel {

std::vector<int> consideredVisitSequence(int m, int n) {
    std::vector<int> sequence;
    if (n <= 0) return sequence;
    if (m <= 1) {
        sequence.reserve(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) sequence.push_back(i);
        return sequence;
    }
    // int(math.ceil(math.log2(m))), exactly, without floating point.
    int log2max = 0;
    while ((1LL << log2max) < static_cast<long long>(m)) ++log2max;
    std::vector<int> visits(static_cast<size_t>(m), 0);
    int considered = m;
    while (static_cast<int>(sequence.size()) < n) {
        const int extra = std::max(1, n / (log2max * considered));
        for (int e = 0; e < extra; ++e) {
            for (int i = 0; i < considered; ++i) sequence.push_back(visits[static_cast<size_t>(i)]);
            for (int i = 0; i < considered; ++i) ++visits[static_cast<size_t>(i)];
        }
        considered = std::max(2, considered / 2);
    }
    sequence.resize(static_cast<size_t>(n));
    return sequence;
}

double gumbelFromBits(uint64_t x) {
    // (2^53 - 1) + 0.5 is not a double: it rounds to 2^53, so the top draw
    // would give u = 1 and g = +inf. Clamp it to the largest double below 1
    // (only x >> 11 == 2^53 - 1 is affected).
    const double u = std::min((static_cast<double>(x >> 11) + 0.5) * 0x1.0p-53,
                              1.0 - 0x1.0p-53);
    return -std::log(-std::log(u));
}

double mixedValue(double v_hat, const std::vector<double>& prior, const std::vector<double>& q,
                  const std::vector<int>& n) {
    long long sum_n = 0;
    double sum_p = 0.0;
    for (size_t i = 0; i < n.size(); ++i) {
        sum_n += n[i];
        if (n[i] > 0) sum_p += std::max(DBL_MIN, prior[i]);
    }
    if (sum_n <= 0 || sum_p <= 0.0) return v_hat;
    double weighted_q = 0.0;
    for (size_t i = 0; i < n.size(); ++i)
        if (n[i] > 0) weighted_q += std::max(DBL_MIN, prior[i]) * q[i] / sum_p;
    const double total = static_cast<double>(sum_n);
    return (v_hat + total * weighted_q) / (total + 1.0);
}

std::vector<double> completedQ(double v_hat, const std::vector<double>& prior,
                               const std::vector<double>& q, const std::vector<int>& n) {
    const double mix = mixedValue(v_hat, prior, q, n);
    std::vector<double> out(n.size());
    for (size_t i = 0; i < n.size(); ++i) out[i] = n[i] > 0 ? q[i] : mix;
    return out;
}

std::vector<double> completedQNormalized(double v_hat, const std::vector<double>& prior,
                                         const std::vector<double>& q,
                                         const std::vector<int>& n) {
    std::vector<double> out = completedQ(v_hat, prior, q, n);
    if (out.empty()) return out;
    const auto [lo, hi] = std::minmax_element(out.begin(), out.end());
    const double min_v = *lo;
    const double range = std::max(*hi - min_v, 1e-8);
    for (double& v : out) v = (v - min_v) / range;
    return out;
}

std::vector<double> sigma(const std::vector<double>& qhat, const std::vector<int>& n,
                          double c_visit, double c_scale) {
    int max_n = 0;
    for (int v : n) max_n = std::max(max_n, v);
    const double scale = (c_visit + static_cast<double>(max_n)) * c_scale;
    std::vector<double> out(qhat.size());
    for (size_t i = 0; i < qhat.size(); ++i) out[i] = scale * qhat[i];
    return out;
}

std::vector<double> improvedPolicy(const std::vector<double>& logits,
                                   const std::vector<double>& sigma) {
    std::vector<double> out(logits.size());
    if (out.empty()) return out;
    double best = -INFINITY;
    for (size_t i = 0; i < logits.size(); ++i) {
        out[i] = logits[i] + (i < sigma.size() ? sigma[i] : 0.0);
        best = std::max(best, out[i]);
    }
    double sum = 0.0;
    for (double& v : out) {
        v = std::exp(v - best);
        sum += v;
    }
    for (double& v : out) v /= sum;
    return out;
}

int deterministicSelect(const std::vector<double>& improved, const std::vector<int>& n) {
    long long total = 0;
    for (int v : n) total += v;
    const double denom = 1.0 + static_cast<double>(total);
    int best = -1;
    double best_v = -INFINITY;
    for (size_t i = 0; i < improved.size(); ++i) {
        const double v = improved[i] - static_cast<double>(n[i]) / denom;
        if (v > best_v) {
            best_v = v;
            best = static_cast<int>(i);
        }
    }
    return best;
}

}  // namespace riftbound::gumbel
