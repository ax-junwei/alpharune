// Gumbel root-search math (agents/gumbel.h): the Sequential Halving visit
// schedule against DeepMind mctx's get_sequence_of_considered_visits
// (vectors below produced by mctx/_src/seq_halving.py at main), Gumbel noise
// from raw bits, and hand-worked v_mix / completed Q / sigma / pi' goldens.
//
//   ./build/riftbound_gumbel_tests

#include <gtest/gtest.h>

#include "agents/gumbel.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <map>
#include <random>
#include <vector>

namespace riftbound::test::gumbel_math {

using namespace ::riftbound::gumbel;

TEST(GumbelScheduleTest, MatchesMctxSequences) {
    const std::map<std::pair<int, int>, std::vector<int>> mctx = {
        {{1, 5}, {0, 1, 2, 3, 4}},
        {{2, 8}, {0, 0, 1, 1, 2, 2, 3, 3}},
        {{4, 16}, {0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5}},
        {{8, 16}, {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 3, 3}},
        {{16, 16}, std::vector<int>(16, 0)},
        {{16, 32}, {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                    1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3}},
        {{16, 50}, {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2,
                    2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11}},
        {{3, 10}, {0, 0, 0, 1, 1, 2, 2, 3, 3, 4}},
        {{8, 32}, {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2,
                   3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10}},
        {{12, 24}, {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 2, 2, 2, 3, 3, 3}},
        {{25, 24}, std::vector<int>(24, 0)},
    };
    for (const auto& [mn, want] : mctx)
        EXPECT_EQ(consideredVisitSequence(mn.first, mn.second), want)
            << "m=" << mn.first << " n=" << mn.second;
    EXPECT_TRUE(consideredVisitSequence(4, 0).empty());
    EXPECT_EQ(consideredVisitSequence(0, 3), (std::vector<int>{0, 1, 2}));
}

/// Per-rank visits when the ranking is stable (SPEC §1.2 table): rank r is
/// visited at simulation k when it is the first candidate with N == seq[k].
std::vector<int> perRankVisits(int m, int n) {
    const auto seq = consideredVisitSequence(m, n);
    std::vector<int> visits(static_cast<size_t>(std::max(m, 1)), 0);
    for (int t : seq) {
        for (auto& v : visits) {
            if (v == t) { ++v; break; }
        }
    }
    return visits;
}

TEST(GumbelScheduleTest, PerRankVisitsMatchTheSpecTable) {
    using V = std::vector<int>;
    EXPECT_EQ(perRankVisits(4, 16), (V{6, 6, 2, 2}));
    EXPECT_EQ(perRankVisits(8, 16), (V{4, 4, 2, 2, 1, 1, 1, 1}));
    EXPECT_EQ(perRankVisits(16, 16), V(16, 1));
    EXPECT_EQ(perRankVisits(4, 32), (V{12, 12, 4, 4}));
    EXPECT_EQ(perRankVisits(8, 32), (V{11, 11, 3, 3, 1, 1, 1, 1}));
    EXPECT_EQ(perRankVisits(16, 32), (V{4, 4, 4, 4, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1}));
    EXPECT_EQ(perRankVisits(4, 50), (V{19, 19, 6, 6}));
    EXPECT_EQ(perRankVisits(8, 50), (V{15, 15, 6, 6, 2, 2, 2, 2}));
    EXPECT_EQ(perRankVisits(16, 50), (V{12, 12, 5, 5, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1}));
    for (int n : {16, 32, 50})
        for (int m : {1, 2, 3, 4, 8, 16, 20}) {
            int sum = 0;
            for (int v : perRankVisits(m, n)) sum += v;
            EXPECT_EQ(sum, n) << "m=" << m << " n=" << n;
        }
}

TEST(GumbelNoiseTest, FromRawBits) {
    EXPECT_DOUBLE_EQ(gumbelFromBits(0), -std::log(-std::log(std::ldexp(1.0, -54))));
    const double top = gumbelFromBits(UINT64_MAX);
    EXPECT_TRUE(std::isfinite(top));
    EXPECT_GT(top, 30.0);
    EXPECT_DOUBLE_EQ(gumbelFromBits(1ull << 63),
                     -std::log(-std::log(0.5 + std::ldexp(1.0, -54))));
    // The low 11 bits are dropped.
    EXPECT_EQ(gumbelFromBits(0x123456789ABCD800ull), gumbelFromBits(0x123456789ABCDFFFull));
    std::mt19937_64 rng(2022);
    double sum = 0.0;
    constexpr int kDraws = 1000000;
    for (int i = 0; i < kDraws; ++i) sum += gumbelFromBits(rng());
    EXPECT_NEAR(sum / kDraws, 0.5772156649, 0.005);   // Euler-Mascheroni
}

TEST(GumbelCompletedQTest, MixedValueHandExample) {
    // v_hat=0.2, pi=(0.5,0.3,0.2), q=(0.6,?,-0.4), N=(2,0,1):
    // (0.2 + 3 * (0.5*0.6 + 0.2*(-0.4)) / 0.7) / 4 = 2/7.
    const std::vector<double> prior{0.5, 0.3, 0.2};
    const std::vector<double> q{0.6, 123.0, -0.4};   // q of an unvisited action is ignored
    const std::vector<int> n{2, 0, 1};
    EXPECT_NEAR(mixedValue(0.2, prior, q, n), 2.0 / 7.0, 1e-15);
    // No visits: v_hat.
    EXPECT_EQ(mixedValue(0.2, prior, q, {0, 0, 0}), 0.2);
    // A zero prior is floored at DBL_MIN, not divided by zero.
    EXPECT_NEAR(mixedValue(0.0, {0.0, 1.0}, {0.5, 0.0}, {1, 0}), 0.25, 1e-15);

    const auto cq = completedQ(0.2, prior, q, n);
    EXPECT_EQ(cq[0], 0.6);
    EXPECT_NEAR(cq[1], 2.0 / 7.0, 1e-15);
    EXPECT_EQ(cq[2], -0.4);
    const auto qhat = completedQNormalized(0.2, prior, q, n);
    EXPECT_NEAR(qhat[0], 1.0, 1e-15);
    EXPECT_NEAR(qhat[1], 0.6857142857142857, 1e-15);
    EXPECT_NEAR(qhat[2], 0.0, 1e-15);
    // All equal: the 1e-8 floor, every q_hat is 0.
    EXPECT_EQ(completedQNormalized(0.3, {0.5, 0.5}, {0.3, 0.3}, {1, 1}),
              (std::vector<double>{0.0, 0.0}));
    EXPECT_EQ(completedQNormalized(0.3, {0.5, 0.5}, {0.0, 0.0}, {0, 0}),
              (std::vector<double>{0.0, 0.0}));
}

TEST(GumbelCompletedQTest, SigmaAndImprovedPolicyHandExample) {
    const std::vector<double> prior{0.5, 0.3, 0.2};
    const std::vector<double> qhat{1.0, 0.6857142857142857, 0.0};
    const std::vector<int> n{2, 0, 1};
    // (c_visit + max N) * c_scale * q_hat = 52 * q_hat.
    const auto s1 = sigma(qhat, n, 50.0, 1.0);
    EXPECT_NEAR(s1[0], 52.0, 1e-12);
    EXPECT_NEAR(s1[1], 35.65714285714286, 1e-12);
    EXPECT_EQ(s1[2], 0.0);
    const auto s01 = sigma(qhat, n, 50.0, 0.1);
    EXPECT_NEAR(s01[0], 5.2, 1e-12);
    EXPECT_NEAR(s01[1], 3.565714285714286, 1e-12);

    std::vector<double> logits;
    for (double p : prior) logits.push_back(std::log(p));
    // softmax(log pi + sigma), c_scale 0.1:
    //   z = (ln .5 + 5.2, ln .3 + 3.5657..., ln .2) -> (0.89345, 0.10458, 0.00197).
    const auto pi01 = improvedPolicy(logits, s01);
    EXPECT_NEAR(pi01[0], 0.8934461556824593, 1e-12);
    EXPECT_NEAR(pi01[1], 0.10458234300781935, 1e-12);
    EXPECT_NEAR(pi01[2], 0.0019715013097213376, 1e-12);
    EXPECT_NEAR(pi01[0] + pi01[1] + pi01[2], 1.0, 1e-15);
    // c_scale 1: near-greedy on q_hat.
    const auto pi1 = improvedPolicy(logits, s1);
    EXPECT_NEAR(pi1[0], 0.9999999520776007, 1e-12);
    EXPECT_NEAR(pi1[1], 4.792239934707492e-08, 1e-15);
    EXPECT_EQ(std::max_element(pi1.begin(), pi1.end()) - pi1.begin(), 0);
    // sigma = 0: softmax(logits) = the prior.
    const auto pi0 = improvedPolicy(logits, {0.0, 0.0, 0.0});
    for (size_t i = 0; i < prior.size(); ++i) EXPECT_NEAR(pi0[i], prior[i], 1e-15);
    // Large logits do not overflow (max-subtracted).
    const auto big = improvedPolicy({1000.0, 999.0}, {0.0, 0.0});
    EXPECT_NEAR(big[0], 1.0 / (1.0 + std::exp(-1.0)), 1e-15);
}

TEST(GumbelNonRootTest, DeterministicSelectHandExample) {
    // pi' = (0.6, 0.4), N = (1, 0): 0.6 - 1/2 = 0.1 < 0.4 - 0 -> the second.
    EXPECT_EQ(deterministicSelect({0.6, 0.4}, {1, 0}), 1);
    EXPECT_EQ(deterministicSelect({0.6, 0.4}, {0, 0}), 0);
    // Ties go to the lower position.
    EXPECT_EQ(deterministicSelect({0.5, 0.5}, {0, 0}), 0);
    EXPECT_EQ(deterministicSelect({}, {}), -1);
}

}  // namespace riftbound::test::gumbel_math
