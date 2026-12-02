#pragma once
/// @file gumbel.h
/// The pure math of Gumbel AlphaZero root search (Danihelka, Guez,
/// Schrittwieser, Silver, ICLR 2022, "Policy improvement by planning with
/// Gumbel"; DeepMind mctx `seq_halving.py`, `qtransforms.py`,
/// `policies.py`). No search state, no OpenSpiel: every function is a pure
/// function of its arguments, golden-tested in tests/test_gumbel.cpp.
///
/// No std:: random distribution is used anywhere (their output is
/// implementation-defined across standard libraries): the Gumbel noise is
/// computed from raw 64-bit generator output by `gumbelFromBits`.

#include <cstdint>
#include <vector>

namespace riftbound::gumbel {

/// mctx `get_sequence_of_considered_visits(m, n)`, verbatim semantics: the
/// visit count a root candidate must have to be visited at simulation k.
/// With m <= 1 the sequence is 0, 1, ..., n-1. Otherwise ceil(log2 m)
/// halvings: each phase every surviving candidate gets
/// max(1, floor(n / (ceil(log2 m) * survivors))) extra visits, survivors
/// halve with a floor of 2, repeating at 2 until n entries; truncated to n.
std::vector<int> consideredVisitSequence(int m, int n);

/// A standard Gumbel sample from one 64-bit draw, stdlib-independent:
///   u = ((x >> 11) + 0.5) * 2^-53,   g = -log(-log(u)),
/// then u is clamped to 1 - 2^-53. The unclamped formula is exact only
/// for (x >> 11) < 2^52: above that, k + 0.5 is a round-to-even tie in
/// double, so u is quantized to even k (a deterministic <= 2^-53 effect
/// under IEEE-754). The clamp is also needed at x = UINT64_MAX, because
/// (2^53 - 1) + 0.5 is not a double (it rounds to 2^53) and would give
/// u = 1 and g = +inf.
double gumbelFromBits(uint64_t x);

/// v_mix (Danihelka et al., App. D; mctx `_compute_mixed_value`):
///   (v_hat + sum_N * sum_{b: N_b > 0} pi_b q_b / sum_{b: N_b > 0} pi_b) / (1 + sum_N)
/// with pi_b floored at DBL_MIN. sum_N == 0 gives v_hat.
double mixedValue(double v_hat, const std::vector<double>& prior,
                  const std::vector<double>& q, const std::vector<int>& n);

/// Completed Q (q_a when N_a > 0, else v_mix), min-max rescaled over the
/// given actions: (cq - min) / max(max - min, 1e-8) (mctx rescale_values).
std::vector<double> completedQ(double v_hat, const std::vector<double>& prior,
                               const std::vector<double>& q, const std::vector<int>& n);
std::vector<double> completedQNormalized(double v_hat, const std::vector<double>& prior,
                                         const std::vector<double>& q,
                                         const std::vector<int>& n);

/// sigma(q_hat_a) = (c_visit + max_b N_b) * c_scale * q_hat_a.
std::vector<double> sigma(const std::vector<double>& qhat, const std::vector<int>& n,
                          double c_visit, double c_scale);

/// pi' = softmax(logits + sigma), max-subtracted, in double precision.
std::vector<double> improvedPolicy(const std::vector<double>& logits,
                                   const std::vector<double>& sigma);

/// The deterministic non-root rule (mctx `_select_non_root` /
/// Danihelka et al. eq. 14): argmax_a pi'(a) - N(a) / (1 + sum_b N(b)),
/// ties to the lowest position. Returns a position into `improved`;
/// -1 when empty.
int deterministicSelect(const std::vector<double>& improved, const std::vector<int>& n);

}  // namespace riftbound::gumbel
