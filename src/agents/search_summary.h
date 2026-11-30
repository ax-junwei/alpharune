#pragma once
/// @file search_summary.h
/// What an information-set search (`IsMctsSearch`, agents/ismcts_search.h)
/// found at its root, and the root mix that turns its visit counts into the
/// move an `IsMctsAgent` / `AlphaAgent` plays. Kept apart from the search so
/// headers that only report a search do not pull in OpenSpiel.

#include <cstdint>
#include <random>
#include <vector>

namespace riftbound {

/// What the last search of an `IsMctsAgent` (or a V3 self-play decision)
/// found at its root, per option of the live decision. For a recorder: the
/// visit distribution is the search's policy (a teacher's target),
/// `root_value` its estimate of the position. `chosen` is the action the root
/// mix played, which can be any option close to the most visited one.
struct SearchSummary {
    /// False when the decision was answered without a search (one option, the
    /// setup battlefield choice, or no position to search from); the vectors
    /// are then empty and `chosen` is still the index answered.
    bool searched = false;
    /// Index into the live legal list of the option played. When `searched`,
    /// this is the root mix (`chooseMixedRootAction`): proportional to visits
    /// among actions close to the most visited, or that action alone when the
    /// others are clearly behind.
    int chosen = -1;
    /// Per live legal index: root visits, and the mean return of the deciding
    /// player over them (0 where unvisited).
    std::vector<int> visits;
    std::vector<double> value;
    /// PUCT only: the root prior per live legal index after Dirichlet noise,
    /// as evaluated once on the first world (0 where that world did not offer
    /// the option). Empty under UCT.
    std::vector<double> prior;
    /// Visit-weighted mean return of the deciding player at the root.
    double root_value = 0.0;
    int simulations = 0;

    /// Root visits normalised to a distribution over the live legal list
    /// (pi_a = N(a) / sum_b N(b)); all zero when nothing was visited.
    std::vector<double> policy() const {
        std::vector<double> out(visits.size(), 0.0);
        long long total = 0;
        for (int v : visits) total += v;
        if (total <= 0) return out;
        for (size_t i = 0; i < visits.size(); ++i)
            out[i] = static_cast<double>(visits[i]) / static_cast<double>(total);
        return out;
    }
};

/// An action shares the root mix when its visit count is at least this
/// fraction of the most-visited action. 3/4: a near-tie is mixed, and a
/// wider gap stays a pure play.
constexpr int kRootMixNumer = 3;
constexpr int kRootMixDenom = 4;

/// True when `count` is in the root mix against a leader of `best` visits.
/// Zero never qualifies. The comparison is `count * 4 >= best * 3`, so a
/// count of exactly three quarters of the leader is included.
inline bool inRootVisitMix(int count, int best) {
    return best > 0 && count > 0 &&
           static_cast<long long>(count) * kRootMixDenom >=
               static_cast<long long>(best) * kRootMixNumer;
}

/// Index of the action ISMCTS and alpha play from root visit counts.
///
/// The support is every index `inRootVisitMix` accepts. One of them is
/// drawn with probability proportional to its visits, walking the support
/// in index order, from `rng`. A support of one is returned without
/// drawing, so a clear best does not depend on the seed and does not
/// advance `rng`. Returns -1 when nothing was visited.
int chooseMixedRootAction(const std::vector<int>& visits, std::mt19937_64& rng);

} // namespace riftbound
