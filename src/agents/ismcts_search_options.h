#pragma once
/// @file ismcts_search_options.h
/// The selection rule and options of the information-set search
/// (IsMctsSearch, agents/ismcts_search.h), with no OpenSpiel or engine
/// includes, so agent headers (mcts_agent.h) can take them by value
/// without pulling OpenSpiel/absl into every includer.

#include <string>

namespace riftbound {

enum class SelectionPolicy { UCT, PUCT, Gumbel };

/// "uct" / "puct" / "gumbel".
const char* toString(SelectionPolicy policy);
/// "uct" / "puct" / "gumbel"; throws std::invalid_argument otherwise.
SelectionPolicy parseSelectionPolicy(const std::string& text);

/// The Gumbel rule below the root: the paper's deterministic
/// pi' - N / (1 + sum N) (default), or PUCT (ablation).
enum class GumbelNonRoot { Deterministic, Puct };

/// "deterministic" / "puct".
const char* toString(GumbelNonRoot rule);
/// "deterministic" / "puct"; throws std::invalid_argument otherwise.
GumbelNonRoot parseGumbelNonRoot(const std::string& text);

struct IsMctsSearchOptions {
    SelectionPolicy policy = SelectionPolicy::UCT;
    /// The exploration constant: UCT's c, or PUCT's c_puct.
    double c = 2.0;
    int max_simulations = 50;
    /// Key every node by what the ROOT's player observes (single-observer
    /// ISMCTS) instead of by what the player to move observes. With sampled
    /// worlds the opponent's own observation names the cards each world drew
    /// for them, so keyed by it every opponent decision would be a new node
    /// in every world.
    bool root_player_keys = true;
    /// PUCT only (ignored under UCT; must be off under Gumbel): Dirichlet
    /// root noise.
    double dirichlet_alpha = 0.0;
    double dirichlet_fraction = 0.0;

    // Gumbel only (ignored by UCT/PUCT):
    /// Max considered root actions. 0 (default) = min(16, max(1, sims / 2));
    /// either way capped at |U| (`gumbelConsideredCount`).
    int gumbel_m = 0;
    /// sigma's visit offset and scale: (c_visit + max N) * c_scale * q_hat.
    double gumbel_c_visit = 50.0;
    double gumbel_c_scale = 1.0;
    /// Multiplier on g (0: no noise, a deterministic search; the draws are
    /// still taken).
    double gumbel_scale = 1.0;
    GumbelNonRoot gumbel_nonroot = GumbelNonRoot::Deterministic;
};

}  // namespace riftbound
