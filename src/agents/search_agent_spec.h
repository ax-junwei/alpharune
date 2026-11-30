#pragma once
/// @file search_agent_spec.h
/// The options of a search seat on the command line, shared by the
/// `riftbound` binary (src/main.cpp) and `deck_explorer`
/// (tools/deck_explorer.cpp) so the two accept the same specs:
///
///   mcts:sims=N
///   ismcts:sims=N[,world=sampled|perfect][,det=uniform|weighted][,det_region=CODES]
///   alpha[:sims=N][,world=sampled|perfect][,det=uniform|weighted][,det_region=CODES]
///
/// `det` chooses how a sampled world draws the opponent's unseen cards
/// (agents/determinizer.h): `uniform` (the default) or `weighted`
/// (tournament-weighted, agents/deck_prior.h). `det_region` filters the
/// tournament lists the weighted prior is read from: ALL (the default) or
/// region codes joined by '+' (NA+EU), as `--region` names them. Both are
/// options of a sampled world only: rejected for mcts (it draws no world)
/// and with world=perfect (it searches the real cards).
///
/// Parsing only; no agent is built here (the agents live outside
/// riftbound_core), so tests link it from riftbound_core.

#include "agents/determinizer.h"

#include <string>

namespace riftbound {

/// Simulations of a bare `alpha` seat (AlphaAgent::kDefaultSims).
inline constexpr int kDefaultAlphaSims = 50;

struct SearchAgentSpec {
    std::string raw;
    std::string kind;                 // "mcts", "ismcts" or "alpha"
    int sims = 0;
    bool sims_set = false;            // alpha may omit sims (kDefaultAlphaSims)
    bool perfect_world = false;       // world=perfect
    DeterminizerMode det = DeterminizerMode::Uniform;
    bool det_set = false;             // det= was written
    std::string det_region = "ALL";   // RegionFilter::parse spec (',' separated)
};

/// mcts, ismcts or alpha.
bool isSearchAgentKind(const std::string& kind);
/// ismcts and alpha draw worlds; mcts searches the real position only.
bool searchAgentTakesWorld(const std::string& kind);

/// Parses a search seat spec (above). Throws std::invalid_argument with a
/// message naming the spec on an unknown kind, an unknown or malformed
/// option, sims <= 0 (a bare alpha means kDefaultAlphaSims), det= /
/// det_region= on mcts or together with world=perfect, or an invalid region.
SearchAgentSpec parseSearchAgentSpec(const std::string& spec);

}  // namespace riftbound
