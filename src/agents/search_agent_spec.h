#pragma once
/// @file search_agent_spec.h
/// The options of a search seat on the command line, shared by the
/// `riftbound` binary (src/main.cpp), `deck_explorer`
/// (tools/deck_explorer.cpp) and `search_strength` so they accept the same
/// specs:
///
///   mcts:sims=N
///   ismcts:sims=N[,world=sampled|perfect][,det=uniform|weighted][,det_region=CODES]
///          [,select=uct|puct|gumbel][,c=X][,m=N][,c_visit=X][,c_scale=X]
///          [,gscale=X][,nonroot=deterministic|puct]
///   alpha[:sims=N][,world=sampled|perfect][,det=uniform|weighted][,det_region=CODES]
///          [,select=uct|puct|gumbel][,c=X][,m=N][,c_visit=X][,c_scale=X]
///          [,gscale=X][,nonroot=deterministic|puct][,model=PATH]
///
/// `det` chooses how a sampled world draws the opponent's unseen cards
/// (agents/determinizer.h): `uniform` (the default) or `weighted`
/// (tournament-weighted, agents/deck_prior.h). `det_region` filters the
/// tournament lists the weighted prior is read from: ALL (the default) or
/// region codes joined by '+' (NA+EU), as `--region` names them. Both are
/// options of a sampled world only: rejected for mcts (it draws no world)
/// and with world=perfect (it searches the real cards).
///
/// `select` (default `uct`) is the root rule of ismcts and alpha seats.
/// `c` is UCT's exploration constant or PUCT's c_puct (default 2.0, the
/// long-standing agent value). `m`, `c_visit`, `c_scale`, `gscale` and
/// `nonroot` are Gumbel-only and rejected unless `select=gumbel`. Agent
/// seats default `gscale=0` (a deterministic search; the g draws are still
/// taken). `model=PATH` is alpha-only: a V3 checkpoint used as the
/// evaluator (LibTorch builds); a bad path is an error.
///
/// `select` and the Gumbel keys are rejected for mcts (perfect-information
/// OpenSpiel MCTS, untouched).
///
/// Parsing only; no agent is built here (the agents live outside
/// riftbound_core), so tests link it from riftbound_core.

#include "agents/determinizer.h"

#include <string>

namespace riftbound {

/// Simulations of a bare `alpha` seat (AlphaAgent::kDefaultSims).
inline constexpr int kDefaultAlphaSims = 50;

/// Default UCT / PUCT exploration constant of a search seat.
inline constexpr double kDefaultAgentC = 2.0;

struct SearchAgentSpec {
    std::string raw;
    std::string kind;                 // "mcts", "ismcts" or "alpha"
    int sims = 0;
    bool sims_set = false;            // alpha may omit sims (kDefaultAlphaSims)
    bool perfect_world = false;       // world=perfect
    DeterminizerMode det = DeterminizerMode::Uniform;
    bool det_set = false;             // det= was written
    std::string det_region = "ALL";   // RegionFilter::parse spec (',' separated)

    // Root selection (ismcts / alpha). Default UCT, c=2, as today's seats.
    std::string select = "uct";       // uct | puct | gumbel
    bool select_set = false;
    double c = kDefaultAgentC;
    bool c_set = false;

    // Gumbel-only (rejected unless select=gumbel). gscale defaults to 0 on
    // agent seats (Q6), not the self-play default of 1.
    int gumbel_m = 0;                 // 0 = auto
    bool gumbel_m_set = false;
    double gumbel_c_visit = 50.0;
    bool gumbel_c_visit_set = false;
    double gumbel_c_scale = 1.0;
    bool gumbel_c_scale_set = false;
    double gumbel_scale = 0.0;
    bool gumbel_scale_set = false;
    std::string gumbel_nonroot = "deterministic";  // deterministic | puct
    bool gumbel_nonroot_set = false;

    // alpha only: V3 checkpoint path (empty = heuristic evaluator).
    std::string model;
};

/// mcts, ismcts or alpha.
bool isSearchAgentKind(const std::string& kind);
/// ismcts and alpha draw worlds; mcts searches the real position only.
bool searchAgentTakesWorld(const std::string& kind);

/// Parses a search seat spec (above). Throws std::invalid_argument with a
/// message naming the spec on an unknown kind, an unknown or malformed
/// option, sims <= 0 (a bare alpha means kDefaultAlphaSims), det= /
/// det_region= on mcts or together with world=perfect, an invalid region,
/// select= / c= / Gumbel keys / model= on mcts, Gumbel-only keys without
/// select=gumbel, or model= on a non-alpha seat.
SearchAgentSpec parseSearchAgentSpec(const std::string& spec);

/// `ismcts:N`, `mcts:N` and `ismcts-perfect:N` (the search_strength aliases)
/// become full specs (`ismcts:sims=N`, …, `ismcts:sims=N,world=perfect`).
/// A string that already has `=` is left alone; anything else is returned
/// unchanged for `parseSearchAgentSpec` to accept or reject.
std::string expandSearchAgentAlias(const std::string& spec);

/// Appends `,select=X` (or `:select=X`) to a search spec unless it already
/// names `select=`. Used by deck_explorer `--stage2-select`.
std::string appendSearchSelect(const std::string& spec, const std::string& select);

}  // namespace riftbound
