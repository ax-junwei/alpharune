#pragma once
/// @file meta_deck_search.h
/// The card-scoring blend and 1-opt local search behind
/// `--build-mode ranked|sleeper` (rules/deck_builder.h). Pure functions over
/// a table of per-card facts, so tests can pin every term.
///
/// Per-card utility, with E and Sleeper from `CardRanker::rank` and p_meta the
/// card's playrate in the anchoring archetype cluster:
///
///   E_norm  = min(E, 3) / 3
///   Sl_norm = min(Sleeper, 3) / 3       (0 when p_meta >= 0.15)
///   ranked:  U = 0.55 E_norm + 0.45 p_meta      (U = E_norm with no saved list)
///   sleeper: U = 0.45 E_norm + 0.20 p_meta + sleeper_bonus * Sl_norm
///   u(c, k) = U(c) * gamma(c, k),  gamma = {1.00, 0.94, 0.86} (energy <= 4)
///                                         {1.00, 0.85, 0.70} (energy >= 5)
///
/// Objective of a 39-card Main Deck D:
///
///   F(D) = sum_c sum_{k=1..cnt(c)} u(c, k)
///        - 0.12 CurveDev(D) - 0.18 TypeDev(D) - 0.08 PowerExcess(D, D_0)
///   CurveDev    = 0.5 sum_{b=0..5} |n_D(b) - n_target(b)|   (energy bands)
///   TypeDev     = 0.5 sum_{t in U,S,G} |n_D(t) - n_target(t)|
///   PowerExcess = max(0, power(D) - power(D_0) - 2)
///
/// Local search: up to `swap_budget` steepest-ascent single-copy swaps
/// (remove one copy of a card in D, add one copy of a candidate), each
/// legal by `DeckModel::isLegalSwap`, never taking a core staple
/// (p_meta >= 0.80) to 0 copies, in sleeper mode keeping the copies of
/// sleeper-eligible cards (p_meta < 0.15) <= `max_sleeper_copies` (a swap
/// that does not raise that count is allowed when the anchor already
/// exceeds it), and accepted only when dF > 1e-6. Ties (within 1e-12) go to
/// the smallest (add_id, remove_id).

#include "core/card_db.h"
#include "rules/deck_model.h"
#include "rules/deck_validator.h"

#include <array>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace riftbound {

enum class BuildMode { Legacy, Ranked, Sleeper };

const char* toString(BuildMode mode);
/// "legacy" / "ranked" / "sleeper", any case; nullopt otherwise.
std::optional<BuildMode> parseBuildMode(const std::string& text);

inline constexpr int kSearchEnergyBands = 6;
inline constexpr double kSleeperPlayrate = 0.15;
inline constexpr double kCoreStaplePlayrate = 0.80;
inline constexpr double kCurveWeight = 0.12;
inline constexpr double kTypeWeight = 0.18;
inline constexpr double kPowerWeight = 0.08;
inline constexpr double kPowerSlack = 2.0;
inline constexpr double kMinDelta = 1e-6;

/// gamma(c, k) for copy k = 1, 2, 3, ... (k > 3 uses the third factor).
double copyGamma(int energy_cost, int k);

/// U(c). `have_lists` false (no saved list) makes ranked U = E_norm.
double baseUtility(BuildMode mode, double efficiency, double sleeper, double p_meta,
                   bool have_lists, double sleeper_bonus);

/// What the search knows about one card (keyed by CardDefId raw).
struct SearchCard {
    std::string name;  // lower-case name: copies of one name share gamma
    CardType type = CardType::Unit;
    int energy_cost = 0;
    int power_cost = 0;
    int band = 0;  // 0..5
    double utility = 0.0;
    double efficiency = 0.0;
    double p_meta = 0.0;
    bool sleeper_eligible = false;  // p_meta < 0.15
};
using SearchTable = std::unordered_map<uint32_t, SearchCard>;

struct ObjectiveTargets {
    std::array<int, kSearchEnergyBands> bands{};
    int units = 0;
    int spells = 0;
    int gear = 0;
    int anchor_power = 0;  // power(D_0)
};

struct ObjectiveTerms {
    double utility = 0.0;
    double curve_dev = 0.0;
    double type_dev = 0.0;
    double power_excess = 0.0;
    double total = 0.0;
};

/// F(D) term by term. A card missing from `table` adds no utility and counts
/// as band 0, power 0 (callers put every deck card in the table).
ObjectiveTerms evaluateObjective(const std::vector<CardDefId>& main, const SearchTable& table,
                                 const ObjectiveTargets& targets);

struct LocalSearchConfig {
    BuildMode mode = BuildMode::Ranked;
    int swap_budget = 6;
    int max_sleeper_copies = 6;
    int legality_date = CardDef::kRadianceBanListDate;
};

struct SearchSwap {
    CardDefId out = kInvalidId;
    CardDefId in = kInvalidId;
    double delta = 0.0;
};

/// Copies of sleeper-eligible cards in `main`.
int sleeperCopies(const std::vector<CardDefId>& main, const SearchTable& table);

/// Runs the local search on `deck.main_deck` in place and returns the
/// accepted swaps in order. `candidates` are the cards that may come in.
/// Copy counts for `isLegalSwap` are taken over the main deck, the chosen
/// champion and the sideboard. `validator` (may be null) judges bans.
std::vector<SearchSwap> hillClimb(DeckSubmission& deck, CardDefId legend,
                                  const std::vector<CardDefId>& candidates,
                                  const SearchTable& table, const ObjectiveTargets& targets,
                                  const DeckModel& model, const DeckValidator* validator,
                                  const LocalSearchConfig& config, const CardDB& db);

}  // namespace riftbound
