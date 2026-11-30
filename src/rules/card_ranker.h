#pragma once
/// @file card_ranker.h
/// Per-card value efficiency for deckbuilding search, and "sleeper" cards the
/// saved lists overlook.
///
/// For each Standard-legal Main Deck card (not banned on the legality date,
/// default 20261123, and not a token card):
///
///   C_eff(c) = max(min_cost, 1.0 * energy + 1.6 * power + tempo_penalty - self_discount)
///   V(c)     = 1.8 * Draw(c) * (1.7 when the draw repeats)   (own draws; a card
///              every player or the opponent draws is weighted 0.2 / -0.3)
///            + 2.0 * FreeCards(c)          (free plays, cost cheats, tokens)
///            + 2.2 * Discounts(c)          (other cards' cost reductions, ramp)
///            + 1.0 * Baseline(c)           (stats, tempo keywords, interaction)
///   R(c)     = V(c) / C_eff(c)
///   E(c|L,S) = R(c) / mean R over the pool cards sharing c's (CardType, energy band)
///   Sleeper(c|L,S) = E(c|L,S) * (1 - playrate)^0.75 when playrate < 15%, else 0
///
/// L is the legend (its legal pool when one is named, every Standard-legal
/// card otherwise) and S the saved lists playrate is read from (the share of
/// lists that play at least one copy, main deck or champion). With no saved
/// list, playrate is 0 and marked unknown.
///
/// Every coefficient lives in configs/card_value_weights.json, with the same
/// values compiled in (`defaultCardValueWeights`), so the CLI and the tests
/// work without the file. The file can also carry per-card profile overrides
/// keyed by card name or def_id (rules/card_features.h).
///
/// Deterministic: the same CardDB, weights and lists always give the same
/// ranking, ties broken by value, cost, name and id. Reads no global state
/// (the legality date is a parameter), so rankers may run on many threads.

#include "core/card_db.h"
#include "rules/card_features.h"
#include "rules/region_filter.h"

#include <nlohmann/json.hpp>

#include <map>
#include <string>
#include <vector>

namespace riftbound {

struct CardValueWeights {
    int legality_date = CardDef::kRadianceBanListDate;  // 20261123

    // Effective cost.
    double energy_coeff = 1.0;
    double power_coeff = 1.6;
    double min_cost = 0.5;
    double tempo_penalty_additional_cost = 1.5;  // a mandatory additional cost
    double tempo_penalty_temporary = 1.2;        // [Temporary]
    double self_discount_realization = 0.6;      // printed self-discounts are conditional

    // Card draw / dig / tutor / recursion.
    double w_draw = 1.8;
    double repeatable_draw_multiplier = 1.7;
    double draw_per_card = 1.0;
    double draw_from_look = 0.6;
    double dig_per_card = 0.15;
    double tutor = 0.8;
    double predict = 0.15;
    double recycle = 0.15;
    double recursion = 0.8;
    double symmetric_per_card = 0.2;   // every player draws (a wheel): mostly card quality
    double opponent_per_card = -0.3;   // the opponent draws: a cost, not a gain

    // Free card generation / cost cheats.
    double w_free = 2.0;
    double free_play = 1.5;
    double cheat_from_deck = 0.5;
    double per_token = 0.5;

    // Cost discounts / ramp.
    double w_discount = 2.2;
    double discount_per_point = 0.6;
    double repeatable_discount_multiplier = 1.7;
    double ramp = 0.8;
    double per_add = 0.4;

    // Board / tempo / interaction baseline.
    double w_baseline = 1.0;
    double might_per_point = 0.45;
    double per_tempo_keyword = 0.25;
    double enters_ready = 0.3;
    double readies_unit = 0.3;
    double changes_might = 0.4;
    double removal = 1.8;
    double damage = 1.25;
    double stun = 0.75;
    double counter = 1.5;
    double bounce = 1.0;
    double move = 0.25;
    double recall = 0.25;

    double min_value = 0.1;

    /// Energy bands: a card is in band i, the first i with energy <= edge[i];
    /// past the last edge it is in band edges.size(). {1,2,3,4,5}: 0-1, 2, 3,
    /// 4, 5, 6+.
    std::vector<int> energy_band_edges = {1, 2, 3, 4, 5};

    double sleeper_playrate_threshold = 0.15;
    double sleeper_exponent = 0.75;

    /// Per-card profile overrides, keyed by def_id or lower-case card name.
    std::map<std::string, nlohmann::json> overrides;
};

/// The compiled-in weights (identical to configs/card_value_weights.json).
CardValueWeights defaultCardValueWeights();
/// Weights from JSON, starting from `defaultCardValueWeights()`. A key that is
/// missing keeps its default; `overrides` entries are merged over the default
/// ones (a partial file keeps the Undying Loyalty override unless it patches
/// that card itself). Throws std::runtime_error on a value of the wrong type.
CardValueWeights cardValueWeightsFromJson(const nlohmann::json& j);
nlohmann::json cardValueWeightsToJson(const CardValueWeights& w);
/// Weights from a file. Throws std::runtime_error when unreadable or not JSON.
CardValueWeights loadCardValueWeights(const std::string& path);
/// configs/card_value_weights.json under RIFTBOUND_ROOT, the working
/// directory or one of its parents; "" when none.
std::string findCardValueWeightsFile();

/// Share of saved lists that play a card (main deck or champion), by
/// lower-case card name.
struct Playrates {
    std::map<std::string, double> by_name;
    int lists = 0;  // lists read; 0 = playrate unknown
    double of(const std::string& name) const;
};
/// Playrates over the `.txt` lists under `roots` (rules/deck_builder.h,
/// `discoverDeckListRoots`). With `legend` set only that legend's lists count.
Playrates computePlayrates(const CardDB& db, CardDefId legend,
                           const std::vector<std::string>& roots);
/// Same, counting only lists `regions` keeps (`--region`; region_filter.h).
Playrates computePlayrates(const CardDB& db, CardDefId legend,
                           const std::vector<std::string>& roots, const RegionFilter& regions);

struct CardScoreBreakdown {
    CardDefId id = kInvalidId;
    std::string name;
    std::string def_id;
    CardType card_type = CardType::Unit;
    int energy_cost = 0;
    int power_cost = 0;
    int energy_band = 0;
    std::string energy_band_label;  // "0-1", "2", ..., "6+"

    double tempo_penalty = 0.0;
    double self_discount = 0.0;   // after self_discount_realization
    double effective_cost = 0.0;  // C_eff

    // Weighted contributions to V (group weight and multipliers applied).
    double draw_value = 0.0;
    double free_value = 0.0;
    double discount_value = 0.0;
    double baseline_value = 0.0;
    double value = 0.0;           // V

    double raw_efficiency = 0.0;  // V / C_eff
    double efficiency = 0.0;      // E: raw / band mean
    int band_size = 0;            // pool cards in the same (type, band)

    double playrate = 0.0;
    bool playrate_known = false;
    bool sleeper_eligible = false;
    double sleeper = 0.0;

    int rank = 0;                 // 1-based, by efficiency
    CardEffectProfile profile;
};

class CardRanker {
public:
    explicit CardRanker(const CardDB& db, CardValueWeights weights = defaultCardValueWeights());

    const CardValueWeights& weights() const { return weights_; }

    /// The profile of `card` with its manual override (def_id first, then name).
    CardEffectProfile profile(const CardDef& card) const;

    /// C_eff, V and V / C_eff of one card. Efficiency, playrate and sleeper
    /// need the pool and are left 0.
    CardScoreBreakdown scoreCard(const CardDef& card) const;

    /// The cards ranked: Standard-legal Main Deck cards on the weights'
    /// legality date, the legend's pool when `legend` is set. One printing per
    /// name (the lowest id). Sorted by efficiency, then value, cost, name, id.
    std::vector<CardScoreBreakdown> rank(CardDefId legend, const Playrates& playrates) const;

    /// The ids `rank` scores, ascending.
    std::vector<CardDefId> candidatePool(CardDefId legend) const;

    int energyBand(int energy_cost) const;

private:
    const CardDB& db_;
    CardValueWeights weights_;
};

/// Text table. `top` limits the rows (0 = all); the sleeper list shows up to
/// 10. `header` lines are printed first.
std::string formatCardRanking(const std::vector<CardScoreBreakdown>& ranked, int top,
                              const std::vector<std::string>& header);

/// JSON: {"cards": [...], "sleepers": [...]} plus `meta` merged at top level.
nlohmann::json cardRankingToJson(const std::vector<CardScoreBreakdown>& ranked, int top,
                                 const nlohmann::json& meta);

}  // namespace riftbound
