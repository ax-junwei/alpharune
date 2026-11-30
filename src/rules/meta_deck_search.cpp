/// @file meta_deck_search.cpp
/// Card-scoring blend and 1-opt local search. See meta_deck_search.h.

#include "rules/meta_deck_search.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <map>
#include <set>

namespace riftbound {
namespace {
constexpr double kTieEps = 1e-12;

const SearchCard* lookup(const SearchTable& table, CardDefId id) {
    auto it = table.find(id.raw());
    return it == table.end() ? nullptr : &it->second;
}
}  // namespace

const char* toString(BuildMode mode) {
    switch (mode) {
        case BuildMode::Legacy: return "legacy";
        case BuildMode::Ranked: return "ranked";
        case BuildMode::Sleeper: return "sleeper";
    }
    return "legacy";
}

std::optional<BuildMode> parseBuildMode(const std::string& text) {
    std::string t;
    for (char c : text)
        if (!std::isspace(static_cast<unsigned char>(c)))
            t.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
    if (t == "legacy") return BuildMode::Legacy;
    if (t == "ranked") return BuildMode::Ranked;
    if (t == "sleeper") return BuildMode::Sleeper;
    return std::nullopt;
}

double copyGamma(int energy_cost, int k) {
    static constexpr double kNormal[3] = {1.00, 0.94, 0.86};
    static constexpr double kHigh[3] = {1.00, 0.85, 0.70};
    const int i = std::clamp(k, 1, 3) - 1;
    return energy_cost >= 5 ? kHigh[i] : kNormal[i];
}

double baseUtility(BuildMode mode, double efficiency, double sleeper, double p_meta,
                   bool have_lists, double sleeper_bonus) {
    const double e_norm = std::min(std::max(efficiency, 0.0), 3.0) / 3.0;
    const double sl_norm =
        p_meta >= kSleeperPlayrate ? 0.0 : std::min(std::max(sleeper, 0.0), 3.0) / 3.0;
    switch (mode) {
        case BuildMode::Sleeper:
            return 0.45 * e_norm + 0.20 * p_meta + sleeper_bonus * sl_norm;
        case BuildMode::Ranked:
        case BuildMode::Legacy:
        default:
            return have_lists ? 0.55 * e_norm + 0.45 * p_meta : e_norm;
    }
}

ObjectiveTerms evaluateObjective(const std::vector<CardDefId>& main, const SearchTable& table,
                                 const ObjectiveTargets& targets) {
    ObjectiveTerms t;
    std::map<std::string, int> copies;
    std::array<int, kSearchEnergyBands> bands{};
    int units = 0, spells = 0, gear = 0, power = 0;
    for (CardDefId id : main) {
        const SearchCard* c = lookup(table, id);
        if (!c) {
            ++bands[0];
            continue;
        }
        const int k = ++copies[c->name];
        t.utility += c->utility * copyGamma(c->energy_cost, k);
        ++bands[static_cast<std::size_t>(std::clamp(c->band, 0, kSearchEnergyBands - 1))];
        if (c->type == CardType::Unit) ++units;
        else if (c->type == CardType::Spell) ++spells;
        else if (c->type == CardType::Gear) ++gear;
        power += c->power_cost;
    }
    int curve = 0;
    for (int b = 0; b < kSearchEnergyBands; ++b)
        curve += std::abs(bands[static_cast<std::size_t>(b)] - targets.bands[static_cast<std::size_t>(b)]);
    t.curve_dev = 0.5 * curve;
    t.type_dev = 0.5 * (std::abs(units - targets.units) + std::abs(spells - targets.spells) +
                        std::abs(gear - targets.gear));
    t.power_excess = std::max(0.0, static_cast<double>(power - targets.anchor_power) - kPowerSlack);
    t.total = t.utility - kCurveWeight * t.curve_dev - kTypeWeight * t.type_dev -
              kPowerWeight * t.power_excess;
    return t;
}

int sleeperCopies(const std::vector<CardDefId>& main, const SearchTable& table) {
    int n = 0;
    for (CardDefId id : main)
        if (const SearchCard* c = lookup(table, id); c && c->sleeper_eligible) ++n;
    return n;
}

std::vector<SearchSwap> hillClimb(DeckSubmission& deck, CardDefId legend,
                                  const std::vector<CardDefId>& candidates,
                                  const SearchTable& table, const ObjectiveTargets& targets,
                                  const DeckModel& model, const DeckValidator* validator,
                                  const LocalSearchConfig& config, const CardDB& db) {
    std::vector<SearchSwap> accepted;
    std::vector<CardDefId> adds = candidates;
    std::sort(adds.begin(), adds.end());
    adds.erase(std::unique(adds.begin(), adds.end()), adds.end());

    for (int iter = 0; iter < config.swap_budget; ++iter) {
        CopyCounts counts;
        if (deck.chosen_champion != kInvalidId) counts.add(db.get(deck.chosen_champion));
        for (CardDefId id : deck.main_deck) counts.add(db.get(id));
        for (CardDefId id : deck.sideboard) counts.add(db.get(id));

        std::map<std::string, int> name_copies;
        for (CardDefId id : deck.main_deck)
            if (const SearchCard* c = lookup(table, id)) ++name_copies[c->name];

        const double base = evaluateObjective(deck.main_deck, table, targets).total;
        const int sleepers_now = sleeperCopies(deck.main_deck, table);

        std::set<CardDefId> removes(deck.main_deck.begin(), deck.main_deck.end());
        bool found = false;
        SearchSwap best;
        std::vector<CardDefId> trial;
        for (CardDefId add : adds) {
            const SearchCard* in = lookup(table, add);
            if (!in) continue;
            for (CardDefId rem : removes) {
                if (rem == add) continue;
                const SearchCard* out = lookup(table, rem);
                // Core staple lock: a card in >= 80% of the cluster's lists
                // keeps at least one copy.
                if (out && out->p_meta >= kCoreStaplePlayrate) {
                    auto it = name_copies.find(out->name);
                    if (it != name_copies.end() && it->second <= 1 && out->name != in->name) continue;
                }
                if (config.mode == BuildMode::Sleeper) {
                    const int after = sleepers_now - (out && out->sleeper_eligible ? 1 : 0) +
                                      (in->sleeper_eligible ? 1 : 0);
                    if (after > config.max_sleeper_copies && after > sleepers_now) continue;
                }
                if (!model.isLegalSwap(deck, counts, legend, rem, add, config.legality_date, validator))
                    continue;
                trial = deck.main_deck;
                *std::find(trial.begin(), trial.end(), rem) = add;
                const double delta = evaluateObjective(trial, table, targets).total - base;
                if (delta <= kMinDelta) continue;
                const bool better =
                    !found || delta > best.delta + kTieEps ||
                    (std::fabs(delta - best.delta) <= kTieEps &&
                     (add < best.in || (add == best.in && rem < best.out)));
                if (better) {
                    found = true;
                    best = {rem, add, delta};
                }
            }
        }
        if (!found) break;
        *std::find(deck.main_deck.begin(), deck.main_deck.end(), best.out) = best.in;
        accepted.push_back(best);
    }
    return accepted;
}

}  // namespace riftbound
