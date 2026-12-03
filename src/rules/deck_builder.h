#pragma once
/// @file deck_builder.h
/// A constructed deck for one legend, and a playbook for that list.
///
/// The main deck follows the unit, spell, and gear split of that legend's
/// saved lists when those lists are on disk under internal/deck-catalogue or
/// internal/tournament-data. With none, the split stays near 18 units, 18
/// spells, and 3 gear. The cards follow one plan: the legend's printed
/// ability, carried by cards those lists play. A card that does not carry it
/// is curve filler, and the playbook names that card. `DeckValidator::validate`
/// is the judge, on legality date 20261123. A card that tells a player to
/// channel is not added to fill a type count. A card the saved lists already
/// play is kept.
///
/// That is the legacy build (`BuildMode::Legacy`, the default). The ranked and
/// sleeper builds (`DeckBuildOptions`) anchor on an archetype cluster's medoid
/// list and improve it by local search; `--region` filters the saved lists
/// both read.
///
/// The playbook's played lines are `PlayByPlay` accounts of `GameEngine::runGame`.
/// Both seats play this list with `random-player:pass=0`. A section with no
/// line from a usable game says it is unread.

#include "core/card_db.h"
#include "rules/card_ranker.h"
#include "rules/deck_validator.h"
#include "rules/meta_deck_search.h"
#include "rules/region_filter.h"

#include <concepts>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace riftbound {

class CardRegistry;

/// One built list. `list` is the deck-file text `DeckValidator::loadFromDeckList` reads.
struct DeckBuild {
    DeckSubmission deck;
    std::string list;
    std::string legend_query;
    std::string printed_name;
    /// "Champion, Title" when the legend has a champion tag. May equal `legend_query`.
    std::string alias;
    /// Builder choices the validator does not make: sideboard, battlefields, Neeko.
    std::vector<std::string> notes;
    /// The date `DeckValidator` used. Radiance Standard bans begin on this day.
    int legality_date = 20261123;
    /// Main-deck counts. The chosen champion is not one of these 39.
    int units = 0;
    int spells = 0;
    int gear = 0;
    /// Median of the saved lists, before it was brought to 39 cards. Zero when
    /// no saved list was found. This is not the built list when the three
    /// medians do not already sum to 39.
    int median_units = 0;
    int median_spells = 0;
    int median_gear = 0;
    /// The 39-card split those medians were adjusted to. Equals the median when
    /// that already sums to 39. Zero when no saved list was found.
    int asked_units = 0;
    int asked_spells = 0;
    int asked_gear = 0;
    /// Saved lists the unit/spell/gear split was taken from. Empty when none
    /// were found and the split stays near 18 / 18 / 3.
    std::vector<std::string> split_sources;
    /// Cards the saved lists played that this list left out because they are
    /// banned on `legality_date`.
    std::vector<std::string> banned_left_out;
    /// The one plan, taken from the printed legend line.
    std::string plan_name;
    /// What that line does, and which kinds of cards carry it.
    std::string plan_detail;
    /// Saved-list cards that fill slots the plan's cards did not fill.
    std::vector<std::string> curve_filler_lists;
    /// Card-pool cards that fill slots the plan and the saved lists did not fill.
    std::vector<std::string> curve_filler_pool;
    /// Card-pool cards that carry the plan. Empty when every carrier is from a saved list,
    /// and when there were no saved lists the carriers are recorded here.
    std::vector<std::string> plan_from_pool;

    // ── Build mode, region filter and archetype anchor (PR 2) ──────────────
    /// "legacy", "ranked" or "sleeper".
    std::string build_mode = "legacy";
    /// `RegionFilter::describe()` of the saved-list corpus: "ALL" or codes.
    std::string region_filter = "ALL";
    /// The legend's saved lists left after the region filter.
    int region_lists = 0;
    /// Archetype clusters of those lists (0 when none; ranked / sleeper only).
    int cluster_count = 0;
    /// 0-based index of the anchoring cluster in cluster order.
    int archetype_index = 0;
    /// Lists in the anchoring cluster, its mean intra-cluster distance and
    /// its medoid (the anchor list's display path; "" when the anchor is
    /// the legacy 18 / 18 / 3 shell because no saved list was found).
    int cluster_size = 0;
    double cluster_mean_distance = 0.0;
    std::string anchor_list;
    std::vector<std::string> cluster_members;
    /// Lists the cluster playrates p_meta were read from (the cluster, or
    /// every region-filtered list when the cluster has fewer than 3).
    int playrate_lists = 0;
    /// Anchor cards replaced because they are banned or not in the legend's
    /// legal pool on `legality_date` ("Out -> In").
    std::vector<std::string> anchor_replacements;

    struct Swap {
        CardDefId out = kInvalidId;
        CardDefId in = kInvalidId;
        std::string out_name;
        std::string in_name;
        double delta_f = 0.0;
        double efficiency = 0.0;   // E of the card that came in
        double playrate = 0.0;     // p_meta of the card that came in
        bool sleeper = false;      // came in sleeper-eligible (< 15%; saved lists were read)
    };
    /// Accepted local-search swaps, in order.
    std::vector<Swap> swaps;
    /// Names of sleeper-eligible cards the search brought in (sleeper mode).
    std::vector<std::string> sleeper_picks;
    /// Copies of sleeper-eligible cards (< 15% cluster playrate) in the final
    /// Main Deck, and in the anchor D_0 (ranked / sleeper; 0 otherwise).
    int sleeper_copies = 0;
    int anchor_sleeper_copies = 0;
    /// F(D_0) and F(D) of the anchor and the final Main Deck.
    // The U/S/G targets TypeDev measured against (ranked / sleeper): the
    // cluster's adjusted 39-card split (asked_*), or the anchor's own split
    // when there is no saved list.
    int type_target_units = 0;
    int type_target_spells = 0;
    int type_target_gear = 0;
    double objective_anchor = 0.0;
    double objective_final = 0.0;
};

using DeckBuildMode = BuildMode;

/// How `buildLegendDeck` builds. The default is the legacy build, identical
/// to `buildLegendDeck(db, legend)`.
///
/// ranked / sleeper: the legend's region-filtered saved lists are clustered
/// into archetypes (rules/archetype_cluster.h); the medoid of the chosen
/// cluster is the anchor (banned / off-pool copies replaced by the best
/// legal card of the same type and energy band through `isLegalSwap`), and a
/// 1-opt local search (rules/meta_deck_search.h) makes up to `swap_budget`
/// single-copy swaps that raise F(D). With no saved list the anchor is the
/// legacy 18 / 18 / 3 shell. The final deck is judged by `validateOn`.
struct DeckBuildOptions {
    BuildMode mode = BuildMode::Legacy;
    /// Saved-list roots. Empty = `discoverDeckListRoots()` (the overload that
    /// takes `list_roots` explicitly ignores this field).
    std::vector<std::string> list_roots;
    /// Region codes (NA, EU, APAC, AU, ONLINE, UNKNOWN; any case). Empty = ALL.
    std::vector<std::string> regions;
    /// Card value weights. Unset = configs/card_value_weights.json when
    /// found, else `defaultCardValueWeights()`. Its legality_date is replaced
    /// by `legality_date`.
    std::optional<CardValueWeights> weights;
    /// Legality date of ranked / sleeper builds (0 = UTC today). Legacy
    /// builds are always judged on 20261123.
    int legality_date = CardDef::kRadianceBanListDate;
    /// 0 = the primary (largest) archetype cluster; clamped to the last.
    int archetype_index = 0;
    /// Max single-copy swaps from the anchor; 0 = the anchor as is.
    int swap_budget = 6;
    /// Sleeper mode: cap on copies of sleeper-eligible (< 15% playrate) cards.
    int max_sleeper_copies = 6;
    /// Sleeper mode: weight of Sl_norm in U(c).
    double sleeper_bonus = 0.35;
    /// ranked / sleeper: D_0 is this list (main deck, champion, battlefields,
    /// runes, sideboard) in place of the cluster medoid, unchanged, so every
    /// swap is one from it. Clusters, playrates and targets still come from
    /// the saved lists. It must be of the legend built and legal on
    /// `legality_date` (else std::invalid_argument).
    std::optional<DeckSubmission> start_deck;
    /// The start list's display name, reported as `DeckBuild::anchor_list`.
    std::string start_name;
};

/// Directories saved lists are read from: internal/deck-catalogue and
/// internal/tournament-data under `RIFTBOUND_ROOT` (when set), the working
/// directory and up to five of its parents, each listed once. The roots
/// `buildLegendDeck(db, legend)` reads; the card ranker reads playrates there.
std::vector<std::string> discoverDeckListRoots();

/// One saved constructed list, for any legend (the tournament corpus the
/// weighted determinizer's prior is built from, agents/deck_prior.h).
struct TournamentList {
    std::string display;                              // path from internal/...
    std::vector<std::string> regions = {"UNKNOWN"};   // readListRegions
    CardDefId legend = kInvalidId;
    CardDefId champion = kInvalidId;                  // the chosen champion
    std::vector<CardDefId> main;                      // 39 Main Deck cards, champion excluded
    std::vector<std::pair<CardDefId, int>> runes;     // as listed
};

/// Every saved list under `roots` (the files `buildLegendDeck` reads, each
/// once, sorted by path) that names a known legend and champion and has 39
/// resolvable Main Deck cards, kept when `regions` includes its region.
/// Legality on a date is not judged here (DeckPriorIndex::build does).
std::vector<TournamentList> loadTournamentLists(const CardDB& db,
                                                const std::vector<std::string>& roots,
                                                const RegionFilter& regions = RegionFilter());

/// The deck of `legend`. `legend` is a printed name or the "Champion, Title"
/// form deck lists use. Saved lists are read from internal/deck-catalogue and
/// internal/tournament-data under the working directory, its parents, and
/// `RIFTBOUND_ROOT` when that variable is set. Throws `std::runtime_error`
/// when that card is missing, is not a legend, or has no pool a legal deck
/// can be built from, and when the list `DeckValidator` returns is not legal
/// on 20261123.
DeckBuild buildLegendDeck(const CardDB& db, const std::string& legend);

/// Same deck, reading saved lists only under `list_roots`. An empty vector
/// means no saved lists, so the split stays near 18 units, 18 spells, and 3 gear.
DeckBuild buildLegendDeck(const CardDB& db, const std::string& legend,
                          const std::vector<std::string>& list_roots);

/// The deck of `legend` built as `options` says, reading saved lists only
/// under `list_roots` (empty = none; `options.list_roots` is ignored).
/// Throws std::invalid_argument for an invalid region code, and what the
/// legacy overloads throw.
DeckBuild buildLegendDeck(const CardDB& db, const std::string& legend,
                          const std::vector<std::string>& list_roots,
                          const DeckBuildOptions& options);

/// Same, with saved lists from `options.list_roots`, or
/// `discoverDeckListRoots()` when that is empty.
///
/// A constrained template only so that the existing
/// `buildLegendDeck(db, legend, {})` (no saved lists) still picks the
/// `list_roots` overload instead of being ambiguous with this one.
template <class Options>
    requires std::same_as<Options, DeckBuildOptions>
DeckBuild buildLegendDeck(const CardDB& db, const std::string& legend, const Options& options) {
    return buildLegendDeck(db, legend,
                           options.list_roots.empty() ? discoverDeckListRoots() : options.list_roots,
                           options);
}

/// The playbook for `built`. `games` mirror games start at `seed` (the next
/// game uses the next seed). `games` is 0 to 20. Seed 0 is rejected so a
/// printed game can be replayed. Throws `std::invalid_argument` for a bad
/// count or seed, and `std::runtime_error` when a game cannot be seated.
std::string formatLegendPlaybook(const CardDB& db, const CardRegistry& registry,
                                 const DeckBuild& built, int games, uint64_t seed);

}  // namespace riftbound
