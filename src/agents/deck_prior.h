#pragma once
/// @file deck_prior.h
/// The tournament prior of tournament-weighted determinization (Phase 3):
/// what an opponent's deck around a legend tends to hold, read once from the
/// saved tournament lists and shared, immutable, by every `WorldSampler` that
/// runs in `DeterminizerMode::Weighted` (agents/determinizer.h).
///
/// Per legend (`LegendPrior`):
///   - `decks`: the legend's lists, identical (chosen champion, Main Deck)
///     lists merged, each with its weight (1.0 per tournament list);
///   - `card_weights` / `hidden_weights`: a smoothed empirical marginal over
///     the legend's legal pool (`DeckModel::poolFor`, its [Hidden] cards):
///     mean copies per list + `kLaplaceEpsilon`;
///   - `rune_domain_weights`: how often each of the legend's rune Domains
///     (`LegendPool::runes`, one entry per Domain) appears in its lists,
///     + `kLaplaceEpsilon`.
///
/// A list is used only when it is legal for its legend on the index's
/// legality date: a champion unit with the legend's champion tag, and 39
/// Main Deck cards that are all `isLegendPoolCard` (no banned card, inside
/// the Domain Identity, Signature cards of the champion tag).
///
/// Everything is sorted by `CardDefId` (decks by champion, then Main Deck), so
/// an index is a function of its inputs and sampling from it is reproducible.

#include "core/card_db.h"
#include "rules/deck_builder.h"
#include "rules/deck_model.h"
#include "rules/region_filter.h"

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace riftbound {

/// One distinct tournament list of a legend.
struct PriorDeck {
    CardDefId chosen_champion = kInvalidId;
    /// The 39-card Main Deck (chosen champion excluded), sorted by card id.
    std::vector<std::pair<CardDefId, uint8_t>> main_counts;
    /// The rune deck as listed, sorted by card id.
    std::vector<std::pair<CardDefId, uint8_t>> rune_counts;
    /// The [Hidden] cards of `main_counts`, sorted.
    std::vector<CardDefId> hidden_cards;
    /// Tournament lists merged into this one (1.0 each).
    double base_weight = 0.0;

    /// Copies of `card` in the Main Deck (binary search).
    int copies(CardDefId card) const;
};

/// What a legend's decks hold, from the corpus.
struct LegendPrior {
    CardDefId legend = kInvalidId;
    int lists = 0;                    // tournament lists read (before merging)
    std::vector<PriorDeck> decks;     // distinct lists
    /// The legend's legal pool (`DeckModel::poolFor(legend).cards`) with
    /// weight mean_copies(c) + kLaplaceEpsilon; and its [Hidden] cards.
    std::vector<std::pair<CardDefId, double>> card_weights;
    std::vector<std::pair<CardDefId, double>> hidden_weights;
    /// Running sums of the weights above (for a binary-search draw).
    std::vector<double> card_cdf;
    std::vector<double> hidden_cdf;
    /// One weight per `DeckModel::poolFor(legend).runes` entry (a Domain).
    std::vector<double> rune_domain_weights;
};

class DeckPriorIndex {
public:
    static constexpr double kLaplaceEpsilon = 0.02;

    /// The prior over `lists` on `legality_date` (YYYYMMDD; 0 = the UTC
    /// calendar date). Lists of an unknown legend or not legal on that date
    /// are skipped (`skippedLists`). For tests on synthetic corpora too.
    static std::shared_ptr<const DeckPriorIndex> build(const CardDB& db,
                                                       const std::vector<TournamentList>& lists,
                                                       int legality_date);

    /// Reads the saved lists under `roots` (`loadTournamentLists`) kept by
    /// `regions`, then `build`.
    static std::shared_ptr<const DeckPriorIndex> load(const CardDB& db,
                                                      const std::vector<std::string>& roots,
                                                      const RegionFilter& regions,
                                                      int legality_date);

    /// The process-wide index for (db, legality_date, region spec, roots):
    /// built on first use behind a mutex, then shared read-only, so many
    /// search threads and games parse the corpus once. `legality_date` 0
    /// means `legalityDate()`; empty `roots` means `discoverDeckListRoots()`;
    /// `region` is a `RegionFilter::parse` spec ("ALL" by default; throws
    /// std::invalid_argument on a bad code).
    static std::shared_ptr<const DeckPriorIndex> shared(const CardDB& db, int legality_date = 0,
                                                        const std::string& region = "ALL",
                                                        std::vector<std::string> roots = {});

    /// The prior of `legend`, or nullptr when no legal list of it was read.
    const LegendPrior* find(CardDefId legend) const;

    int legalityDate() const { return legality_date_; }
    /// Tournament lists used / skipped (unknown legend, illegal on the date).
    int usedLists() const { return used_lists_; }
    int skippedLists() const { return skipped_lists_; }
    std::size_t legendCount() const { return legends_.size(); }
    /// Wall-clock milliseconds `load` spent reading and building (0 for `build`).
    double loadMillis() const { return load_millis_; }

private:
    DeckPriorIndex() = default;
    int legality_date_ = 0;
    int used_lists_ = 0;
    int skipped_lists_ = 0;
    double load_millis_ = 0.0;
    std::map<CardDefId, LegendPrior> legends_;
};

}  // namespace riftbound
