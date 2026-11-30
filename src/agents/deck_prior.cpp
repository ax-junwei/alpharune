#include "agents/deck_prior.h"

#include "rules/deck_validator.h"

#include <algorithm>
#include <chrono>
#include <mutex>
#include <tuple>

namespace riftbound {

namespace {

/// `champion` may be the chosen champion of a deck around `legend`.
bool legalChampion(const CardDef& champion, const CardDef& legend, int date) {
    if (champion.card_type != CardType::Unit || champion.super_type != SuperType::Champion)
        return false;
    const std::string& tag = legend.legendChampionTag();
    if (tag.empty() || !champion.hasTag(tag)) return false;
    return isLegendPoolCard(champion, legend, date);
}

std::vector<double> cdfOf(const std::vector<std::pair<CardDefId, double>>& weights) {
    std::vector<double> cdf;
    cdf.reserve(weights.size());
    double sum = 0.0;
    for (const auto& [id, w] : weights) cdf.push_back(sum += w);
    return cdf;
}

}  // namespace

int PriorDeck::copies(CardDefId card) const {
    auto it = std::lower_bound(main_counts.begin(), main_counts.end(), card,
                               [](const auto& e, CardDefId c) { return e.first < c; });
    return it != main_counts.end() && it->first == card ? it->second : 0;
}

std::shared_ptr<const DeckPriorIndex> DeckPriorIndex::build(
    const CardDB& db, const std::vector<TournamentList>& lists, int legality_date) {
    std::shared_ptr<DeckPriorIndex> index(new DeckPriorIndex());
    const int date = resolveLegalityDate(legality_date);
    index->legality_date_ = date;
    const DeckModel model(db, date);

    using Key = std::pair<CardDefId, std::vector<std::pair<CardDefId, uint8_t>>>;
    struct Acc {
        std::map<Key, PriorDeck> decks;
        std::map<CardDefId, double> copies;   // total Main Deck copies over lists
        std::vector<double> domain_counts;
        int lists = 0;
    };
    std::map<CardDefId, Acc> acc;

    for (const TournamentList& list : lists) {
        const CardDef* legend = model.def(list.legend);
        const CardDef* champion = model.def(list.champion);
        bool ok = legend && champion && legend->card_type == CardType::Legend &&
                  list.main.size() == 39 && legalChampion(*champion, *legend, date);
        if (ok) {
            for (CardDefId id : list.main) {
                const CardDef* d = model.def(id);
                if (!d || !isLegendPoolCard(*d, *legend, date)) { ok = false; break; }
            }
            for (const auto& [id, n] : list.runes) {
                const CardDef* d = model.def(id);
                if (!d || d->card_type != CardType::Rune || d->bannedOn(date) || n <= 0) {
                    ok = false;
                    break;
                }
                for (Domain dom : d->domains) {
                    if (!legend->hasDomain(dom)) { ok = false; break; }
                }
                if (!ok) break;
            }
        }
        if (!ok) { ++index->skipped_lists_; continue; }
        ++index->used_lists_;

        std::map<CardDefId, int> main;
        for (CardDefId id : list.main) ++main[id];
        std::map<CardDefId, int> runes;
        for (const auto& [id, n] : list.runes) {
            const CardDef* d = model.def(id);
            if (d && d->card_type == CardType::Rune && n > 0) runes[id] += n;
        }
        PriorDeck deck;
        deck.chosen_champion = list.champion;
        for (const auto& [id, n] : main) {
            deck.main_counts.emplace_back(id, static_cast<uint8_t>(std::min(n, 255)));
            if (model.def(id)->keywords.has(Keyword::Hidden)) deck.hidden_cards.push_back(id);
        }
        for (const auto& [id, n] : runes)
            deck.rune_counts.emplace_back(id, static_cast<uint8_t>(std::min(n, 255)));

        Acc& a = acc[list.legend];
        ++a.lists;
        for (const auto& [id, n] : main) a.copies[id] += n;
        const auto& rune_lists = model.poolFor(list.legend).runes;
        if (a.domain_counts.size() != rune_lists.size()) a.domain_counts.assign(rune_lists.size(), 0.0);
        for (const auto& [id, n] : runes) {
            for (std::size_t i = 0; i < rune_lists.size(); ++i) {
                if (std::find(rune_lists[i].begin(), rune_lists[i].end(), id) != rune_lists[i].end()) {
                    a.domain_counts[i] += n;
                    break;
                }
            }
        }
        Key key{deck.chosen_champion, deck.main_counts};
        auto [it, fresh] = a.decks.try_emplace(std::move(key), std::move(deck));
        if (!fresh && it->second.rune_counts.empty()) it->second.rune_counts = deck.rune_counts;
        it->second.base_weight += 1.0;
    }

    for (auto& [legend, a] : acc) {
        LegendPrior prior;
        prior.legend = legend;
        prior.lists = a.lists;
        for (auto& [key, deck] : a.decks) prior.decks.push_back(std::move(deck));
        const DeckModel::LegendPool& pool = model.poolFor(legend);
        const double n = static_cast<double>(std::max(1, a.lists));
        auto weightOf = [&](CardDefId id) {
            auto it = a.copies.find(id);
            return (it == a.copies.end() ? 0.0 : it->second / n) + kLaplaceEpsilon;
        };
        for (CardDefId id : pool.cards) prior.card_weights.emplace_back(id, weightOf(id));
        for (CardDefId id : pool.hidden) prior.hidden_weights.emplace_back(id, weightOf(id));
        prior.card_cdf = cdfOf(prior.card_weights);
        prior.hidden_cdf = cdfOf(prior.hidden_weights);
        prior.rune_domain_weights.assign(pool.runes.size(), kLaplaceEpsilon);
        for (std::size_t i = 0; i < pool.runes.size() && i < a.domain_counts.size(); ++i)
            prior.rune_domain_weights[i] += a.domain_counts[i] / n;
        index->legends_.emplace(legend, std::move(prior));
    }
    return index;
}

std::shared_ptr<const DeckPriorIndex> DeckPriorIndex::load(const CardDB& db,
                                                           const std::vector<std::string>& roots,
                                                           const RegionFilter& regions,
                                                           int legality_date) {
    const auto start = std::chrono::steady_clock::now();
    auto built = build(db, loadTournamentLists(db, roots, regions), legality_date);
    std::shared_ptr<DeckPriorIndex> index = std::const_pointer_cast<DeckPriorIndex>(built);
    index->load_millis_ =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    return index;
}

std::shared_ptr<const DeckPriorIndex> DeckPriorIndex::shared(const CardDB& db, int legality_date,
                                                             const std::string& region,
                                                             std::vector<std::string> roots) {
    if (legality_date == 0) legality_date = ::riftbound::legalityDate();
    const RegionFilter filter = RegionFilter::parse(region);
    if (roots.empty()) roots = discoverDeckListRoots();
    using Key = std::tuple<const CardDB*, int, std::string, std::vector<std::string>>;
    static std::mutex mutex;
    static std::map<Key, std::shared_ptr<const DeckPriorIndex>> cache;
    Key key{&db, legality_date, filter.describe(), roots};
    std::lock_guard<std::mutex> lock(mutex);
    auto it = cache.find(key);
    if (it != cache.end()) return it->second;
    auto index = load(db, roots, filter, legality_date);
    cache.emplace(std::move(key), index);
    return index;
}

const LegendPrior* DeckPriorIndex::find(CardDefId legend) const {
    auto it = legends_.find(legend);
    return it == legends_.end() || it->second.decks.empty() ? nullptr : &it->second;
}

}  // namespace riftbound
