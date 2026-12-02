#include "agents/determinizer.h"

#include "core/knowledge_view.h"
#include "engine/knowledge_tracker.h"

#include <algorithm>
#include <cmath>
#include <mutex>
#include <set>
#include <tuple>

namespace riftbound {

namespace {

using knowledge::Place;

constexpr int kRejectionTries = 64;

/// One hidden slot of a player: an object id and the kind of place it is in.
struct Slot {
    GameObjectId id;
    Place place;
};

/// Every hidden slot of `owner`, in a fixed order: hand, Main Deck (bottom to
/// top, as stored), facedown piles (battlefield order), then objects held out
/// of every zone list by a "look at" (ascending id).
std::vector<Slot> hiddenSlots(const GameState& state, PlayerId owner,
                              const std::set<GameObjectId>& listed) {
    std::vector<Slot> out;
    const auto& ps = state.player(owner);
    for (auto id : ps.hand) out.push_back({id, Place::Hand});
    for (auto id : ps.main_deck) out.push_back({id, Place::Deck});
    for (const auto& bf : state.battlefields) {
        for (auto id : bf.facedown) {
            if (state.objectExists(id) && state.getObject(id).owner == owner)
                out.push_back({id, Place::Facedown});
        }
    }
    std::vector<GameObjectId> held;
    for (const auto& [id, obj] : state.objects) {
        if (obj.owner != owner || obj.is_token) continue;
        const ZoneType z = obj.zone;
        if (z != ZoneType::MainDeck && z != ZoneType::Hand) continue;
        if (listed.count(id)) continue;
        held.push_back(id);
    }
    std::sort(held.begin(), held.end());
    for (auto id : held) out.push_back({id, Place::Held});
    return out;
}

/// Ids in a hand, a Main Deck or a facedown pile (either player).
std::set<GameObjectId> listedHidden(const GameState& state) {
    std::set<GameObjectId> out;
    for (const auto& ps : state.players) {
        out.insert(ps.hand.begin(), ps.hand.end());
        out.insert(ps.main_deck.begin(), ps.main_deck.end());
    }
    for (const auto& bf : state.battlefields) out.insert(bf.facedown.begin(), bf.facedown.end());
    return out;
}

/// A known unordered group of deck slots: (end, rank, span).
using GroupKey = std::tuple<int, int, int>;
GroupKey groupKey(const CardKnowledge& k) {
    return {static_cast<int>(k.deck_position), k.deck_rank, k.deck_rank_span};
}

}  // namespace

void becomeCard(GameObject& obj, const CardDef& def) {
    GameObject fresh;
    fresh.id = obj.id;
    fresh.owner = obj.owner;
    fresh.controller = obj.controller;
    fresh.zone = obj.zone.get();
    fresh.location = obj.location;
    fresh.is_hidden = obj.is_hidden;
    fresh.hidden_at = obj.hidden_at;
    fresh.hidden_on_turn = obj.hidden_on_turn;
    // As GameEngine::instantiateCard.
    fresh.card_def_id = def.id;
    fresh.name = def.name;
    fresh.card_type = def.card_type;
    fresh.super_type = def.super_type;
    fresh.tags = def.tags;
    fresh.domains = def.domains;
    fresh.base_might = def.might;
    fresh.current_might = def.might;
    fresh.keywords = def.keywords;
    fresh.assault_value = def.assault_value;
    fresh.shield_value = def.shield_value;
    fresh.deflect_value = def.deflect_value;
    fresh.disarm_value = def.disarm_value;
    fresh.might_bonus = def.might_bonus;
    obj = fresh;   // keeps reporting to the table it is in (tracked_field.h)
}

const char* toString(DeterminizerMode mode) {
    return mode == DeterminizerMode::Weighted ? "weighted" : "uniform";
}

/// The posterior of Step A for the last evidence it was computed for.
struct WorldSampler::PosteriorCache {
    std::mutex mutex;
    bool valid = false;
    CardDefId legend = kInvalidId;
    CardDefId champion = kInvalidId;
    std::vector<std::pair<CardDefId, int>> seen;
    std::vector<double> cdf;   // running sums of the normalised weights
};

WorldSampler::WorldSampler(const CardDB& db) : db_(db), model_(db) {}

WorldSampler::WorldSampler(const CardDB& db, std::shared_ptr<const DeckPriorIndex> prior)
    : db_(db),
      model_(prior ? DeckModel(db, prior->legalityDate()) : DeckModel(db)),
      prior_(std::move(prior)),
      posterior_(prior_ ? std::make_shared<PosteriorCache>() : nullptr) {}

namespace {

/// log C(m, k), for m >= k >= 0.
double logChoose(int m, int k) {
    double r = 0.0;
    for (int i = 0; i < k; ++i) r += std::log(static_cast<double>(m - i) / (i + 1));
    return r;
}

/// Count of `card` in a sorted (card, count) list.
int countIn(const std::vector<std::pair<CardDefId, int>>& v, CardDefId card) {
    auto it = std::lower_bound(v.begin(), v.end(), card,
                               [](const auto& e, CardDefId c) { return e.first < c; });
    return it != v.end() && it->first == card ? it->second : 0;
}

/// Running sums of the posterior over `prior.decks` given the evidence.
std::vector<double> posteriorCdf(const LegendPrior& prior, CardDefId champion,
                                 const std::vector<std::pair<CardDefId, int>>& seen) {
    std::vector<double> logw(prior.decks.size());
    double best = -INFINITY;
    for (std::size_t i = 0; i < prior.decks.size(); ++i) {
        const PriorDeck& deck = prior.decks[i];
        double lw = std::log(deck.base_weight);
        if (champion != kInvalidId && deck.chosen_champion != champion)
            lw -= WorldSampler::kChampionMismatch;
        for (const auto& [card, k] : seen) {
            const int m = deck.copies(card);
            lw += m >= k ? logChoose(m, k) : -WorldSampler::kCopyMismatch * (k - m);
        }
        logw[i] = lw;
        best = std::max(best, lw);
    }
    std::vector<double> cdf(logw.size());
    double sum = 0.0;
    for (std::size_t i = 0; i < logw.size(); ++i) cdf[i] = sum += std::exp(logw[i] - best);
    for (double& c : cdf) c /= sum;
    return cdf;
}

}  // namespace

WorldDraw WorldSampler::sample(GameState& world, PlayerId observer,
                               std::mt19937_64& rng) const {
    WorldDraw out;
    const PlayerId opp = opponent(observer);

    // Everything is read from the true position before anything is written.
    const knowledge::GameKnowledgeView view(world, observer);
    const std::set<GameObjectId> listed = listedHidden(world);
    const std::vector<Slot> own_slots = hiddenSlots(world, observer, listed);
    const std::vector<Slot> opp_slots = hiddenSlots(world, opp, listed);

    auto pick = [&](size_t n) {
        std::uniform_int_distribution<size_t> d(0, n - 1);
        return d(rng);
    };
    // Refill `ids` (in their order) with `cards`, shuffled. Sorting first makes
    // the result a function of the multiset, not of which id held what.
    auto refill = [&](const std::vector<GameObjectId>& ids, std::vector<CardDefId> cards) {
        // The Chosen Champion is one particular card. If its object is in
        // this shuffle, the pointer must follow the card to the slot that
        // receives its def (otherwise it would name whatever card refills
        // the old slot).
        struct Follow { PlayerId owner; CardDefId card; };
        std::vector<Follow> follow;
        for (PlayerId p : {observer, opp}) {
            const GameObjectId c = world.player(p).chosen_champion;
            if (c == kInvalidId || !world.objectExists(c)) continue;
            if (std::find(ids.begin(), ids.end(), c) == ids.end()) continue;
            follow.push_back({p, world.getObject(c).card_def_id});
        }
        std::sort(cards.begin(), cards.end());
        std::shuffle(cards.begin(), cards.end(), rng);
        for (size_t i = 0; i < ids.size(); ++i) {
            const CardDef* d = def(cards[i]);
            if (d) becomeCard(world.getObject(ids[i]), *d);
        }
        // The pointer follows to the FIRST slot that receives the champion's
        // def. With duplicate copies in the same shuffle (the observer's own
        // deck, or a known group) that may be a different object than the
        // one the real game tracks. That is rules-correct: per CR 103.3.a.3
        // every same-name copy counts as the Chosen Champion, and
        // WorldSampler::check accepts any object holding the def. Only the
        // def is read (the observer's own cards, or a group whose identity
        // the observer knows), so no hidden truth leaks into the choice.
        for (const Follow& f : follow) {
            for (size_t i = 0; i < ids.size(); ++i) {
                if (cards[i] == f.card) {
                    world.player(f.owner).chosen_champion = ids[i];
                    break;
                }
            }
        }
        out.shuffled += static_cast<int>(ids.size());
    };
    auto refillGroups = [&](const std::map<GroupKey, std::vector<GameObjectId>>& groups) {
        for (const auto& [key, ids] : groups) {
            std::vector<CardDefId> cards;
            for (auto id : ids) cards.push_back(world.getObject(id).card_def_id);
            refill(ids, std::move(cards));
        }
    };

    // ── The observer's own hidden cards ──
    {
        std::vector<GameObjectId> free_ids;
        std::vector<CardDefId> free_cards;
        std::map<GroupKey, std::vector<GameObjectId>> groups;
        for (const Slot& s : own_slots) {
            const CardKnowledge k = view.about(s.id);
            if (s.place == Place::Deck && k.deck_position != DeckPosition::Unknown) {
                if (k.deck_rank_span == 1) ++out.kept;
                else groups[groupKey(k)].push_back(s.id);
                continue;
            }
            // A card of theirs out of every zone list is known to them if it
            // came from their hand (a mulligan's set-aside card) or they are
            // the one looking at it; one of their deck cards that the other
            // player is looking at is not.
            const bool held_unknown = s.place == Place::Held && !k.identity_known &&
                                      world.getObject(s.id).zone.get() != ZoneType::Hand;
            if (s.place == Place::Deck || held_unknown) {
                free_ids.push_back(s.id);
                free_cards.push_back(world.getObject(s.id).card_def_id);
                continue;
            }
            ++out.kept;   // own hand, own facedown, a card held by its own look
        }
        refill(free_ids, std::move(free_cards));
        refillGroups(groups);

        // Its rune deck: the runes it knows at a slot stay (a recycled rune at
        // the bottom, testing phase T4); the others are shuffled among theirs.
        std::vector<GameObjectId> runes;
        std::vector<CardDefId> rune_cards;
        for (auto id : world.player(observer).rune_deck) {
            if (view.about(id).identity_known) { ++out.kept; continue; }
            runes.push_back(id);
            rune_cards.push_back(world.getObject(id).card_def_id);
        }
        refill(runes, std::move(rune_cards));
    }

    // ── The opponent's ──
    {
        const auto& opp_state = world.player(opp);
        CardDefId legend = kInvalidId;
        if (opp_state.legend_zone != kInvalidId && world.objectExists(opp_state.legend_zone))
            legend = world.getObject(opp_state.legend_zone).card_def_id;
        const LegendPool& pool = poolFor(legend);

        // Copy limits over every card of theirs the observer can identify.
        CopyCounts counts = model_.seenCounts(world, opp, observer);

        // Weighted mode: the legend's prior and the observer's evidence,
        // read before anything of theirs is rewritten, and only through
        // `view` (never a hidden object's true card).
        const LegendPrior* lp = prior_ ? prior_->find(legend) : nullptr;
        CardDefId seen_champion = kInvalidId;
        std::vector<std::pair<CardDefId, int>> seen_by_def, seen_runes;
        if (lp) {
            GameObjectId champ_obj = opp_state.chosen_champion;
            if (champ_obj == kInvalidId) champ_obj = opp_state.champion_zone;
            if (champ_obj != kInvalidId && world.objectExists(champ_obj)) {
                const CardKnowledge k = view.about(champ_obj);
                if (k.identity_known) seen_champion = k.card_def_id;
                else champ_obj = kInvalidId;
            }
            std::map<CardDefId, int> main_seen, rune_seen;
            std::vector<GameObjectId> ids;
            for (const auto& [id, obj] : world.objects)
                if (obj.owner == opp && !obj.is_token) ids.push_back(id);
            std::sort(ids.begin(), ids.end());
            for (auto id : ids) {
                if (id == champ_obj) continue;
                const CardKnowledge k = view.about(id);
                if (!k.identity_known) continue;
                const CardDef* d = def(k.card_def_id);
                if (!d) continue;
                if (isMainDeckType(*d)) ++main_seen[d->id];
                else if (d->card_type == CardType::Rune) ++rune_seen[d->id];
            }
            seen_by_def.assign(main_seen.begin(), main_seen.end());
            seen_runes.assign(rune_seen.begin(), rune_seen.end());
        }

        // Classify. `open` are the slots to fill; `floating` the cards known
        // by identity whose slot is not known (deck_only: known to be in the
        // Main Deck).
        struct Floating { bool deck_only; CardDefId card; GameObjectId was; };
        std::vector<Slot> open;
        std::vector<Floating> floating;
        std::map<GroupKey, std::vector<GameObjectId>> groups;
        for (const Slot& s : opp_slots) {
            const CardKnowledge k = view.about(s.id);
            if (!k.identity_known) { open.push_back(s); continue; }
            switch (s.place) {
                case Place::Held:
                    ++out.kept;
                    break;
                case Place::Hand:
                case Place::Facedown:
                    if (k.zone_confirmed) { ++out.kept; break; }
                    floating.push_back({false, k.card_def_id, s.id});
                    open.push_back(s);
                    break;
                case Place::Deck:
                    if (k.deck_position != DeckPosition::Unknown) {
                        if (k.deck_rank_span == 1) ++out.kept;
                        else groups[groupKey(k)].push_back(s.id);
                        break;
                    }
                    floating.push_back({k.zone_confirmed, k.card_def_id, s.id});
                    open.push_back(s);
                    break;
                case Place::Public:
                    break;
            }
        }
        refillGroups(groups);

        std::vector<bool> filled(open.size(), false);
        // Snapshot before any rewrite of the living player state.
        const GameObjectId opp_champ = world.player(opp).chosen_champion;

        // The observer's facts about the floating cards follow them to their
        // new slots (they still say what the observer knows of that card).
        auto& facts = world.knowledge.facts[playerIndex(observer)];
        std::vector<std::pair<GameObjectId, HiddenCardFact>> moved_facts;
        // Deck-only cards first (they have fewer places to go), then by card.
        std::stable_sort(floating.begin(), floating.end(),
                         [](const Floating& a, const Floating& b) {
                             if (a.deck_only != b.deck_only) return a.deck_only;
                             return a.card < b.card;
                         });
        std::vector<HiddenCardFact> fact_of(floating.size());
        for (size_t i = 0; i < floating.size(); ++i) {
            auto it = facts.find(floating[i].was);
            if (it != facts.end()) { fact_of[i] = it->second; facts.erase(it); }
        }
        for (size_t i = 0; i < floating.size(); ++i) {
            const Floating& f = floating[i];
            const CardDef* d = def(f.card);
            if (!d) continue;
            auto allowed = [&](size_t j) {
                if (filled[j]) return false;
                const Place p = open[j].place;
                if (f.deck_only) return p == Place::Deck;
                if (p == Place::Held) return false;
                if (p == Place::Facedown) return d->keywords.has(Keyword::Hidden);
                return true;
            };
            std::vector<size_t> choices;
            for (size_t j = 0; j < open.size(); ++j) if (allowed(j)) choices.push_back(j);
            if (choices.empty()) {
                for (size_t j = 0; j < open.size(); ++j) if (!filled[j]) choices.push_back(j);
            }
            if (choices.empty()) break;
            const size_t j = choices[pick(choices.size())];
            filled[j] = true;
            becomeCard(world.getObject(open[j].id), *d);
            HiddenCardFact moved = fact_of[i];
            moved.zone = open[j].place == Place::Hand ? ZoneType::Hand
                       : open[j].place == Place::Facedown ? ZoneType::FacedownZone
                       : ZoneType::MainDeck;
            moved_facts.emplace_back(open[j].id, moved);
            // The Chosen Champion is one particular card
            // (PlayerState::chosen_champion). Known by identity but not by
            // slot, it moves with its card: the world's champion is the
            // slot it was drawn to, as the truth's is the object that
            // holds it. (Left behind, the world's champion would be
            // whatever card refills the old slot, and an observer of that
            // world would lose the champion's identity: its Step A
            // evidence would differ from the truth's.)
            if (f.was == opp_champ) world.player(opp).chosen_champion = open[j].id;
            ++out.placed;
        }
        for (const auto& [id, f] : moved_facts) facts[id] = f;

        // Everything else from the deck model: facedown slots first (they need
        // a [Hidden] card), then the rest in slot order.
        auto draw = [&](const std::vector<CardDefId>& from) -> const CardDef* {
            const std::vector<CardDefId>& list = from.empty() ? model_.any().cards : from;
            if (list.empty()) return nullptr;
            for (int t = 0; t < kRejectionTries; ++t) {
                const CardDef* d = def(list[pick(list.size())]);
                if (d && counts.room(*d)) return d;
            }
            std::vector<CardDefId> roomy;
            for (CardDefId id : list) {
                const CardDef* d = def(id);
                if (d && counts.room(*d)) roomy.push_back(id);
            }
            return def((roomy.empty() ? list : roomy)[pick(roomy.empty() ? list.size() : roomy.size())]);
        };
        const auto& rune_lists = pool.runes.empty() ? model_.any().runes : pool.runes;
        if (lp) {
            // Weighted.
            // ── Step A: a list of the legend's, given the evidence ──
            std::vector<double> cdf;
            {
                std::lock_guard<std::mutex> lock(posterior_->mutex);
                PosteriorCache& c = *posterior_;
                if (!c.valid || c.legend != legend || c.champion != seen_champion ||
                    c.seen != seen_by_def) {
                    c.cdf = posteriorCdf(*lp, seen_champion, seen_by_def);
                    c.legend = legend;
                    c.champion = seen_champion;
                    c.seen = seen_by_def;
                    c.valid = true;
                }
                cdf = c.cdf;
            }
            std::uniform_real_distribution<double> unit(0.0, 1.0);
            const double u = unit(rng);
            std::size_t chosen = static_cast<std::size_t>(
                std::upper_bound(cdf.begin(), cdf.end(), u) - cdf.begin());
            if (chosen >= cdf.size()) chosen = cdf.size() - 1;
            const PriorDeck& list = lp->decks[chosen];
            out.prior_deck = static_cast<int>(chosen);

            // ── Step B: the list's unseen cards, then the smoothed marginal ──
            struct Residual { const CardDef* d; bool hidden; bool used; };
            std::vector<Residual> residual;
            for (const auto& [card, m] : list.main_counts) {
                if (!std::binary_search(pool.cards.begin(), pool.cards.end(), card)) continue;
                const CardDef* d = def(card);
                if (!d) continue;
                int n = std::max(0, static_cast<int>(m) - countIn(seen_by_def, card));
                const int left = counts.remaining(*d);
                if (left >= 0) n = std::min(n, left);
                const bool hidden = d->keywords.has(Keyword::Hidden);
                for (int i = 0; i < n; ++i) residual.push_back({d, hidden, false});
            }
            std::shuffle(residual.begin(), residual.end(), rng);
            // The next unused residual card with room (only [Hidden] ones when
            // `hidden_only`); a card without room never gets it back.
            auto popResidual = [&](bool hidden_only) -> const CardDef* {
                for (Residual& r : residual) {
                    if (r.used || (hidden_only && !r.hidden)) continue;
                    if (!counts.room(*r.d)) { r.used = true; continue; }
                    r.used = true;
                    return r.d;
                }
                return nullptr;
            };
            auto residualLeft = [&]() {
                for (const Residual& r : residual)
                    if (!r.used) return true;
                return false;
            };
            auto drawMarginal = [&](const std::vector<std::pair<CardDefId, double>>& w,
                                    const std::vector<double>& wcdf) -> const CardDef* {
                if (w.empty() || wcdf.empty() || wcdf.back() <= 0.0) return nullptr;
                std::uniform_real_distribution<double> x(0.0, wcdf.back());
                for (int t = 0; t < kRejectionTries; ++t) {
                    std::size_t i = static_cast<std::size_t>(
                        std::upper_bound(wcdf.begin(), wcdf.end(), x(rng)) - wcdf.begin());
                    if (i >= w.size()) i = w.size() - 1;
                    const CardDef* d = def(w[i].first);
                    if (d && counts.room(*d)) return d;
                }
                double total = 0.0;
                for (const auto& [id, wt] : w) {
                    const CardDef* d = def(id);
                    if (d && counts.room(*d)) total += wt;
                }
                if (total <= 0.0) return nullptr;
                double r = std::uniform_real_distribution<double>(0.0, total)(rng);
                const CardDef* last = nullptr;
                for (const auto& [id, wt] : w) {
                    const CardDef* d = def(id);
                    if (!d || !counts.room(*d)) continue;
                    last = d;
                    if ((r -= wt) < 0.0) return d;
                }
                return last;
            };
            for (int pass = 0; pass < 2; ++pass) {
                for (size_t j = 0; j < open.size(); ++j) {
                    if (filled[j]) continue;
                    const bool facedown = open[j].place == Place::Facedown;
                    if ((pass == 0) != facedown) continue;
                    const CardDef* d = nullptr;
                    if (facedown) {
                        d = popResidual(true);
                        if (d) ++out.from_list;
                        else d = drawMarginal(lp->hidden_weights, lp->hidden_cdf);
                        if (!d) d = draw(pool.hidden);
                    } else {
                        if (residualLeft() && unit(rng) >= kTechTail) {
                            d = popResidual(false);
                            if (d) ++out.from_list;
                        }
                        if (!d) d = drawMarginal(lp->card_weights, lp->card_cdf);
                        if (!d) d = draw(pool.cards);
                    }
                    if (!d) continue;
                    counts.add(*d);
                    becomeCard(world.getObject(open[j].id), *d);
                    filled[j] = true;
                    ++out.drawn;
                }
            }

            // Their rune deck: the list's runes they have not shown, then a
            // Domain by the legend's frequencies, then the uniform draw.
            std::vector<CardDefId> legal_runes;
            for (const auto& l : rune_lists) legal_runes.insert(legal_runes.end(), l.begin(), l.end());
            std::sort(legal_runes.begin(), legal_runes.end());
            std::vector<CardDefId> rune_residual;
            for (const auto& [card, m] : list.rune_counts) {
                if (!std::binary_search(legal_runes.begin(), legal_runes.end(), card)) continue;
                const int n = std::max(0, static_cast<int>(m) - countIn(seen_runes, card));
                for (int i = 0; i < n; ++i) rune_residual.push_back(card);
            }
            std::shuffle(rune_residual.begin(), rune_residual.end(), rng);
            std::size_t next_rune = 0;
            const bool domain_prior = !pool.runes.empty() &&
                                      lp->rune_domain_weights.size() == pool.runes.size();
            // Running sums of the legend's Domain frequencies (zero and
            // non-finite weights count 0, so they are never drawn).
            std::vector<double> rune_domain_cdf;
            double rune_domain_total = 0.0;
            if (domain_prior) {
                rune_domain_cdf.reserve(lp->rune_domain_weights.size());
                for (double w : lp->rune_domain_weights) {
                    if (std::isfinite(w) && w > 0.0) rune_domain_total += w;
                    rune_domain_cdf.push_back(rune_domain_total);
                }
            }
            for (auto id : opp_state.rune_deck) {
                if (view.about(id).identity_known) { ++out.kept; continue; }   // known (T4)
                const CardDef* d = nullptr;
                if (next_rune < rune_residual.size()) d = def(rune_residual[next_rune++]);
                if (!d && domain_prior && rune_domain_total > 0.0) {
                    // An explicit CDF and upper_bound, like the main and hidden
                    // marginals (std::discrete_distribution's draw is not
                    // specified, so it differs between standard libraries).
                    const double x =
                        std::uniform_real_distribution<double>(0.0, rune_domain_total)(rng);
                    std::size_t k = static_cast<std::size_t>(
                        std::upper_bound(rune_domain_cdf.begin(), rune_domain_cdf.end(), x) -
                        rune_domain_cdf.begin());
                    if (k >= rune_domain_cdf.size()) k = rune_domain_cdf.size() - 1;
                    const auto& l = pool.runes[k];
                    if (!l.empty()) d = def(l[pick(l.size())]);
                }
                if (!d && !rune_lists.empty()) {
                    const auto& l = rune_lists[pick(rune_lists.size())];
                    if (!l.empty()) d = def(l[pick(l.size())]);
                }
                if (!d) continue;
                becomeCard(world.getObject(id), *d);
                ++out.runes_drawn;
            }
        } else {
            // Uniform: the deck model alone (also a legend with no list).
            for (int pass = 0; pass < 2; ++pass) {
                for (size_t j = 0; j < open.size(); ++j) {
                    if (filled[j]) continue;
                    const bool facedown = open[j].place == Place::Facedown;
                    if ((pass == 0) != facedown) continue;
                    const CardDef* d = draw(facedown ? pool.hidden : pool.cards);
                    if (!d) continue;
                    counts.add(*d);
                    becomeCard(world.getObject(open[j].id), *d);
                    filled[j] = true;
                    ++out.drawn;
                }
            }

            // Their rune deck: a Domain of the legend's, then a printing.
            if (!rune_lists.empty()) {
                for (auto id : opp_state.rune_deck) {
                    if (view.about(id).identity_known) { ++out.kept; continue; }   // known (T4)
                    const auto& list = rune_lists[pick(rune_lists.size())];
                    const CardDef* d = def(list[pick(list.size())]);
                    if (!d) continue;
                    becomeCard(world.getObject(id), *d);
                    ++out.runes_drawn;
                }
            }
        }

        // Their unchosen battlefields are not known (nothing reads the pool
        // once both are chosen; search does not run before that). What they
        // were shown privately is not known either.
        world.player(opp).battlefield_pool.clear();
        world.player(opp).observed_cards.clear();
    }
    return out;
}

std::vector<std::string> WorldSampler::check(const GameState& truth, const GameState& world,
                                             PlayerId observer) const {
    std::vector<std::string> out;
    auto say = [&](const std::string& s) { out.push_back(s); };
    const PlayerId opp = opponent(observer);
    const knowledge::GameKnowledgeView view(truth, observer);
    auto defName = [&](CardDefId id) {
        const CardDef* d = def(id);
        return d ? d->name : std::string("#") + toString(id);
    };

    // Same objects, same places.
    std::vector<GameObjectId> ids;
    for (const auto& [id, obj] : truth.objects) ids.push_back(id);
    std::sort(ids.begin(), ids.end());
    if (world.objects.size() != truth.objects.size()) say("object count differs");
    for (auto id : ids) {
        if (!world.objectExists(id)) { say("object " + toString(id) + " missing"); continue; }
        const GameObject& a = truth.getObject(id);
        const GameObject& b = world.getObject(id);
        if (a.zone.get() != b.zone.get() || a.location.get() != b.location.get() ||
            a.owner != b.owner || a.controller != b.controller || a.is_hidden != b.is_hidden)
            say("object " + toString(id) + " moved or changed hands");
    }
    for (int p = 0; p < 2; ++p) {
        const auto& a = truth.players[p];
        const auto& b = world.players[p];
        if (a.hand != b.hand || a.main_deck != b.main_deck || a.rune_deck != b.rune_deck ||
            a.trash != b.trash || a.banishment != b.banishment)
            say("a zone list of player " + std::to_string(p + 1) + " differs");
    }
    for (size_t i = 0; i < truth.battlefields.size() && i < world.battlefields.size(); ++i)
        if (truth.battlefields[i].facedown != world.battlefields[i].facedown)
            say("a facedown pile differs");

    // What the observer knows is unchanged.
    const std::set<GameObjectId> listed = listedHidden(truth);
    std::set<GameObjectId> hidden_ids;
    for (PlayerId p : {PlayerId::Player1, PlayerId::Player2})
        for (const Slot& s : hiddenSlots(truth, p, listed)) hidden_ids.insert(s.id);
    for (const auto& ps : truth.players)
        hidden_ids.insert(ps.rune_deck.begin(), ps.rune_deck.end());
    for (auto id : ids) {
        if (!world.objectExists(id)) continue;
        const CardDefId was = truth.getObject(id).card_def_id;
        const CardDefId now = world.getObject(id).card_def_id;
        if (!hidden_ids.count(id)) {
            if (was != now) say("public card " + toString(id) + " (" + defName(was) + ") changed");
            continue;
        }
        const CardKnowledge k = view.about(id);
        const GameObject& obj = truth.getObject(id);
        const ZoneType z = obj.zone;
        const bool exact =
            k.identity_known && k.zone_confirmed &&
            (z != ZoneType::MainDeck || !listed.count(id) ||
             (k.deck_position != DeckPosition::Unknown && k.deck_rank_span == 1));
        const bool own_visible = obj.owner == observer &&
                                 (z == ZoneType::Hand || z == ZoneType::FacedownZone);
        if ((exact || own_visible) && was != now)
            say("known card " + toString(id) + " (" + defName(was) + ") changed to " +
                defName(now));
    }

    // Multisets the observer knows.
    auto multiset = [&](const GameState& s, const std::vector<GameObjectId>& v) {
        std::vector<CardDefId> m;
        for (auto id : v) m.push_back(s.getObject(id).card_def_id);
        std::sort(m.begin(), m.end());
        return m;
    };
    {
        const auto& ps = truth.player(observer);
        std::vector<GameObjectId> deck = ps.main_deck;
        for (const Slot& s : hiddenSlots(truth, observer, listed))
            if (s.place == Place::Held && !view.about(s.id).identity_known &&
                truth.getObject(s.id).zone.get() != ZoneType::Hand)
                deck.push_back(s.id);
        if (multiset(truth, deck) != multiset(world, deck))
            say("the observer's Main Deck holds other cards");
        if (multiset(truth, ps.rune_deck) != multiset(world, ps.rune_deck))
            say("the observer's rune deck holds other cards");
    }
    for (PlayerId p : {PlayerId::Player1, PlayerId::Player2}) {
        std::map<GroupKey, std::vector<GameObjectId>> groups;
        std::vector<CardDefId> known, present;
        for (const Slot& s : hiddenSlots(truth, p, listed)) {
            const CardKnowledge k = view.about(s.id);
            present.push_back(world.getObject(s.id).card_def_id);
            if (s.place == Place::Deck && k.deck_position != DeckPosition::Unknown &&
                k.deck_rank_span > 1)
                groups[groupKey(k)].push_back(s.id);
            if (p != observer && k.identity_known) known.push_back(k.card_def_id);
        }
        for (const auto& [key, g] : groups)
            if (multiset(truth, g) != multiset(world, g))
                say(std::string("a known group of player ") + toString(p) + "'s deck holds other cards");
        std::sort(known.begin(), known.end());
        std::sort(present.begin(), present.end());
        if (!std::includes(present.begin(), present.end(), known.begin(), known.end()))
            say(std::string("a card of player ") + toString(p) +
                " the observer knows by identity is missing from their hidden cards");
    }

    // The opponent's drawn cards: legal under the deck model.
    {
        const auto& ops = world.player(opp);
        CardDefId legend = kInvalidId;
        if (ops.legend_zone != kInvalidId && world.objectExists(ops.legend_zone))
            legend = world.getObject(ops.legend_zone).card_def_id;
        const LegendPool& pool = poolFor(legend);
        std::set<CardDefId> legal(pool.cards.begin(), pool.cards.end());
        for (const auto& list : pool.runes) legal.insert(list.begin(), list.end());
        // A drawn card is one whose identity the world changed and the
        // observer did not know: counted after every card that stayed.
        CopyCounts counts;
        std::vector<const CardDef*> drawn;
        for (auto id : ids) {
            const GameObject& b = world.getObject(id);
            if (b.owner != opp || b.is_token) continue;
            const CardDef* d = def(b.card_def_id);
            if (!d) continue;
            const bool changed = truth.getObject(id).card_def_id != b.card_def_id;
            if (changed && !legal.count(d->id))
                say("drawn card " + d->name + " is outside the opponent's legal pool");
            if (changed && b.zone.get() == ZoneType::FacedownZone &&
                !d->keywords.has(Keyword::Hidden))
                say("drawn facedown card " + d->name + " has no [Hidden]");
            if (!isMainDeckType(*d)) continue;
            if (changed) drawn.push_back(d);
            else counts.add(*d);
        }
        for (const CardDef* d : drawn) {
            if (!counts.room(*d)) say("drawn card " + d->name + " breaks a copy limit");
            counts.add(*d);
        }
    }

    // The Chosen Champion: a champion the observer knows by identity is
    // still that card in the world (it may sit in another slot, carried
    // with it). The observer's own champion is always checked: they chose
    // it, even when it has been shuffled into their deck.
    auto checkChampion = [&](PlayerId p, const char* who) {
        const GameObjectId tc = truth.player(p).chosen_champion;
        if (tc == kInvalidId || !truth.objectExists(tc)) return;
        // An opponent champion the observer does not know by identity is
        // redrawn like any hidden card: the world's pointer names whatever
        // card its slot received, a random card, and it is deliberately not
        // checked. Following the real champion there would leak it.
        if (p == opp && !view.about(tc).identity_known) return;
        const CardDefId want = truth.getObject(tc).card_def_id;
        const GameObjectId wc = world.player(p).chosen_champion;
        if (wc == kInvalidId || !world.objectExists(wc) ||
            world.getObject(wc).card_def_id != want)
            say(std::string(who) + " Chosen Champion is another card");
    };
    checkChampion(opp, "the opponent's");
    checkChampion(observer, "the observer's");

    for (const auto& line : knowledge::check(world)) say("knowledge: " + line);
    return out;
}

}  // namespace riftbound
