#include "rules/deck_model.h"

#include "engine/knowledge_tracker.h"

#include <algorithm>

namespace riftbound {

bool isMainDeckType(const CardDef& d) {
    return d.card_type == CardType::Unit || d.card_type == CardType::Spell ||
           d.card_type == CardType::Gear;
}

namespace {

/// `isLegendPoolCard` without the ban check: the caller judges bans (the
/// card's own dates, or a DeckValidator with its CSV list and --wild).
bool isLegendPoolCardIgnoringBans(const CardDef& card, const CardDef& legend) {
    if (!isMainDeckType(card) || card.isTokenCard()) return false;
    for (Domain d : card.domains)
        if (!legend.hasDomain(d)) return false;
    if (card.super_type == SuperType::Signature) {
        const std::string& tag = legend.legendChampionTag();
        if (tag.empty() || !card.hasTag(tag)) return false;
    }
    return true;
}

}  // namespace

bool isLegendPoolCard(const CardDef& card, const CardDef& legend, int legality_date) {
    if (!isMainDeckType(card) || card.isTokenCard() ||
        card.bannedOn(resolveLegalityDate(legality_date)))
        return false;
    for (Domain d : card.domains)
        if (!legend.hasDomain(d)) return false;
    if (card.super_type == SuperType::Signature) {
        const std::string& tag = legend.legendChampionTag();
        if (tag.empty() || !card.hasTag(tag)) return false;
    }
    return true;
}

int CopyCounts::remaining(const CardDef& d) const {
    if (d.super_type == SuperType::Signature && signatures >= kSignatureCards) return 0;
    if (d.unlimited_copies) return -1;
    const int cap = d.keywords.has(Keyword::Unique) ? 1 : kCopiesPerName;
    auto it = by_name.find(d.name);
    return std::max(0, cap - (it == by_name.end() ? 0 : it->second));
}

void CopyCounts::add(const CardDef& d) {
    if (d.super_type == SuperType::Signature) ++signatures;
    if (!d.unlimited_copies) ++by_name[d.name];
}

DeckModel::DeckModel(const CardDB& db) : DeckModel(db, legalityDate()) {}

DeckModel::DeckModel(const CardDB& db, int legality_date)
    : db_(db), builder_(db, resolveLegalityDate(legality_date)) {
    std::vector<const CardDef*> defs;
    for (const auto& [id, d] : db.all()) defs.push_back(&d);
    std::sort(defs.begin(), defs.end(),
              [](const CardDef* a, const CardDef* b) { return a->id < b->id; });

    const int as_of = resolveLegalityDate(legality_date);
    auto fillHidden = [&](LegendPool& pool) {
        for (CardDefId id : pool.cards)
            if (db_.get(id).keywords.has(Keyword::Hidden)) pool.hidden.push_back(id);
    };
    for (const CardDef* d : defs) {
        if (!d->bannedOn(as_of) && !d->isTokenCard() && isMainDeckType(*d))
            any_.cards.push_back(d->id);
    }
    std::vector<CardDefId> all_runes;
    for (const CardDef* d : defs) {
        if (!d->bannedOn(as_of) && !d->isTokenCard() && d->card_type == CardType::Rune)
            all_runes.push_back(d->id);
    }
    if (!all_runes.empty()) any_.runes.push_back(all_runes);
    fillHidden(any_);

    for (const CardDef* d : defs) {
        if (d->card_type != CardType::Legend) continue;
        const RandomDeckBuilder::LegendCards* cards = builder_.legendCards(d->id);
        if (!cards) continue;
        LegendPool pool;
        pool.found = true;
        pool.cards = cards->main;
        pool.cards.insert(pool.cards.end(), cards->signatures.begin(), cards->signatures.end());
        std::sort(pool.cards.begin(), pool.cards.end());
        pool.runes = cards->runes;
        fillHidden(pool);
        pools_.emplace(d->id, std::move(pool));
    }
}

const CardDef* DeckModel::def(CardDefId id) const {
    auto it = db_.all().find(id);
    return it == db_.all().end() ? nullptr : &it->second;
}

const DeckModel::LegendPool& DeckModel::poolFor(CardDefId legend) const {
    auto it = pools_.find(legend);
    return it == pools_.end() ? any_ : it->second;
}

CardDefId DeckModel::legendOf(const GameState& state, PlayerId owner) {
    const auto& ps = state.player(owner);
    if (ps.legend_zone != kInvalidId && state.objectExists(ps.legend_zone))
        return state.getObject(ps.legend_zone).card_def_id;
    return kInvalidId;
}

CopyCounts DeckModel::seenCounts(const GameState& state, PlayerId owner,
                                 PlayerId observer) const {
    const knowledge::GameKnowledgeView view(state, observer);
    CopyCounts counts;
    std::vector<GameObjectId> ids;
    for (const auto& [id, obj] : state.objects)
        if (obj.owner == owner && !obj.is_token) ids.push_back(id);
    std::sort(ids.begin(), ids.end());
    for (auto id : ids) {
        const CardKnowledge k = view.about(id);
        if (!k.identity_known) continue;
        const CardDef* d = def(k.card_def_id);
        if (d && isMainDeckType(*d)) counts.add(*d);
    }
    return counts;
}

std::vector<DeckModel::PoolCard> DeckModel::unseenPool(const GameState& state, PlayerId owner,
                                                       PlayerId observer) const {
    const LegendPool& pool = poolFor(legendOf(state, owner));
    const CopyCounts seen = seenCounts(state, owner, observer);
    std::vector<PoolCard> out;
    for (CardDefId id : pool.cards) {
        const CardDef* d = def(id);
        if (!d) continue;
        const int left = seen.remaining(*d);
        if (left != 0) out.push_back({id, left});
    }
    return out;
}

bool DeckModel::isLegalSwap(const DeckSubmission& deck, const CopyCounts& counts,
                            CardDefId legend, CardDefId remove_id, CardDefId add_id,
                            int legality_date, const DeckValidator* validator) const {
    legality_date = resolveLegalityDate(legality_date);
    if (legend == kInvalidId) legend = deck.legend;
    const CardDef* legend_def = def(legend);
    const CardDef* out = def(remove_id);
    const CardDef* in = def(add_id);
    if (!legend_def || !out || !in) return false;
    if (legend_def->card_type != CardType::Legend) return false;
    if (!isMainDeckType(*out)) return false;
    if (!isLegendPoolCardIgnoringBans(*in, *legend_def)) return false;
    // Bans: the validator's (CSV list, CardDef dates, --wild) when one is
    // given, else the card's own dates.
    const bool banned = validator ? validator->isBannedOn(add_id, legality_date)
                                  : in->bannedOn(legality_date);
    if (banned) return false;

    // The card leaving must be in the Main Deck. The counts say so for a
    // card with a copy limit; a card with `unlimited_copies` is not counted
    // by name, so the Main Deck is searched for it (at most 39 ids).
    if (!out->unlimited_copies) {
        auto it = counts.by_name.find(out->name);
        if (it == counts.by_name.end() || it->second <= 0) return false;
    }
    if (std::find(deck.main_deck.begin(), deck.main_deck.end(), remove_id) == deck.main_deck.end())
        return false;
    if (remove_id == add_id) return true;

    // Neeko, Blending In (card 1084) needs exactly three chosen legends, and
    // chosen legends need a Neeko in the deck (DeckValidator::checkNeekoLegends).
    constexpr uint32_t kNeeko = 1084;
    if (add_id.raw() == kNeeko && deck.neeko_legends.size() != 3) return false;
    if (remove_id.raw() == kNeeko && !deck.neeko_legends.empty() &&
        deck.chosen_champion.raw() != kNeeko) {
        auto it = counts.by_name.find(out->name);
        const int neekos = it == counts.by_name.end() ? 0 : it->second;
        if (neekos <= 1) return false;  // the last Neeko leaves; the legends stay
    }

    // Copies of the incoming name after one copy of the outgoing card leaves.
    if (!in->unlimited_copies) {
        const int cap = in->keywords.has(Keyword::Unique) ? 1 : CopyCounts::kCopiesPerName;
        auto it = counts.by_name.find(in->name);
        int held = it == counts.by_name.end() ? 0 : it->second;
        if (!out->unlimited_copies && out->name == in->name) --held;
        if (held + 1 > cap) return false;
    }
    // Signature cards after the swap.
    const int signatures = counts.signatures -
                           (out->super_type == SuperType::Signature ? 1 : 0) +
                           (in->super_type == SuperType::Signature ? 1 : 0);
    if (signatures > CopyCounts::kSignatureCards) return false;
    return true;
}

}  // namespace riftbound
