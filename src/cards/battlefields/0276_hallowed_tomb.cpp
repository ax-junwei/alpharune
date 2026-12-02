#include "cards/card.h"
#include "cards/card_registry.h"
#include "core/game_state.h"
#include "core/events.h"
#include "engine/effect_executor.h"
#include <algorithm>
#include <memory>
#include <string>
#include <vector>

namespace riftbound {
namespace {

class HallowedTomb : public BattlefieldCard {
public:
    const CardDef& def() const override { return def_; }
    // "When you hold here, you may return your Chosen Champion from your trash
    //  to your Champion Zone if it is empty."
    // CR 103.3.a.3: a player's Chosen Champion is both the specific card
    // chosen for the slot and any Champion Unit with the same name. A Main
    // Deck copy in the trash counts; PlayerState::chosen_champion is only the
    // tracked object used to read that name.
    unsigned choicesAtFinalization() const override { return kFinalizeTrigger; }
    void onTrigger(CardContext& ctx, const std::vector<GameObjectId>& /*targets*/) override {
        auto& ps = ctx.state.player(ctx.controller);
        auto candidates = [&]() -> std::vector<GameObjectId> {
            if (ps.champion_zone != kInvalidId && ctx.state.objectExists(ps.champion_zone))
                return {};   // Champion Zone not empty
            if (ps.chosen_champion == kInvalidId ||
                !ctx.state.objectExists(ps.chosen_champion))
                return {};
            const auto& chosen = ctx.state.getObject(ps.chosen_champion);
            if (chosen.name.get().empty()) return {};
            std::vector<GameObjectId> out;
            for (auto id : ps.trash) {
                if (!ctx.state.objectExists(id)) continue;
                const auto& cand = ctx.state.getObject(id);
                if (cand.isChampion() && cand.isUnit() && cand.name == chosen.name)
                    out.push_back(id);
            }
            return out;
        };
        int go = confirmOptional(ctx, "Hallowed Tomb: return your Chosen Champion to your "
                                      "Champion Zone?",
                                 [&]() { return !candidates().empty(); });
        GameObjectId champ = kInvalidId;
        if (go >= 1) {
            // A card in the trash is a target (CR 355.9.a). Always through
            // pickTarget: it is chosen at finalization, and at resolution
            // pickTarget returns that pick or a mistarget (CR 359.3.e.6).
            const auto cands = candidates();
            if (!cands.empty())
                champ = pickTarget(ctx, "Hallowed Tomb: which Chosen Champion from your trash?",
                                   cands);
        }
        if (finalizingChoices(ctx)) return;   // choices end here (CR 383.3)
        if (go < 1 || champ == kInvalidId || !ctx.state.objectExists(champ)) return;
        if (ps.champion_zone != kInvalidId && ctx.state.objectExists(ps.champion_zone))
            return;
        auto it = std::find(ps.trash.begin(), ps.trash.end(), champ);
        if (it == ps.trash.end()) return;
        ps.trash.erase(it);
        auto& obj = ctx.state.getObject(champ);
        obj.zone = ZoneType::ChampionZone;
        obj.location = std::nullopt;
        ps.champion_zone = champ;
        RIFT_TRACE(ctx.events, "HALLOWED TOMB: return Chosen Champion from trash to "
                            "empty Champion Zone");
    }
    TriggerType triggerType() const override { return TriggerType::WhenYouHoldHere; }
private:
    const CardDef def_ = [] {
        CardDef d;
        d.id = 276;
        d.def_id = R"RB(ogn-281-298)RB";
        d.name = R"RB(Hallowed Tomb)RB";
        d.set_code = R"RB(OGN)RB";
        d.set_name = R"RB(Origins)RB";
        d.public_code = R"RB(OGN-281/298)RB";
        d.collector_number = 281;
        d.artist = R"RB(Kudos Productions)RB";
        d.card_type = CardType::Battlefield;
        d.rarity = Rarity::Uncommon;
        d.ability_text = R"RB(When you hold here, you may return your Chosen Champion from your trash to your Champion Zone if it is empty.)RB";
        d.image_url = R"RB(https://cmsassets.rgpub.io/sanity/images/dsfx7636/game_data_live/2f29ea42fb3e1c8ce05d2e82f2a2fe0d45851953-1038x744.png)RB";
        return d;
    }();
};

}  // anonymous namespace

void register_card_276(CardRegistry& r) {
    r.registerCard(276, std::make_unique<HallowedTomb>());
}

} // namespace riftbound
