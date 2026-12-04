/// Behavioral tests for the Radiance review fixes. Each one failed on the
/// implementation the reviews described and passes once that defect is gone.

#include "tests/cards/card_test_fixture.h"

#include <functional>
#include <gtest/gtest.h>

namespace riftbound::test {
namespace test_radiance_review {

constexpr CardDefId kShipyardSkulker = 175;  // 3 [M], no text

class RadianceReview : public CardTestFixture {
protected:
    GameObjectId place(PlayerId owner, CardDefId def_id, int at_bf) {
        auto id = state.createObject();
        auto& obj = state.getObject(id);
        obj.owner = owner;
        obj.controller = owner;
        obj.card_def_id = def_id;
        const auto& def = card_db.get(def_id);
        obj.name = def.name;
        obj.card_type = def.card_type;
        obj.super_type = def.super_type;
        obj.keywords = def.keywords;
        obj.domains = def.domains;
        obj.tags = def.tags;
        copyPrintedStats(obj, def);
        if (at_bf >= 0) {
            obj.zone = ZoneType::BattlefieldZone;
            obj.location = BattlefieldLocation{BattlefieldId::fromRaw(at_bf)};
        } else {
            obj.zone = ZoneType::Base;
            obj.location = BaseLocation{owner};
        }
        return id;
    }

    void toBanishment(PlayerId owner, GameObjectId card) {
        auto& hand = state.player(owner).hand;
        hand.erase(std::remove(hand.begin(), hand.end(), card), hand.end());
        state.getObject(card).zone = ZoneType::Banishment;
        state.getObject(card).location.reset();
        state.player(owner).banishment.push_back(card);
    }

    void toTrash(PlayerId owner, GameObjectId card) {
        auto& hand = state.player(owner).hand;
        hand.erase(std::remove(hand.begin(), hand.end(), card), hand.end());
        state.getObject(card).zone = ZoneType::Trash;
        state.getObject(card).location.reset();
        state.player(owner).trash.push_back(card);
    }
};

TEST_F(RadianceReview, ShowOffDoesNotStealTheSpellTarget) {
    auto friendly = addUnit(P1, kInvalidId, 5, -1);
    state.getObject(friendly).base_might = 5;
    state.getObject(friendly).current_might = 5;
    auto enemy = addUnit(P2, kInvalidId, 5, 0);
    auto spell = addToHand(P1, 1104);
    EnginePathAgent agent(EnginePathAgent::choosing(enemy, EnginePathAgent::May::Yes));
    playThroughEngine(spell, &agent);
    EXPECT_EQ(state.getObject(enemy).zone, ZoneType::Trash);
    EXPECT_TRUE(state.getObject(friendly).location.has_value());
    EXPECT_EQ(state.getObject(friendly).damage_marked, 0);
}

TEST_F(RadianceReview, BattlePreparationsReadiesTheRunesYouChoose) {
    auto gear = place(P1, 967, -1);
    auto unit = addUnit(P1, kInvalidId, 2, -1);
    auto r0 = addRune(P1, Domain::Fury, true);
    auto r1 = addRune(P1, Domain::Fury, true);
    auto r2 = addRune(P1, Domain::Fury, true);
    auto spell = addToHand(P1, 1093);
    EnginePathAgent agent(EnginePathAgent::script({
        1, static_cast<int>(gear.raw()), static_cast<int>(unit.raw()),
        static_cast<int>(r2.raw()), 0, EnginePathAgent::kRest}));
    playThroughEngine(spell, &agent);
    EXPECT_TRUE(state.getObject(r0).is_exhausted);
    EXPECT_TRUE(state.getObject(r1).is_exhausted);
    EXPECT_FALSE(state.getObject(r2).is_exhausted);
    EXPECT_EQ(state.getObject(unit).current_might, state.getObject(unit).base_might + 2);
}

TEST_F(RadianceReview, DeployHoldAndConquerSeeGear) {
    state.battlefields[0].controller = P1;
    auto holder = addUnit(P1, kInvalidId, 3, 0);
    auto good = place(P1, 1035, 0);
    auto enemy_deploy = place(P2, 967, 0);
    auto jarvan = place(P1, 1025, 0);
    auto traveler = place(P2, 1009, 0);
    withEngine([&](GameEngine& e) {
        e.testHook_scoreHold(P1, BattlefieldId::fromRaw(0));
        e.testHook_runChain();
    });
    EXPECT_EQ(state.getObject(good).zone, ZoneType::Hand);
    EXPECT_EQ(state.getObject(enemy_deploy).zone, ZoneType::Trash);
    EXPECT_TRUE(state.getObject(jarvan).location.has_value());
    EXPECT_TRUE(state.getObject(traveler).location.has_value());
    EXPECT_TRUE(state.getObject(holder).location.has_value());

    auto armory = place(P1, 1010, 1);
    auto buffed = addUnit(P1, kInvalidId, 2, 1);
    withEngine([&](GameEngine& e) {
        e.testHook_scoreConquer(P1, BattlefieldId::fromRaw(1), P2);
        e.testHook_runChain();
    });
    int buffs = 0;
    for (auto& [id, obj] : state.objects)
        if (obj.isUnit() && obj.controller == P1) buffs += obj.buff_count;
    EXPECT_GE(buffs, 1);
    (void)armory;
    (void)buffed;
}

TEST_F(RadianceReview, ScorchedEarthFinishes) {
    addUnit(P1, kInvalidId, 3, 0);
    addUnit(P2, kInvalidId, 3, 0);
    auto spell = addToHand(P1, 1086);
    EnginePathAgent agent(EnginePathAgent::script({EnginePathAgent::kRest}));
    EXPECT_NO_THROW(playThroughEngine(spell, &agent));
    int dead = 0;
    for (auto& [id, obj] : state.objects)
        if (obj.isUnit() && obj.zone == ZoneType::Trash) ++dead;
    EXPECT_EQ(dead, 1);
}

TEST_F(RadianceReview, BanishedSpellNeedsALegalTarget) {
    auto spell = addToHand(P1, 457);
    toBanishment(P1, spell);
    state.getObject(spell).card_counters["__playable_through_turn"] = state.turn.turn_number;
    state.player(P1).rune_pool.energy = 10;
    state.player(P1).rune_pool.universal_power = 10;
    withEngine([&](GameEngine& e) {
        for (const auto& intent : e.testHook_mainPhaseActions(P1))
            EXPECT_NE(intent.card, spell);
    });
}

TEST_F(RadianceReview, DeployGearFromTrashIsNotPlayedToBase) {
    auto gear = addToHand(P1, 967);
    toTrash(P1, gear);
    state.player(P1).may_play_from_trash = true;
    state.player(P1).rune_pool.energy = 10;
    state.player(P1).rune_pool.universal_power = 10;
    bool battlefield = false;
    bool base = false;
    withEngine([&](GameEngine& e) {
        for (const auto& intent : e.testHook_mainPhaseActions(P1)) {
            if (intent.card != gear || intent.type != IntentType::PlayCard) continue;
            if (!intent.play_location.has_value()) continue;
            if (std::holds_alternative<BaseLocation>(*intent.play_location)) base = true;
            if (std::holds_alternative<BattlefieldLocation>(*intent.play_location)) battlefield = true;
        }
    });
    EXPECT_TRUE(battlefield);
    EXPECT_FALSE(base);
}

TEST_F(RadianceReview, PrintedKeywordsMatchTheCard) {
    EXPECT_FALSE(card_db.get(1025).keywords.has(Keyword::Deploy));
    EXPECT_FALSE(card_db.get(1009).keywords.has(Keyword::Deploy));
    EXPECT_FALSE(card_db.get(1029).keywords.has(Keyword::Temporary));
    EXPECT_FALSE(card_db.get(1047).keywords.has(Keyword::Deflect));
    EXPECT_FALSE(card_db.get(1085).keywords.has(Keyword::Assault));
    EXPECT_FALSE(card_db.get(1090).keywords.has(Keyword::Shield));
    EXPECT_FALSE(card_db.get(1094).keywords.has(Keyword::Deploy));
    EXPECT_FALSE(card_db.get(1110).keywords.has(Keyword::Ganking));
    EXPECT_TRUE(card_db.get(1110).keywords.has(Keyword::Hidden));
    EXPECT_FALSE(card_db.get(1072).keywords.has(Keyword::Deploy));
    EXPECT_FALSE(card_db.get(1078).keywords.has(Keyword::Tank));
    EXPECT_FALSE(card_db.get(1079).keywords.has(Keyword::Accelerate));
    EXPECT_FALSE(card_db.get(967).keywords.has(Keyword::Deathknell));
    EXPECT_TRUE(card_db.get(967).keywords.has(Keyword::Deploy));
    EXPECT_NE(std::find(card_db.get(1123).tags.begin(), card_db.get(1123).tags.end(), "Bomb"),
              card_db.get(1123).tags.end());
    EXPECT_EQ(card_db.get(1114).ability_text.find("disa"), std::string::npos);
    const Card* empyrean = card_registry.get(998);
    ASSERT_NE(empyrean, nullptr);
    GameObject rune;
    rune.card_type = CardType::Rune;
    rune.card_def_id = 1;
    EXPECT_FALSE(empyrean->matchesShowOff(state, rune));
    GameObject token;
    token.is_token = true;
    token.card_type = CardType::Unit;
    token.card_def_id = 1;
    EXPECT_FALSE(empyrean->matchesShowOff(state, token));
    GameObject legend;
    legend.zone = ZoneType::LegendZone;
    legend.card_type = CardType::Legend;
    legend.card_def_id = 1065;
    EXPECT_FALSE(empyrean->matchesShowOff(state, legend));
}

TEST_F(RadianceReview, MomentaryCompanionIsTemporaryOnlyOnTheOpponentsTurn) {
    auto unit = addToHand(P1, 1029);
    playThroughEngine(unit, nullptr, LocationId{BaseLocation{P1}});
    ASSERT_TRUE(state.objectExists(unit));
    EXPECT_FALSE(state.getObject(unit).keywords.has(Keyword::Temporary));
    state.turn.turn_player = P2;
    fireTriggerThroughEngine(unit, TriggerType::WhenYouPlayMe);
    EXPECT_TRUE(state.getObject(unit).keywords.has(Keyword::Temporary));
}

TEST_F(RadianceReview, SirensSongOnlyAnEnemyThatMoved) {
    auto enemy = addUnit(P2, kInvalidId, 2, 0);
    const Card* song = card_registry.get(1107);
    ASSERT_NE(song, nullptr);
    EXPECT_FALSE(song->hasLegalTargets(state, P1));
    state.getObject(enemy).moves_this_turn = 1;
    EXPECT_TRUE(song->hasLegalTargets(state, P1));
}

TEST_F(RadianceReview, NeekoAddsAReadyLegendThatLeavesWithHer) {
    auto champion = state.createObject();
    auto& legend = state.getObject(champion);
    legend.card_def_id = 1072;
    legend.name = card_db.get(1072).name;
    legend.card_type = CardType::Legend;
    legend.owner = P1;
    legend.controller = P1;
    legend.zone = ZoneType::LegendZone;
    state.player(P1).legend_zone = champion;
    state.player(P1).neeko_legends = {1065};
    auto neeko = addToHand(P1, 1084);
    EnginePathAgent agent(EnginePathAgent::script({EnginePathAgent::kRest}));
    playThroughEngine(neeko, &agent, LocationId{BaseLocation{P1}});
    GameObjectId added = kInvalidId;
    for (auto& [id, obj] : state.objects) {
        if (obj.zone == ZoneType::LegendZone && obj.card_def_id.raw() == 1065) added = id;
    }
    ASSERT_NE(added, kInvalidId);
    EXPECT_NE(added, state.player(P1).legend_zone);
    EXPECT_FALSE(state.getObject(added).is_token);
    EXPECT_FALSE(state.getObject(added).is_exhausted);
    withEngine([&](GameEngine& e) {
        e.testHook_executor().killObject(neeko);
    });
    EXPECT_FALSE(state.objectExists(added));
}

TEST_F(RadianceReview, BlackMarketEachPlayerOnceOnTheirTurn) {
    auto market = state.createObject();
    auto& obj = state.getObject(market);
    obj.card_def_id = 1075;
    obj.name = card_db.get(1075).name;
    obj.card_type = CardType::Battlefield;
    obj.owner = P1;
    obj.controller = P1;
    obj.zone = ZoneType::BattlefieldZone;
    state.battlefields[0].card_object_id = market;
    state.player(P2).rune_pool.universal_power = 2;
    auto offered = [&](PlayerId who) {
        bool yes = false;
        withEngine([&](GameEngine& e) {
            for (const auto& intent : e.testHook_mainPhaseActions(who))
                if (intent.type == IntentType::ActivateAbility && intent.ability_source == market)
                    yes = true;
        }, nullptr, nullptr, who);
        return yes;
    };
    EXPECT_TRUE(offered(P2));
    state.getObject(market).card_counters["__ability_used_turn_0"] = state.turn.turn_number + 1;
    EXPECT_FALSE(offered(P2));
}

TEST_F(RadianceReview, BlackMarketActivationDrawsOnce) {
    auto market = state.createObject();
    auto& obj = state.getObject(market);
    obj.card_def_id = 1075;
    obj.name = card_db.get(1075).name;
    obj.card_type = CardType::Battlefield;
    obj.owner = P1;
    obj.controller = P1;
    obj.zone = ZoneType::BattlefieldZone;
    state.battlefields[0].card_object_id = market;
    state.player(P1).rune_pool.universal_power = 4;
    addToDeck(P1, 956);
    addToDeck(P1, 956);
    Intent act;
    act.type = IntentType::ActivateAbility;
    act.player = P1;
    act.ability_source = market;
    act.ability_index = 0;
    withEngine([&](GameEngine& e) { e.testHook_executeIntent(act); }, nullptr, nullptr, P1);
    EXPECT_EQ(state.player(P1).hand.size(), 1u);
    EXPECT_EQ(state.getObject(market).card_counters["__ability_used_turn_0"],
              state.turn.turn_number + 1);
    bool again = false;
    withEngine([&](GameEngine& e) {
        for (const auto& intent : e.testHook_mainPhaseActions(P1))
            if (intent.type == IntentType::ActivateAbility && intent.ability_source == market)
                again = true;
    }, nullptr, nullptr, P1);
    EXPECT_FALSE(again);
}

TEST_F(RadianceReview, ChronobreakPaysAnyPowerAndTheControllerChooses) {
    state.player(P1).rune_pool.universal_power = 1;
    auto low = addUnit(P1, kInvalidId, 2, -1);
    auto high = addUnit(P1, kInvalidId, 2, -1);
    state.getObject(low).damage_marked = 1;
    state.getObject(high).damage_marked = 1;
    auto spell = addToHand(P1, 1117);
    EnginePathAgent agent(EnginePathAgent::script({
        1, static_cast<int>(high.raw()), 0, 1, EnginePathAgent::kRest}));
    playThroughEngine(spell, &agent);
    EXPECT_EQ(state.getObject(low).damage_marked, 1);
    EXPECT_EQ(state.getObject(high).damage_marked, 0);
}

TEST_F(RadianceReview, EncoreModesAreIndependent) {
    auto victim = addUnit(P2, kInvalidId, 5, 0);
    auto spell = addToHand(P1, 1121);
    EnginePathAgent agent(EnginePathAgent::script({
        1, 0, static_cast<int>(victim.raw()), EnginePathAgent::kRest}));
    playThroughEngine(spell, &agent);
    EXPECT_EQ(state.getObject(victim).damage_marked, 2);
    int recruits = 0;
    for (auto& [id, obj] : state.objects)
        if (obj.isUnit() && obj.is_token && obj.name.get() == "Recruit") ++recruits;
    EXPECT_EQ(recruits, 2);
}

TEST_F(RadianceReview, EquipCostsAreWhatTheCardPrints) {
    const Card* ntofo = card_registry.get(1008);
    const Card* shield = card_registry.get(1050);
    const Card* blade = card_registry.get(1069);
    ASSERT_NE(ntofo, nullptr);
    ASSERT_NE(shield, nullptr);
    ASSERT_NE(blade, nullptr);
    EXPECT_TRUE(ntofo->hasEquipAbility());
    EXPECT_TRUE(shield->hasEquipAbility());
    EXPECT_TRUE(blade->hasEquipAbility());
    auto gear = place(P1, 1008, -1);
    auto unit = addUnit(P1, kInvalidId, 2, -1);
    auto cost = ntofo->equipCost(state, P1, gear, unit);
    EXPECT_TRUE(cost.valid);
    EXPECT_EQ(cost.energy, 1);
    EXPECT_EQ(cost.power, 0);
    cost = shield->equipCost(state, P1, gear, unit);
    EXPECT_EQ(cost.energy, 1);
    EXPECT_EQ(cost.power, 0);
    EXPECT_TRUE(blade->canPayEquipExtraCost(state, P1, gear, unit));
}

// A priority window comes before a choice that is made as an item resolves.
// The callback runs on the engine's state (the fixture's copy).
class ResponseThenChoose : public AgentInterface {
public:
    std::function<void(GameState&)> during_priority;
    bool choice_before_response = false;
    bool responded = false;
    Intent selectAction(const GameState& state, const std::vector<Intent>& legal) override {
        if (legal.empty()) return Intent{};
        const bool choice = std::all_of(legal.begin(), legal.end(),
            [](const Intent& i) { return i.type == IntentType::MakeChoice; });
        if (!choice) {
            if (!responded && during_priority) {
                during_priority(const_cast<GameState&>(state));
                responded = true;
            }
            for (const auto& i : legal)
                if (i.type == IntentType::PassPriority || i.type == IntentType::PassFocus) return i;
            return legal.front();
        }
        if (!responded) choice_before_response = true;
        if (pick) return pick(legal);
        return legal.front();
    }
    EnginePathAgent::Picker pick;
};

TEST_F(RadianceReview, ChronobreakReplaysEachUnitOnceWhenXIsAtLeastTwo) {
    addRune(P1, Domain::Fury);
    addRune(P1, Domain::Fury);
    // Shipyard Skulker (no text). Chronobreak plays them ignoring cost;
    // a def-less object is refused (canAffordWith, #30).
    auto first = addUnit(P1, kShipyardSkulker, 2, -1);
    auto second = addUnit(P1, kShipyardSkulker, 2, 0);
    state.getObject(first).damage_marked = 1;
    state.getObject(second).damage_marked = 1;
    auto spell = addToHand(P1, 1117);
    EnginePathAgent agent(EnginePathAgent::script({
        2, static_cast<int>(first.raw()), static_cast<int>(first.raw()),
        0, 0, EnginePathAgent::kRest}));
    playThroughEngine(spell, &agent, std::nullopt, nullptr, false);
    EXPECT_TRUE(state.getObject(first).location.has_value());
    EXPECT_TRUE(state.getObject(second).location.has_value());
    EXPECT_EQ(state.getObject(first).damage_marked, 0);
    EXPECT_EQ(state.getObject(second).damage_marked, 0);
    EXPECT_EQ(state.player(P1).rune_pool.energy, 0);
}

TEST_F(RadianceReview, EncoreLookTwiceDrawsTwoDifferentCards) {
    state.player(P1).rune_pool.energy = 3;
    state.player(P1).rune_pool.universal_power = 1;
    auto bottom = addToDeck(P1, 956);
    auto next = addToDeck(P1, 957);
    auto under = addToDeck(P1, 958);
    auto top = addToDeck(P1, 1085);
    auto spell = addToHand(P1, 1121);
    EnginePathAgent agent(EnginePathAgent::script({
        3, 3, static_cast<int>(top.raw()), static_cast<int>(next.raw()),
        EnginePathAgent::kRest}));
    playThroughEngine(spell, &agent);
    const auto& hand = state.player(P1).hand;
    ASSERT_EQ(hand.size(), 2u);
    EXPECT_NE(hand[0], hand[1]);
    EXPECT_NE(std::find(hand.begin(), hand.end(), top), hand.end());
    EXPECT_NE(std::find(hand.begin(), hand.end(), next), hand.end());
    EXPECT_EQ(std::find(hand.begin(), hand.end(), under), hand.end());
    EXPECT_EQ(std::find(hand.begin(), hand.end(), bottom), hand.end());
}

TEST_F(RadianceReview, EncoreCanDealToTheSameUnitTwice) {
    state.player(P1).rune_pool.energy = 3;
    state.player(P1).rune_pool.universal_power = 1;
    auto victim = addUnit(P2, kInvalidId, 5, 0);
    auto spell = addToHand(P1, 1121);
    EnginePathAgent agent(EnginePathAgent::script({
        0, 0, static_cast<int>(victim.raw()), static_cast<int>(victim.raw()),
        EnginePathAgent::kRest}));
    playThroughEngine(spell, &agent);
    EXPECT_EQ(state.getObject(victim).damage_marked, 4);
}

TEST_F(RadianceReview, StalePerObjectCounterDoesNotSteerTheNextCast) {
    state.player(P1).rune_pool.energy = 10;
    auto unit = addUnit(P1, kInvalidId, 2, -1);
    auto spell = addToHand(P1, 1088);
    state.getObject(spell).card_counters["__ft_banish"] = 1;
    EnginePathAgent agent(EnginePathAgent::script({
        static_cast<int>(unit.raw()), EnginePathAgent::kRest}));
    playThroughEngine(spell, &agent);
    EXPECT_EQ(state.getObject(spell).zone, ZoneType::Trash);
    EXPECT_EQ(std::find(state.player(P1).banishment.begin(), state.player(P1).banishment.end(), spell),
              state.player(P1).banishment.end());

    auto prepared = addToHand(P1, 1093);
    auto fighter = addUnit(P1, kInvalidId, 2, -1);
    EnginePathAgent once(EnginePathAgent::script({
        static_cast<int>(fighter.raw()), EnginePathAgent::kRest}));
    playThroughEngine(prepared, &once);
    const int after_first = state.getObject(fighter).current_might;
    EXPECT_EQ(after_first, state.getObject(fighter).base_might + 2);
    auto& trash = state.player(P1).trash;
    trash.erase(std::remove(trash.begin(), trash.end(), prepared), trash.end());
    state.getObject(prepared).zone = ZoneType::Hand;
    state.getObject(prepared).location.reset();
    state.player(P1).hand.push_back(prepared);
    EnginePathAgent twice(EnginePathAgent::script({
        static_cast<int>(fighter.raw()), EnginePathAgent::kRest}));
    playThroughEngine(prepared, &twice);
    EXPECT_EQ(state.getObject(fighter).current_might, after_first + 2);
}

TEST_F(RadianceReview, SpellIsNotOfferedWhenNoTargetCanBePaidFor) {
    auto enemy = addUnit(P2, kInvalidId, 3, 0);
    state.getObject(enemy).keywords.set(Keyword::Deflect);
    state.getObject(enemy).deflect_value = 5;
    state.player(P1).rune_pool.energy = 9;
    auto hand = addToHand(P1, 1098);
    auto banished = addToHand(P1, 1098);
    toBanishment(P1, banished);
    state.getObject(banished).card_counters["__playable_through_turn"] = state.turn.turn_number;
    withEngine([&](GameEngine& e) {
        for (const auto& intent : e.testHook_mainPhaseActions(P1)) {
            EXPECT_NE(intent.card, hand);
            EXPECT_NE(intent.card, banished);
        }
    });
}

TEST_F(RadianceReview, ExemplarDoesNotMoveWhenItIsAlreadyExhausted) {
    auto champion = state.createObject();
    auto& legend = state.getObject(champion);
    legend.card_def_id = 1072;
    legend.name = card_db.get(1072).name;
    legend.card_type = CardType::Legend;
    legend.owner = P1;
    legend.controller = P1;
    legend.zone = ZoneType::LegendZone;
    legend.is_exhausted = true;
    state.player(P1).legend_zone = champion;
    state.player(P1).rune_pool.universal_power = 5;
    auto gear = place(P1, 967, 0);
    auto unit = addUnit(P1, kInvalidId, 2, -1);
    EnginePathAgent agent(EnginePathAgent::script({
        1, static_cast<int>(unit.raw()), EnginePathAgent::kRest}));
    fireTriggerThroughEngine(champion, TriggerType::WhenYouPlayAGear, &agent, gear);
    EXPECT_TRUE(std::holds_alternative<BaseLocation>(*state.getObject(unit).location));
    EXPECT_TRUE(state.getObject(champion).is_exhausted);
}

TEST_F(RadianceReview, ScopeAndAnglerChooseAfterResponses) {
    state.player(P1).rune_pool.energy = 5;
    auto scope = place(P1, 1002, -1);
    auto buried = addToDeck(P1, 1085);
    auto top = addToDeck(P1, 1042);
    ResponseThenChoose scope_agent;
    scope_agent.during_priority = [&](GameState& st) {
        auto& deck = st.player(P1).main_deck;
        deck.erase(std::remove(deck.begin(), deck.end(), buried), deck.end());
        deck.push_back(buried);
    };
    scope_agent.pick = [&](const std::vector<Intent>& legal) {
        for (const auto& i : legal)
            if (i.chosen_value && *i.chosen_value == 2) return i;
        return legal.front();
    };
    Intent act;
    act.type = IntentType::ActivateAbility;
    act.player = P1;
    act.ability_source = scope;
    act.ability_index = 0;
    withEngine([&](GameEngine& e) { e.testHook_executeIntent(act); }, &scope_agent, &scope_agent);
    EXPECT_TRUE(scope_agent.responded);
    EXPECT_FALSE(scope_agent.choice_before_response);
    EXPECT_EQ(std::find(state.player(P1).hand.begin(), state.player(P1).hand.end(), buried),
              state.player(P1).hand.end());
    (void)top;

    auto wyrm = place(P1, 1042, 0);
    auto old_unit = addUnit(P2, kInvalidId, 2, -1);
    ResponseThenChoose wyrm_agent;
    GameObjectId late = kInvalidId;
    wyrm_agent.during_priority = [&](GameState& st) {
        st.getObject(old_unit).zone = ZoneType::Trash;
        st.getObject(old_unit).location.reset();
        st.player(P2).trash.push_back(old_unit);
        late = st.createObject();
        auto& born = st.getObject(late);
        born.owner = P2;
        born.controller = P2;
        born.card_type = CardType::Unit;
        born.name = "Late";
        born.zone = ZoneType::Base;
        born.location = BaseLocation{P2};
        born.base_might = 1;
        born.current_might = 1;
    };
    wyrm_agent.pick = [&](const std::vector<Intent>& legal) {
        for (const auto& i : legal)
            if (!i.chosen_objects.empty() && i.chosen_objects.front() == late) return i;
        return legal.front();
    };
    Intent bite;
    bite.type = IntentType::ActivateAbility;
    bite.player = P1;
    bite.ability_source = wyrm;
    bite.ability_index = 0;
    withEngine([&](GameEngine& e) { e.testHook_executeIntent(bite); }, &wyrm_agent, &wyrm_agent);
    EXPECT_FALSE(wyrm_agent.choice_before_response);
    ASSERT_NE(late, kInvalidId);
    ASSERT_TRUE(state.objectExists(late));
    ASSERT_TRUE(state.getObject(late).location.has_value());
    EXPECT_TRUE(std::holds_alternative<BattlefieldLocation>(*state.getObject(late).location));
}

TEST_F(RadianceReview, NeekoAddsNothingIfSheLeavesBeforeTheTriggerResolves) {
    auto champion = state.createObject();
    auto& legend = state.getObject(champion);
    legend.card_def_id = 1072;
    legend.name = card_db.get(1072).name;
    legend.card_type = CardType::Legend;
    legend.owner = P1;
    legend.controller = P1;
    legend.zone = ZoneType::LegendZone;
    state.player(P1).legend_zone = champion;
    state.player(P1).neeko_legends = {1065};
    auto neeko = addUnit(P1, 1084, 4, -1);
    ResponseThenChoose agent;
    agent.during_priority = [&](GameState& st) {
        st.getObject(neeko).zone = ZoneType::Trash;
        st.getObject(neeko).location.reset();
        st.player(P1).trash.push_back(neeko);
    };
    fireTriggerThroughEngine(neeko, TriggerType::WhenYouPlayMe, &agent, kInvalidId, &agent);
    for (auto& [id, obj] : state.objects)
        EXPECT_NE(obj.card_def_id.raw(), 1065);
}

TEST_F(RadianceReview, UnitGearScoresItsHoldTriggerOnce) {
    state.battlefields[0].controller = P1;
    addUnit(P1, kInvalidId, 3, 0);
    auto dock = place(P1, 1059, 0);
    state.getObject(dock).is_unit_gear = true;
    withEngine([&](GameEngine& e) {
        e.testHook_scoreHold(P1, BattlefieldId::fromRaw(0));
        int holds = 0;
        for (const auto& item : e.mutableState().chain.items)
            if (item.source == dock && item.fired_trigger == TriggerType::WhenIHold) ++holds;
        EXPECT_EQ(holds, 1);
    });
}

TEST_F(RadianceReview, BlackMarketStampBlocksASecondActivationBeforeItResolves) {
    auto market = state.createObject();
    auto& obj = state.getObject(market);
    obj.card_def_id = 1075;
    obj.name = card_db.get(1075).name;
    obj.card_type = CardType::Battlefield;
    obj.owner = P1;
    obj.controller = P1;
    obj.zone = ZoneType::BattlefieldZone;
    state.battlefields[0].card_object_id = market;
    state.player(P1).rune_pool.universal_power = 4;
    addToDeck(P1, 956);
    state.getObject(market).card_counters["__ability_used_turn_0"] = state.turn.turn_number + 1;
    withEngine([&](GameEngine& e) {
        for (const auto& intent : e.testHook_mainPhaseActions(P1))
            EXPECT_FALSE(intent.type == IntentType::ActivateAbility && intent.ability_source == market);
    }, nullptr, nullptr, P1);
    EXPECT_TRUE(state.player(P1).hand.empty());
}

// Sets repeats_paid on the first resolution prompt, so the spell executes
// again after the choices that were already made.
class RepeatOnResolve : public EnginePathAgent {
public:
    using EnginePathAgent::EnginePathAgent;
    bool stamped = false;
    Intent selectAction(const GameState& state, const std::vector<Intent>& legal) override {
        if (!stamped && state.chain.resuming.has_value() &&
            !state.chain.resuming->finalizing && state.chain.resuming->is_spell) {
            const_cast<GameState&>(state).chain.resuming->repeats_paid = 1;
            stamped = true;
        }
        return EnginePathAgent::selectAction(state, legal);
    }
};

GameObjectId legendInZone(GameState& state, CardDB& card_db, PlayerId owner, CardDefId def_id,
                          bool starting) {
    auto id = state.createObject();
    auto& obj = state.getObject(id);
    obj.owner = owner;
    obj.controller = owner;
    obj.card_def_id = def_id;
    obj.name = card_db.get(def_id).name;
    obj.card_type = CardType::Legend;
    obj.zone = ZoneType::LegendZone;
    obj.is_exhausted = true;
    if (starting) state.player(owner).legend_zone = id;
    return id;
}

TEST_F(RadianceReview, EncoreDealsAfterDeflectSpendsTheLastPower) {
    auto victim = addUnit(P2, kInvalidId, 5, 0);
    state.getObject(victim).keywords.set(Keyword::Deflect);
    state.getObject(victim).deflect_value = 1;
    // The spell's own Power (funded as it is played) plus the Deflect.
    // Paying the Deflect spends the last Power before the spell resolves.
    state.player(P1).rune_pool.universal_power = 1;
    addToDeck(P1, 956);
    auto spell = addToHand(P1, 1121);
    EnginePathAgent agent(EnginePathAgent::script({
        0, 3, static_cast<int>(victim.raw()), EnginePathAgent::kRest}));
    playThroughEngine(spell, &agent);
    EXPECT_EQ(state.getObject(victim).damage_marked, 2);
    EXPECT_EQ(state.player(P1).rune_pool.universal_power, 0);
}

TEST_F(RadianceReview, EncoreDealsTwiceWhenEachDeflectSpendsPower) {
    auto victim = addUnit(P2, kInvalidId, 8, 0);
    state.getObject(victim).keywords.set(Keyword::Deflect);
    state.getObject(victim).deflect_value = 1;
    state.player(P1).rune_pool.universal_power = 2;
    auto spell = addToHand(P1, 1121);
    EnginePathAgent agent(EnginePathAgent::script({
        0, 0, static_cast<int>(victim.raw()), static_cast<int>(victim.raw()),
        EnginePathAgent::kRest}));
    playThroughEngine(spell, &agent);
    EXPECT_EQ(state.getObject(victim).damage_marked, 4);
    EXPECT_EQ(state.player(P1).rune_pool.universal_power, 0);
}

TEST_F(RadianceReview, HallOfLegendsReadiesOneChosenLegend) {
    auto starting = legendInZone(state, card_db, P1, 1072, true);
    auto extra = legendInZone(state, card_db, P1, 1065, false);
    auto hall = state.createObject();
    auto& bf = state.getObject(hall);
    bf.card_def_id = 524;
    bf.name = card_db.get(524).name;
    bf.card_type = CardType::Battlefield;
    bf.owner = P1;
    bf.controller = P1;
    bf.zone = ZoneType::BattlefieldZone;
    state.battlefields[0].card_object_id = hall;
    state.battlefields[0].controller = P1;
    state.player(P1).rune_pool.energy = 1;
    EnginePathAgent agent(EnginePathAgent::script({
        1, static_cast<int>(extra.raw()), EnginePathAgent::kRest}));
    fireTriggerThroughEngine(hall, TriggerType::WhenYouConquerHere, &agent);
    EXPECT_TRUE(state.getObject(starting).is_exhausted);
    EXPECT_FALSE(state.getObject(extra).is_exhausted);
    EXPECT_EQ(state.player(P1).rune_pool.energy, 0);
}

TEST_F(RadianceReview, ForbiddenTechniqueIsNotPlayedFromAnotherZone) {
    auto tired = addUnit(P1, kInvalidId, 2, -1);
    state.getObject(tired).is_exhausted = true;
    auto technique = addToHand(P1, 1088);
    toTrash(P1, technique);
    state.player(P1).rune_pool.energy = 1;
    addRune(P1, Domain::Fury);
    addRune(P1, Domain::Fury);
    auto costly = addToHand(P1, 123);
    struct MoveAfterYes : AgentInterface {
        GameObjectId technique = kInvalidId;
        bool saw_choice = false;
        bool moved = false;
        EnginePathAgent::Picker answers;
        explicit MoveAfterYes(EnginePathAgent::Picker p) : answers(std::move(p)) {}
        Intent selectAction(const GameState& state, const std::vector<Intent>& legal) override {
            if (legal.empty()) return Intent{};
            const bool choice = std::all_of(legal.begin(), legal.end(),
                [](const Intent& i) { return i.type == IntentType::MakeChoice; });
            if (choice) {
                saw_choice = true;
                return answers(legal);
            }
            if (saw_choice && !moved) {
                moved = true;
                auto& st = const_cast<GameState&>(state);
                auto& trash = st.player(PlayerId::Player1).trash;
                trash.erase(std::remove(trash.begin(), trash.end(), technique), trash.end());
                st.getObject(technique).zone = ZoneType::Hand;
                st.player(PlayerId::Player1).hand.push_back(technique);
            }
            for (const auto& i : legal)
                if (i.type == IntentType::PassPriority || i.type == IntentType::PassFocus) return i;
            return legal.front();
        }
    } agent(EnginePathAgent::script({1, static_cast<int>(tired.raw()), EnginePathAgent::kRest}));
    agent.technique = technique;
    playThroughEngine(costly, &agent);
    EXPECT_EQ(state.getObject(technique).zone, ZoneType::Hand);
    EXPECT_TRUE(state.getObject(tired).is_exhausted);
}

TEST_F(RadianceReview, ForbiddenTechniqueBanishesWhenTheReadyTargetIsIllegal) {
    auto tired = addUnit(P1, kInvalidId, 2, -1);
    state.getObject(tired).is_exhausted = true;
    auto technique = addToHand(P1, 1088);
    toTrash(P1, technique);
    state.player(P1).rune_pool.energy = 1;
    addRune(P1, Domain::Fury);
    addRune(P1, Domain::Fury);
    auto costly = addToHand(P1, 123);
    ResponseThenChoose agent;
    int windows = 0;
    agent.during_priority = [&](GameState& st) {
        ++windows;
        // After the ready target is chosen and before the spell resolves.
        if (windows < 2) return;
        if (st.getObject(tired).zone == ZoneType::Trash) return;
        st.getObject(tired).zone = ZoneType::Trash;
        st.getObject(tired).location.reset();
        st.player(P1).trash.push_back(tired);
    };
    agent.pick = EnginePathAgent::script({1, static_cast<int>(tired.raw()), EnginePathAgent::kRest});
    playThroughEngine(costly, &agent);
    EXPECT_EQ(state.getObject(technique).zone, ZoneType::Banishment);
}

TEST_F(RadianceReview, BattlePreparationsGrantsMightOnEachRepeat) {
    auto gear = place(P1, 967, -1);
    auto unit = addUnit(P1, kInvalidId, 2, -1);
    addRune(P1, Domain::Fury, true);
    auto spell = addToHand(P1, 1093);
    RepeatOnResolve agent(EnginePathAgent::script({
        1, static_cast<int>(gear.raw()), static_cast<int>(unit.raw()), 0,
        static_cast<int>(unit.raw()), 0, EnginePathAgent::kRest}));
    playThroughEngine(spell, &agent);
    EXPECT_TRUE(agent.stamped);
    EXPECT_EQ(state.getObject(unit).current_might, state.getObject(unit).base_might + 4);
}

TEST_F(RadianceReview, ScorchedEarthAsksForABattlefieldOnEachRepeat) {
    auto left = addUnit(P1, kInvalidId, 6, 0);
    auto right = addUnit(P2, kInvalidId, 6, 1);
    auto spell = addToHand(P1, 1086);
    RepeatOnResolve agent(EnginePathAgent::script({EnginePathAgent::kRest}));
    int battlefields = 0;
    agent.pick = [&](const std::vector<Intent>& legal) {
        if (!legal.empty() && legal.front().choice_label.rfind("Battlefield #", 0) == 0) {
            ++battlefields;
            const int which = battlefields == 1 ? 0 : 1;
            return legal[which < static_cast<int>(legal.size()) ? which : 0];
        }
        return legal.front();
    };
    // The split assigns itself when only one unit is there, so the repeat
    // has to be paid before resolution, on the spell's chain item.
    auto stamp = agent.pick;
    agent.pick = [stamp, &agent](const std::vector<Intent>& legal) {
        return stamp(legal);
    };
    struct StampOnChain : RepeatOnResolve {
        using RepeatOnResolve::RepeatOnResolve;
        Intent selectAction(const GameState& state, const std::vector<Intent>& legal) override {
            if (!stamped) {
                auto& items = const_cast<GameState&>(state).chain.items;
                for (auto& ci : items) {
                    if (!ci.is_spell || ci.card_def_id.raw() != 1086) continue;
                    ci.repeats_paid = 1;
                    stamped = true;
                }
            }
            return RepeatOnResolve::selectAction(state, legal);
        }
    };
    StampOnChain stamped_agent(agent.pick);
    playThroughEngine(spell, &stamped_agent);
    agent.stamped = stamped_agent.stamped;
    EXPECT_GE(battlefields, 2);
    EXPECT_EQ(state.getObject(left).damage_marked, 5);
    EXPECT_EQ(state.getObject(right).damage_marked, 5);
}

TEST_F(RadianceReview, ScorchedEarthDamagesYourOwnProtectedUnit) {
    auto mine = addUnit(P1, kInvalidId, 6, 0);
    state.getObject(mine).untargetable_by_enemy = true;
    auto spell = addToHand(P1, 1086);
    EnginePathAgent agent(EnginePathAgent::script({EnginePathAgent::kRest}));
    playThroughEngine(spell, &agent);
    EXPECT_EQ(state.getObject(mine).damage_marked, 5);
}

TEST_F(RadianceReview, ChronobreakBanishesATokenUnitAndDoesNotReplayIt) {
    auto token = addUnit(P1, kInvalidId, 1, -1);
    state.getObject(token).is_token = true;
    state.getObject(token).damage_marked = 0;
    auto real = addUnit(P1, kInvalidId, 2, 0);
    state.getObject(real).damage_marked = 1;
    state.player(P1).rune_pool.universal_power = 1;
    auto spell = addToHand(P1, 1117);
    EnginePathAgent agent(EnginePathAgent::script({
        1, static_cast<int>(token.raw()), EnginePathAgent::kRest}));
    playThroughEngine(spell, &agent);
    EXPECT_FALSE(state.getObject(token).location.has_value());
    EXPECT_EQ(std::find(state.player(P1).banishment.begin(), state.player(P1).banishment.end(), token),
              state.player(P1).banishment.end());
    EXPECT_TRUE(state.getObject(real).location.has_value());
    EXPECT_EQ(state.getObject(real).damage_marked, 1);
}

TEST_F(RadianceReview, GrantedShowOffShowsAMightyUnit) {
    auto mighty = addUnit(P1, kInvalidId, 5, -1);
    state.getObject(mighty).base_might = 5;
    state.getObject(mighty).current_might = 5;
    auto weak = addUnit(P1, kInvalidId, 2, -1);
    auto spell = addToHand(P1, 1121);
    state.getObject(spell).keywords.set(Keyword::ShowOff);
    bool offered_mighty = false;
    bool offered_weak = false;
    auto advancing = EnginePathAgent::script({1, static_cast<int>(mighty.raw()), EnginePathAgent::kRest});
    auto show_off_pick = std::make_shared<bool>(false);
    EnginePathAgent agent(advancing);
    agent.pick = [&, advancing, show_off_pick](const std::vector<Intent>& legal) {
        bool may = false;
        for (const auto& i : legal)
            if (i.choice_label.find("Show off") != std::string::npos) may = true;
        if (may) *show_off_pick = true;
        else if (*show_off_pick) {
            for (const auto& i : legal) {
                if (i.chosen_objects.empty()) continue;
                if (i.chosen_objects.front() == mighty) offered_mighty = true;
                if (i.chosen_objects.front() == weak) offered_weak = true;
            }
            *show_off_pick = false;
        }
        return advancing(legal);
    };
    playThroughEngine(spell, &agent);
    EXPECT_TRUE(offered_mighty);
    EXPECT_FALSE(offered_weak);
}

TEST_F(RadianceReview, GrantedShowOffDoesNotSatisfyThePrintedShowOff) {
    auto gear = place(P1, 967, -1);
    auto mighty = addUnit(P1, kInvalidId, 5, -1);
    state.getObject(mighty).base_might = 5;
    state.getObject(mighty).current_might = 5;
    auto unit = addUnit(P1, kInvalidId, 2, 0);
    addRune(P1, Domain::Fury, true);
    auto spell = addToHand(P1, 1093);
    bool injected = false;
    bool offered_mighty = false;
    EnginePathAgent agent(EnginePathAgent::script({
        1, static_cast<int>(mighty.raw()), static_cast<int>(unit.raw()), EnginePathAgent::kRest}));
    auto advancing = EnginePathAgent::script({
        1, static_cast<int>(mighty.raw()), static_cast<int>(unit.raw()), EnginePathAgent::kRest});
    agent.pick = [&](const std::vector<Intent>& legal) {
        for (const auto& i : legal)
            if (!i.chosen_objects.empty() && i.chosen_objects.front() == mighty)
                offered_mighty = true;
        return advancing(legal);
    };
    // Decline the printed gear show-off and grant "Show Off a Mighty unit"
    // before the next instance is asked.
    struct Grant : EnginePathAgent {
        using EnginePathAgent::EnginePathAgent;
        bool injected = false;
        bool offered_mighty = false;
        GameObjectId mighty = kInvalidId;
        Intent selectAction(const GameState& state, const std::vector<Intent>& legal) override {
            for (const auto& i : legal)
                if (!i.chosen_objects.empty() && i.chosen_objects.front() == mighty)
                    offered_mighty = true;
            if (!injected) {
                bool may = false;
                for (const auto& i : legal)
                    if (i.choice_label.find("Show off") != std::string::npos) may = true;
                if (may && state.chain.resuming.has_value()) {
                    auto& spell = const_cast<GameState&>(state).getObject(state.chain.resuming->source);
                    GameObject::AuraEffect ae;
                    ae.keyword = Keyword::ShowOff;
                    ae.keyword_value = 1;
                    spell.aura_effects.push_back(ae);
                    injected = true;
                    for (const auto& i : legal)
                        if (i.chosen_value && *i.chosen_value == 0) return i;
                }
            }
            return EnginePathAgent::selectAction(state, legal);
        }
    } grant(std::move(advancing));
    grant.mighty = mighty;
    (void)injected;
    (void)offered_mighty;
    (void)agent;
    (void)gear;
    playThroughEngine(spell, &grant);
    EXPECT_TRUE(grant.injected);
    EXPECT_TRUE(grant.offered_mighty);
    // The printed show-off was declined, so the rune stays exhausted.
    bool any_ready = false;
    for (auto id : state.runesInBase(P1))
        if (state.objectExists(id) && !state.getObject(id).is_exhausted) any_ready = true;
    EXPECT_FALSE(any_ready);
}

TEST_F(RadianceReview, SatchelChargeAsksWhereBeforeTheBombBattlefield) {
    auto unit = addUnit(P1, kInvalidId, 2, -1);
    auto spell = addToHand(P1, 1106);
    bool where_at_finalize = false;
    bool bomb_at_resolve = false;
    struct Ask : AgentInterface {
        GameObjectId unit = kInvalidId;
        bool* where_at_finalize = nullptr;
        bool* bomb_at_resolve = nullptr;
        Intent selectAction(const GameState& state, const std::vector<Intent>& legal) override {
            if (legal.empty()) return Intent{};
            const bool choice = std::all_of(legal.begin(), legal.end(),
                [](const Intent& i) { return i.type == IntentType::MakeChoice; });
            if (!choice) {
                for (const auto& i : legal)
                    if (i.type == IntentType::PassPriority || i.type == IntentType::PassFocus) return i;
                return legal.front();
            }
            bool where = false;
            bool bomb = true;
            for (const auto& i : legal) {
                if (i.choice_label.rfind("Battlefield #", 0) == 0) where = true;
                if (i.choice_label != "a battlefield") bomb = false;
            }
            const bool finalizing = state.chain.resuming.has_value() && state.chain.resuming->finalizing;
            if (where && where_at_finalize) *where_at_finalize = finalizing;
            if (!where && bomb && !legal.empty() && bomb_at_resolve)
                *bomb_at_resolve = !finalizing;
            for (const auto& i : legal)
                if (!i.chosen_objects.empty() && i.chosen_objects.front() == unit) return i;
            for (const auto& i : legal)
                if (i.choice_label == "Battlefield #0") return i;
            return legal.front();
        }
    } agent;
    agent.unit = unit;
    agent.where_at_finalize = &where_at_finalize;
    agent.bomb_at_resolve = &bomb_at_resolve;
    playThroughEngine(spell, &agent);
    EXPECT_TRUE(where_at_finalize);
    EXPECT_TRUE(bomb_at_resolve);
    EXPECT_TRUE(state.getObject(unit).location.has_value());
    if (const auto* bf = std::get_if<BattlefieldLocation>(&*state.getObject(unit).location)) {
        EXPECT_EQ(bf->id.raw(), 0);
    }
    GameObjectId bomb = kInvalidId;
    for (const auto& [id, obj] : state.objects.onBoard())
        if (obj.card_def_id.raw() == 1123) bomb = id;
    ASSERT_NE(bomb, kInvalidId);
    ASSERT_TRUE(state.getObject(bomb).location.has_value());
    if (const auto* bf = std::get_if<BattlefieldLocation>(&*state.getObject(bomb).location)) {
        EXPECT_EQ(bf->id.raw(), 0);
    }
}

TEST_F(RadianceReview, DetonationAmplifierDrawsAfterTheCostDies) {
    auto amp = place(P1, 967, 0);
    auto fodder = addUnit(P1, kInvalidId, 2, 0);
    addToDeck(P1, 956);
    EnginePathAgent agent(EnginePathAgent::script({
        1, static_cast<int>(fodder.raw()), EnginePathAgent::kRest}));
    fireTriggerThroughEngine(amp, TriggerType::WhenYouPlayMe, &agent);
    EXPECT_EQ(state.getObject(fodder).zone, ZoneType::Trash);
    EXPECT_EQ(state.player(P1).hand.size(), 1u);
}

TEST_F(RadianceReview, DetonationAmplifierDoublesADeathknellAfterItDiesInTheBatch) {
    auto amp = place(P1, 967, 0);
    auto sentry = addUnit(P1, 96, 1, 0);
    addToDeck(P1, 956);
    addToDeck(P1, 957);
    withEngine([&](GameEngine& engine) {
        {
            DeathBatch batch(engine.testHook_executor(), {amp, sentry});
            engine.testHook_executor().killObject(amp);
            engine.testHook_executor().killObject(sentry);
        }
        engine.testHook_runChain();
    });
    EXPECT_EQ(state.player(P1).hand.size(), 2u);
}

TEST_F(RadianceReview, CommandAttackKeepsTheBattlefieldIfTheGearMoves) {
    auto gear = place(P1, 967, 0);
    auto spell = addToHand(P1, 1094);
    ResponseThenChoose agent;
    agent.during_priority = [&](GameState& st) {
        st.getObject(gear).zone = ZoneType::Base;
        st.getObject(gear).location = BaseLocation{P1};
    };
    agent.pick = EnginePathAgent::script({
        0, static_cast<int>(gear.raw()), 0, EnginePathAgent::kRest});
    playThroughEngine(spell, &agent);
    ASSERT_TRUE(state.getObject(gear).location.has_value());
    const auto* bf = std::get_if<BattlefieldLocation>(&*state.getObject(gear).location);
    ASSERT_NE(bf, nullptr);
    EXPECT_EQ(bf->id.raw(), 1);
}

TEST_F(RadianceReview, CommandAttackDoesNotOfferAGearWithNowhereToMove) {
    state.battlefields.pop_back();
    auto stuck = place(P1, 967, 0);
    auto free = place(P1, 1059, -1);
    state.getObject(free).keywords.set(Keyword::Deploy);
    auto spell = addToHand(P1, 1094);
    bool offered_stuck = false;
    auto answers = EnginePathAgent::script({
        0, static_cast<int>(free.raw()), 0, EnginePathAgent::kRest});
    EnginePathAgent agent(answers);
    agent.pick = [&, answers](const std::vector<Intent>& legal) {
        for (const auto& i : legal)
            if (!i.chosen_objects.empty() && i.chosen_objects.front() == stuck) offered_stuck = true;
        return answers(legal);
    };
    playThroughEngine(spell, &agent);
    EXPECT_FALSE(offered_stuck);
    ASSERT_TRUE(state.getObject(free).location.has_value());
    const auto* bf = std::get_if<BattlefieldLocation>(&*state.getObject(free).location);
    ASSERT_NE(bf, nullptr);
    EXPECT_EQ(bf->id.raw(), 0);
}

TEST_F(RadianceReview, ExemplarMovesToTheLockedBattlefieldIfTheGearMoves) {
    auto legend = legendInZone(state, card_db, P1, 1072, true);
    state.getObject(legend).is_exhausted = false;
    state.player(P1).rune_pool.universal_power = 1;
    auto gear = place(P1, 967, 0);
    auto unit = addUnit(P1, kInvalidId, 2, 1);
    ResponseThenChoose agent;
    agent.during_priority = [&](GameState& st) {
        st.getObject(gear).zone = ZoneType::BattlefieldZone;
        st.getObject(gear).location = BattlefieldLocation{BattlefieldId::fromRaw(1)};
    };
    agent.pick = EnginePathAgent::script({
        1, static_cast<int>(unit.raw()), EnginePathAgent::kRest});
    fireTriggerThroughEngine(legend, TriggerType::WhenYouPlayAGear, &agent, gear);
    EXPECT_TRUE(state.getObject(legend).is_exhausted);
    EXPECT_EQ(state.player(P1).rune_pool.universal_power, 0);
    ASSERT_TRUE(state.getObject(unit).location.has_value());
    const auto* bf = std::get_if<BattlefieldLocation>(&*state.getObject(unit).location);
    ASSERT_NE(bf, nullptr);
    EXPECT_EQ(bf->id.raw(), 0);
}

TEST_F(RadianceReview, HearteningSoulGrantsTheLegendAnExhaustAbility) {
    auto legend = legendInZone(state, card_db, P1, 1072, true);
    state.getObject(legend).is_exhausted = false;
    auto soul = place(P1, 984, -1);
    auto unit = addUnit(P1, kInvalidId, 2, -1);
    const int before = state.getObject(unit).current_might;
    EnginePathAgent agent(EnginePathAgent::script({
        static_cast<int>(unit.raw()), EnginePathAgent::kRest}));
    withEngine([&](GameEngine& engine) {
        engine.testHook_recalculateAuras();
        bool on_soul = false;
        bool on_legend = false;
        Intent act;
        for (const auto& i : engine.testHook_mainPhaseActions(P1)) {
            if (i.type != IntentType::ActivateAbility) continue;
            if (i.ability_source == soul) on_soul = true;
            if (i.ability_source == legend && i.granted_ability_def.raw() == 984) {
                on_legend = true;
                act = i;
            }
        }
        EXPECT_FALSE(on_soul);
        ASSERT_TRUE(on_legend);
        engine.testHook_executeIntent(act);
    }, &agent);
    EXPECT_TRUE(state.getObject(legend).is_exhausted);
    EXPECT_EQ(state.getObject(unit).current_might, before + 3);
}

TEST_F(RadianceReview, HearteningSoulReadiesTheChosenLegendAtFinalization) {
    auto starting = legendInZone(state, card_db, P1, 1072, true);
    auto extra = legendInZone(state, card_db, P1, 1065, false);
    auto soul = addToHand(P1, 984);
    bool at_finalize = false;
    struct Ask : AgentInterface {
        GameObjectId extra = kInvalidId;
        bool* at_finalize = nullptr;
        Intent selectAction(const GameState& state, const std::vector<Intent>& legal) override {
            if (legal.empty()) return Intent{};
            const bool choice = std::all_of(legal.begin(), legal.end(),
                [](const Intent& i) { return i.type == IntentType::MakeChoice; });
            if (choice) {
                for (const auto& i : legal)
                    if (!i.chosen_objects.empty() && i.chosen_objects.front() == extra &&
                        state.chain.resuming.has_value() && state.chain.resuming->finalizing &&
                        at_finalize)
                        *at_finalize = true;
                for (const auto& i : legal)
                    if (!i.chosen_objects.empty() && i.chosen_objects.front() == extra) return i;
                return legal.front();
            }
            for (const auto& i : legal)
                if (i.type == IntentType::PassPriority || i.type == IntentType::PassFocus) return i;
            return legal.front();
        }
    } agent;
    agent.extra = extra;
    agent.at_finalize = &at_finalize;
    playThroughEngine(soul, &agent);
    EXPECT_TRUE(at_finalize);
    EXPECT_TRUE(state.getObject(starting).is_exhausted);
    EXPECT_FALSE(state.getObject(extra).is_exhausted);
}

TEST_F(RadianceReview, ChronobreakDoesNotSubstituteTheOwnersBase) {
    state.battlefields[0].blocks_unit_play = true;
    auto unit = addUnit(P1, kShipyardSkulker, 2, 0);
    state.player(P1).rune_pool.universal_power = 1;
    auto spell = addToHand(P1, 1117);
    bool offered_same = false;
    // One unit is taken without a prompt. Paying 1, then the only place
    // left ("Your base", value 0). On the old card that place is value 1
    // and value 0 is "The same location".
    auto answers = EnginePathAgent::script({1, 0, EnginePathAgent::kRest});
    EnginePathAgent agent(answers);
    agent.pick = [&, answers](const std::vector<Intent>& legal) {
        for (const auto& i : legal)
            if (i.choice_label == "The same location") offered_same = true;
        return answers(legal);
    };
    playThroughEngine(spell, &agent);
    EXPECT_FALSE(offered_same);
    ASSERT_TRUE(state.getObject(unit).location.has_value());
    EXPECT_TRUE(std::holds_alternative<BaseLocation>(*state.getObject(unit).location));
}

TEST_F(RadianceReview, AnglerWyrmIsNotActivatedFromBase) {
    auto wyrm = place(P1, 1042, -1);
    addUnit(P2, kInvalidId, 2, 0);
    withEngine([&](GameEngine& engine) {
        for (const auto& i : engine.testHook_mainPhaseActions(P1))
            EXPECT_NE(i.ability_source, wyrm);
    });
    state.getObject(wyrm).zone = ZoneType::BattlefieldZone;
    state.getObject(wyrm).location = BattlefieldLocation{BattlefieldId::fromRaw(0)};
    bool offered = false;
    withEngine([&](GameEngine& engine) {
        for (const auto& i : engine.testHook_mainPhaseActions(P1))
            if (i.type == IntentType::ActivateAbility && i.ability_source == wyrm) offered = true;
    });
    EXPECT_TRUE(offered);
}

}  // namespace test_radiance_review
}  // namespace riftbound::test
