/// @file test_hallowed_tomb.cpp
/// CR 103.3.a.3: Hallowed Tomb may return any Champion Unit with the same
/// name as the Chosen Champion, not only the tracked chosen_champion object.
///
/// Standalone of card_test_fixture.h so it can compile while riftbound_tests
/// is blocked on the StrongId / testing::Message operator<< ambiguity.

#include "agents/agent_interface.h"
#include "cards/card_registry.h"
#include "core/card_db.h"
#include "core/events.h"
#include "core/game_state.h"
#include "engine/game_engine.h"

#include <algorithm>
#include <functional>
#include <gtest/gtest.h>
#include <optional>
#include <string>
#include <vector>

namespace riftbound::test {
namespace test_hallowed_tomb {
namespace {

constexpr CardDefId kHallowedTomb = 276;
constexpr CardDefId kTeemoStrategist = 121;  // Champion Unit
constexpr CardDefId kRecruit = 266;          // non-champion unit
constexpr PlayerId P1 = PlayerId::Player1;
constexpr PlayerId P2 = PlayerId::Player2;

/// Says yes to a confirmOptional prompt (chosen_value == 1); otherwise the
/// first option. Passes priority when it is not a choice prompt.
class YesMayAgent : public AgentInterface {
public:
    int choice_prompts = 0;
    Intent selectAction(const GameState&, const std::vector<Intent>& legal) override {
        if (legal.empty()) return Intent{};
        const bool is_choice = std::all_of(legal.begin(), legal.end(),
            [](const Intent& i) { return i.type == IntentType::MakeChoice; });
        if (!is_choice) {
            for (const auto& i : legal)
                if (i.type == IntentType::PassPriority || i.type == IntentType::PassFocus)
                    return i;
            return legal.front();
        }
        ++choice_prompts;
        for (const auto& i : legal)
            if (i.chosen_value.has_value() && *i.chosen_value == 1) return i;
        return legal.front();
    }
};

/// Records choice prompts and takes the first option (a "may" is declined,
/// because confirmOptional lists No first).
class FirstChoiceAgent : public AgentInterface {
public:
    int choice_prompts = 0;
    Intent selectAction(const GameState&, const std::vector<Intent>& legal) override {
        if (legal.empty()) return Intent{};
        const bool is_choice = std::all_of(legal.begin(), legal.end(),
            [](const Intent& i) { return i.type == IntentType::MakeChoice; });
        if (!is_choice) {
            for (const auto& i : legal)
                if (i.type == IntentType::PassPriority || i.type == IntentType::PassFocus)
                    return i;
            return legal.front();
        }
        ++choice_prompts;
        return legal.front();
    }
};

/// Answers the "may" (yes or no) and, if a pick prompt follows, the requested
/// object (or the first option). On the first priority window after those
/// choices — after finalization, before resolution — can mutate engine state.
class ScriptAgent : public AgentInterface {
public:
    GameEngine* eng = nullptr;
    int may_prompts = 0;
    int pick_prompts = 0;
    size_t last_pick_options = 0;
    std::vector<GameObjectId> last_pick_offered;
    bool say_yes = true;
    GameObjectId pick = kInvalidId;
    std::function<void(GameState&)> on_first_priority;
    bool mutated_ = false;

    Intent selectAction(const GameState&, const std::vector<Intent>& legal) override {
        if (legal.empty()) return Intent{};
        const bool is_choice = std::all_of(legal.begin(), legal.end(),
            [](const Intent& i) { return i.type == IntentType::MakeChoice; });
        if (!is_choice) {
            if (eng && !mutated_ && on_first_priority) {
                mutated_ = true;
                on_first_priority(eng->mutableState());
            }
            for (const auto& i : legal)
                if (i.type == IntentType::PassPriority || i.type == IntentType::PassFocus)
                    return i;
            return legal.front();
        }
        bool is_may = false;
        for (const auto& i : legal)
            if (i.chosen_value.has_value() && i.chosen_objects.empty()) is_may = true;
        if (is_may) {
            ++may_prompts;
            for (const auto& i : legal)
                if (i.chosen_value.has_value() && *i.chosen_value == (say_yes ? 1 : 0))
                    return i;
            return legal.front();
        }
        ++pick_prompts;
        last_pick_options = legal.size();
        last_pick_offered.clear();
        for (const auto& i : legal)
            if (!i.chosen_objects.empty()) last_pick_offered.push_back(i.chosen_objects.front());
        for (const auto& i : legal)
            if (!i.chosen_objects.empty() && i.chosen_objects.front() == pick) return i;
        return legal.front();
    }
};

class HallowedTombTest : public ::testing::Test {
protected:
    CardDB card_db;
    CardRegistry card_registry;
    EventBus events;
    GameState state;

    void SetUp() override {
        card_registry.loadAll();
        card_db.buildFromClasses(card_registry);
        state.mode = ModeOfPlay{};
        state.players[0].id = P1;
        state.players[1].id = P2;
        addBattlefield();
        addBattlefield();
    }

    void addBattlefield() {
        BattlefieldState bf;
        bf.id = BattlefieldId::fromRaw(static_cast<int>(state.battlefields.size()));
        state.battlefields.push_back(bf);
    }

    GameObject& o(GameObjectId id) { return state.getObject(id); }

    GameObjectId fillFromDef(GameObjectId id, CardDefId def_id) {
        auto& obj = o(id);
        obj.card_def_id = def_id;
        if (def_id != kInvalidId) {
            const auto& def = card_db.get(def_id);
            obj.name = def.name;
            obj.card_type = def.card_type;
            obj.super_type = def.super_type;
            obj.keywords = def.keywords;
            obj.domains = def.domains;
            obj.tags = def.tags;
            obj.base_might = def.might;
            obj.current_might = def.might;
        }
        return id;
    }

    GameObjectId battlefield(int bf, CardDefId def_id) {
        auto id = fillFromDef(state.createObject(), def_id);
        auto& b = o(id);
        b.owner = b.controller = P1;
        b.zone = ZoneType::BattlefieldZone;
        state.battlefields[bf].card_object_id = id;
        state.battlefields[bf].controller = P1;
        return id;
    }

    GameObjectId trashCard(PlayerId p, CardDefId def_id) {
        auto id = fillFromDef(state.createObject(), def_id);
        o(id).owner = o(id).controller = p;
        o(id).zone = ZoneType::Trash;
        state.player(p).trash.push_back(id);
        return id;
    }

    void moveToDeck(PlayerId p, GameObjectId id) {
        auto& ps = state.player(p);
        ps.trash.erase(std::remove(ps.trash.begin(), ps.trash.end(), id),
                       ps.trash.end());
        o(id).zone = ZoneType::MainDeck;
        ps.main_deck.push_back(id);
    }

    bool inTrash(PlayerId p, GameObjectId id) const {
        const auto& t = state.player(p).trash;
        return std::find(t.begin(), t.end(), id) != t.end();
    }
    bool inDeck(PlayerId p, GameObjectId id) const {
        const auto& d = state.player(p).main_deck;
        return std::find(d.begin(), d.end(), id) != d.end();
    }

    void toBanish(GameState& s, PlayerId p, GameObjectId id) {
        auto& ps = s.player(p);
        ps.trash.erase(std::remove(ps.trash.begin(), ps.trash.end(), id),
                       ps.trash.end());
        s.getObject(id).zone = ZoneType::Banishment;
        ps.banishment.push_back(id);
    }
    void toTrash(GameState& s, PlayerId p, GameObjectId id) {
        auto& ps = s.player(p);
        auto& d = ps.main_deck;
        d.erase(std::remove(d.begin(), d.end(), id), d.end());
        s.getObject(id).zone = ZoneType::Trash;
        ps.trash.push_back(id);
    }

    void fireHoldHere(GameObjectId source, AgentInterface* agent) {
        fireHoldHere(source, agent, nullptr);
    }
    void fireHoldHere(GameObjectId source, ScriptAgent* agent) {
        fireHoldHere(source, agent, agent);
    }
    void fireHoldHere(GameObjectId source, AgentInterface* agent, ScriptAgent* hook) {
        FirstChoiceAgent fallback;
        GameEngine engine(card_db, events, card_registry);
        engine.mutableState() = state;
        auto& st = engine.mutableState();
        if (st.turn.phase == TurnPhase::Setup) {
            st.turn.phase = TurnPhase::MainPhase;
            st.turn.turn_player = P1;
        }
        if (hook) hook->eng = &engine;
        engine.testHook_setAgents(agent, &fallback);
        const PlayerId controller = engine.state().getObject(source).controller;
        engine.testHook_executor().queueTriggeredAbility(
            source, controller, TriggerType::WhenYouHoldHere, kInvalidId);
        engine.testHook_runChain();
        engine.testHook_cleanup();
        engine.testHook_runChain();
        state = engine.mutableState();
        if (hook) hook->eng = nullptr;
    }
};

TEST_F(HallowedTombTest, TrackedChosenChampionCopyCounts) {
    auto tomb = battlefield(0, kHallowedTomb);
    auto chosen = trashCard(P1, kTeemoStrategist);
    state.player(P1).chosen_champion = chosen;
    ASSERT_EQ(state.player(P1).champion_zone, kInvalidId);

    YesMayAgent yes;
    fireHoldHere(tomb, &yes);
    EXPECT_EQ(state.player(P1).champion_zone, chosen);
    EXPECT_FALSE(inTrash(P1, chosen));
    EXPECT_EQ(o(chosen).zone, ZoneType::ChampionZone);
}

TEST_F(HallowedTombTest, DifferentSameNameCopyCounts) {
    // CR 103.3.a.3: a Main Deck copy with the same name is also the Chosen
    // Champion. The tracked object is in the deck; the copy is in the trash.
    auto tomb = battlefield(0, kHallowedTomb);
    auto tracked = trashCard(P1, kTeemoStrategist);
    auto copy = trashCard(P1, kTeemoStrategist);
    state.player(P1).chosen_champion = tracked;
    moveToDeck(P1, tracked);
    ASSERT_EQ(o(tracked).name, o(copy).name);
    ASSERT_TRUE(o(copy).isChampion());
    ASSERT_EQ(state.player(P1).champion_zone, kInvalidId);
    ASSERT_TRUE(inTrash(P1, copy));
    ASSERT_FALSE(inTrash(P1, tracked));

    YesMayAgent yes;
    fireHoldHere(tomb, &yes);
    EXPECT_EQ(state.player(P1).champion_zone, copy)
        << "a same-name Champion Unit in the trash is the Chosen Champion";
    EXPECT_FALSE(inTrash(P1, copy));
    EXPECT_EQ(o(copy).zone, ZoneType::ChampionZone);
    EXPECT_TRUE(inDeck(P1, tracked));
    EXPECT_EQ(state.player(P1).chosen_champion, tracked)
        << "returning a copy does not retarget the tracked object";
}

TEST_F(HallowedTombTest, NonChampionCardDoesNotCount) {
    auto tomb = battlefield(0, kHallowedTomb);
    auto chosen = trashCard(P1, kTeemoStrategist);
    auto recruit = trashCard(P1, kRecruit);
    state.player(P1).chosen_champion = chosen;
    moveToDeck(P1, chosen);
    ASSERT_FALSE(o(recruit).isChampion());
    ASSERT_EQ(state.player(P1).champion_zone, kInvalidId);

    FirstChoiceAgent agent;
    fireHoldHere(tomb, &agent);
    EXPECT_EQ(agent.choice_prompts, 0) << "\"you may\" is not offered";
    EXPECT_EQ(state.player(P1).champion_zone, kInvalidId);
    EXPECT_TRUE(inTrash(P1, recruit));
    EXPECT_TRUE(inDeck(P1, chosen));
}

TEST_F(HallowedTombTest, MultipleCopiesPickPromptOffersEachAndReturnsThePickedOne) {
    auto tomb = battlefield(0, kHallowedTomb);
    auto tracked = trashCard(P1, kTeemoStrategist);
    state.player(P1).chosen_champion = tracked;
    moveToDeck(P1, tracked);
    auto a = trashCard(P1, kTeemoStrategist);
    auto b = trashCard(P1, kTeemoStrategist);

    ScriptAgent ag;
    ag.pick = b;
    fireHoldHere(tomb, &ag);
    EXPECT_EQ(ag.may_prompts, 1);
    EXPECT_EQ(ag.pick_prompts, 1);
    EXPECT_EQ(ag.last_pick_options, 2u);
    EXPECT_TRUE(std::find(ag.last_pick_offered.begin(), ag.last_pick_offered.end(), a)
                != ag.last_pick_offered.end());
    EXPECT_TRUE(std::find(ag.last_pick_offered.begin(), ag.last_pick_offered.end(), b)
                != ag.last_pick_offered.end());
    EXPECT_EQ(state.player(P1).champion_zone, b);
    EXPECT_TRUE(inTrash(P1, a));
    EXPECT_FALSE(inTrash(P1, b));
    EXPECT_EQ(o(b).zone, ZoneType::ChampionZone);
    EXPECT_EQ(state.player(P1).chosen_champion, tracked);
}

TEST_F(HallowedTombTest, DecliningTheMayWithSeveralCopiesReturnsNothing) {
    auto tomb = battlefield(0, kHallowedTomb);
    auto tracked = trashCard(P1, kTeemoStrategist);
    state.player(P1).chosen_champion = tracked;
    auto a = trashCard(P1, kTeemoStrategist);

    ScriptAgent ag;
    ag.say_yes = false;
    fireHoldHere(tomb, &ag);
    EXPECT_EQ(ag.may_prompts, 1);
    EXPECT_EQ(ag.pick_prompts, 0) << "declining the may must not offer a pick";
    EXPECT_EQ(state.player(P1).champion_zone, kInvalidId);
    EXPECT_TRUE(inTrash(P1, tracked));
    EXPECT_TRUE(inTrash(P1, a));
}

TEST_F(HallowedTombTest, LockedCopyLeavingTrashBeforeResolutionIsAMistarget) {
    // CR 359.3.e.6: the copy chosen at finalization is locked. If it leaves
    // the trash and another same-name copy arrives before resolution, that
    // later copy must not be returned (mistarget).
    auto tomb = battlefield(0, kHallowedTomb);
    auto tracked = trashCard(P1, kTeemoStrategist);
    state.player(P1).chosen_champion = tracked;
    moveToDeck(P1, tracked);
    auto locked = trashCard(P1, kTeemoStrategist);
    auto later = trashCard(P1, kTeemoStrategist);
    moveToDeck(P1, later);

    ScriptAgent ag;
    ag.pick = locked;
    ag.on_first_priority = [&](GameState& s) {
        toBanish(s, P1, locked);
        toTrash(s, P1, later);
    };
    fireHoldHere(tomb, &ag);
    EXPECT_EQ(ag.may_prompts, 1);
    EXPECT_EQ(state.player(P1).champion_zone, kInvalidId)
        << "the locked copy left the trash; the late arrival must not return (CR 359.3.e.6)";
    EXPECT_EQ(o(locked).zone, ZoneType::Banishment);
    EXPECT_TRUE(inTrash(P1, later));
    EXPECT_NE(o(later).zone, ZoneType::ChampionZone);
}

}  // namespace
}  // namespace test_hallowed_tomb
}  // namespace riftbound::test
