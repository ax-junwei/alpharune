/// Regression tests for the WorldSampler Chosen-Champion pointer
/// (agents/determinizer.cpp): when the sampler relocates a known floating
/// champion, or shuffles the observer's own champion among its deck, the
/// PlayerState::chosen_champion pointer must follow the card, and
/// WorldSampler::check must reject a stale pointer.

#include <gtest/gtest.h>

#include "agents/deck_prior.h"
#include "agents/determinizer.h"
#include "cards/card_registry.h"
#include "core/card_db.h"
#include "core/events.h"
#include "core/knowledge_state.h"
#include "core/knowledge_view.h"
#include "engine/game_engine.h"
#include "engine/knowledge_tracker.h"
#include "rules/deck_validator.h"

#include <algorithm>
#include <iostream>
#include <random>
#include <cstdlib>
#include <string>
#include <vector>

namespace riftbound::test::sampler_champion_pointer {

std::string repoRoot() {
    const char* root = std::getenv("RIFTBOUND_ROOT");
    return root && *root ? std::string(root) : std::string(".");
}
std::string deckFile(const char* name) { return repoRoot() + "/decks/" + name; }
std::string tournamentRoot() { return repoRoot() + "/internal/tournament-data"; }

class SamplerChampionPointer : public ::testing::Test {
protected:
    static void SetUpTestSuite() {
        registry_ = new CardRegistry();
        registry_->loadAll();
        db_ = new CardDB();
        db_->buildFromClasses(*registry_);
        sampler_ = new WorldSampler(*db_);
        // det=weighted: Step A reads chosen_champion for the observer's
        // evidence of the opponent's champion.
        weighted_ = new WorldSampler(
            *db_, DeckPriorIndex::shared(*db_, 0, "ALL", {tournamentRoot()}));
    }
    static void TearDownTestSuite() {
        delete weighted_;
        delete sampler_;
        delete db_;
        delete registry_;
    }

    static GameState newGame(const char* d1, const char* d2, uint64_t seed) {
        EventBus bus;
        GameEngine engine(*db_, bus, *registry_);
        const DeckSubmission a = DeckValidator::loadFromDeckList(deckFile(d1), *db_);
        const DeckSubmission b = DeckValidator::loadFromDeckList(deckFile(d2), *db_);
        engine.beginGame(a, b, seed);
        return engine.state();
    }

    static void removeFromZoneLists(GameState& s, GameObjectId id) {
        for (auto& ps : s.players) {
            auto erase = [&](std::vector<GameObjectId>& v) {
                v.erase(std::remove(v.begin(), v.end(), id), v.end());
            };
            erase(ps.hand);
            erase(ps.main_deck);
            erase(ps.trash);
            erase(ps.banishment);
            if (ps.champion_zone == id) ps.champion_zone = kInvalidId;
        }
        for (auto& bf : s.battlefields) {
            auto& v = bf.facedown;
            v.erase(std::remove(v.begin(), v.end(), id), v.end());
        }
    }

    static void putInHand(GameState& s, GameObjectId id, PlayerId owner) {
        removeFromZoneLists(s, id);
        s.getObject(id).zone = ZoneType::Hand;
        s.player(owner).hand.push_back(id);
    }

    static void putInDeck(GameState& s, GameObjectId id, PlayerId owner) {
        removeFromZoneLists(s, id);
        s.getObject(id).zone = ZoneType::MainDeck;
        s.player(owner).main_deck.insert(s.player(owner).main_deck.begin(), id);
    }

    /// The champion's outcome in one sampled world. Per CR 103.3.a.3 every
    /// same-name copy is the Chosen Champion, so "followed" means the
    /// pointer names an object of `owner` that holds the champion card; it
    /// does not try to pick one particular object among duplicate copies.
    /// `moved` means the original object no longer holds that card.
    struct PointerOutcome {
        bool moved = false;
        bool followed = false;
    };
    static PointerOutcome outcome(const GameState& world, PlayerId owner, GameObjectId was,
                                  CardDefId def) {
        PointerOutcome o;
        o.moved = !world.objectExists(was) || world.getObject(was).card_def_id != def;
        const GameObjectId now = world.player(owner).chosen_champion;
        o.followed = now != kInvalidId && world.objectExists(now) &&
                     world.getObject(now).owner == owner &&
                     world.getObject(now).card_def_id == def;
        return o;
    }

    /// How many of `owner`'s non-token objects hold `def`.
    static int copiesOf(const GameState& s, PlayerId owner, CardDefId def) {
        int n = 0;
        for (const auto& [id, obj] : s.objects)
            if (obj.owner == owner && !obj.is_token && obj.card_def_id == def) ++n;
        return n;
    }

    static const WorldSampler& samplerFor(DeterminizerMode mode) {
        return mode == DeterminizerMode::Weighted ? *weighted_ : *sampler_;
    }

    /// The floating-champion relocation check, under either sampler. With
    /// `duplicate`, a second copy of the champion card is put in the
    /// opponent's hand, unknown to the observer.
    static void floatingChampionFollows(DeterminizerMode mode, bool duplicate) {
        GameState truth = newGame("fiora.txt", "teemo.txt", 11);
        const PlayerId observer = PlayerId::Player1;
        const PlayerId opp = PlayerId::Player2;
        const GameObjectId was = truth.player(opp).chosen_champion;
        ASSERT_NE(was, kInvalidId);
        ASSERT_TRUE(truth.objectExists(was));
        const CardDefId def = truth.getObject(was).card_def_id;
        putInHand(truth, was, opp);
        HiddenCardFact fact;
        fact.zone = ZoneType::Hand;
        fact.zone_confirmed = false;
        truth.knowledge.facts[playerIndex(observer)][was] = fact;
        if (duplicate) {
            GameObjectId copy = kInvalidId;
            for (auto id : truth.player(opp).main_deck)
                if (id != was && truth.getObject(id).card_def_id == def) copy = id;
            ASSERT_NE(copy, kInvalidId) << "teemo.txt has no second champion copy";
            putInHand(truth, copy, opp);
            ASSERT_GE(copiesOf(truth, opp, def), 2);
        }

        const knowledge::GameKnowledgeView view(truth, observer);
        ASSERT_TRUE(view.about(was).identity_known);
        ASSERT_FALSE(view.about(was).zone_confirmed);

        const WorldSampler& sampler = samplerFor(mode);
        ASSERT_EQ(sampler.mode(), mode);
        int moved = 0, followed = 0, stale = 0, dirty = 0;
        for (int seed = 1; seed <= 64; ++seed) {
            GameState world = truth;
            std::mt19937_64 rng(static_cast<uint64_t>(seed) * 0x9E3779B97F4A7C15ull);
            sampler.sample(world, observer, rng);
            const PointerOutcome o = outcome(world, opp, was, def);
            if (o.moved) {
                ++moved;
                if (o.followed) ++followed;
                else ++stale;
            } else {
                EXPECT_TRUE(o.followed) << "seed " << seed;
            }
            for (const auto& p : sampler.check(truth, world, observer)) {
                ++dirty;
                ADD_FAILURE() << "seed " << seed << ": " << p;
            }
        }
        ASSERT_GT(moved, 0) << "the fixture never relocated the floating champion";
        EXPECT_EQ(stale, 0) << "chosen_champion stayed on the old slot in " << stale
                            << " of " << moved << " relocations";
        EXPECT_EQ(followed, moved);
        EXPECT_EQ(dirty, 0);
        std::cout << "[ opp floating champion (" << toString(mode)
                  << (duplicate ? ", duplicate copy" : "") << "): " << moved
                  << " relocations, " << followed << " followed, " << stale << " stale ]\n";
    }

    static CardRegistry* registry_;
    static CardDB* db_;
    static WorldSampler* sampler_;
    static WorldSampler* weighted_;
};

CardRegistry* SamplerChampionPointer::registry_ = nullptr;
CardDB* SamplerChampionPointer::db_ = nullptr;
WorldSampler* SamplerChampionPointer::sampler_ = nullptr;
WorldSampler* SamplerChampionPointer::weighted_ = nullptr;

TEST_F(SamplerChampionPointer, OpponentFloatingChampionPointerFollowsTheCard) {
    // P2's Chosen Champion sits in hand, known to P1 by identity but not
    // by slot (zone_confirmed = false). The sampler may place it on another
    // open object; chosen_champion must follow it.
    floatingChampionFollows(DeterminizerMode::Uniform, /*duplicate=*/false);
}

TEST_F(SamplerChampionPointer, OpponentFloatingChampionFollowsUnderTheWeightedSampler) {
    floatingChampionFollows(DeterminizerMode::Weighted, /*duplicate=*/false);
}

TEST_F(SamplerChampionPointer, OpponentFloatingChampionWithADuplicateCopyInHand) {
    floatingChampionFollows(DeterminizerMode::Uniform, /*duplicate=*/true);
    floatingChampionFollows(DeterminizerMode::Weighted, /*duplicate=*/true);
}

TEST_F(SamplerChampionPointer, ObserverOwnChampionPointerFollowsADeckShuffle) {
    // P1's Chosen Champion is shuffled into its own Main Deck (position
    // unknown). refill() permutes card defs across the deck objects;
    // chosen_champion must follow the champion's def.
    GameState truth = newGame("fiora.txt", "yi_rebuild.txt", 22);
    const PlayerId observer = PlayerId::Player1;
    const GameObjectId was = truth.player(observer).chosen_champion;
    ASSERT_NE(was, kInvalidId);
    const CardDefId def = truth.getObject(was).card_def_id;
    putInDeck(truth, was, observer);
    ASSERT_GE(truth.player(observer).main_deck.size(), 2u);

    int moved = 0, followed = 0, stale = 0, dirty = 0;
    for (int seed = 1; seed <= 64; ++seed) {
        GameState world = truth;
        std::mt19937_64 rng(static_cast<uint64_t>(seed) * 0xD1B54A32D192ED03ull);
        sampler_->sample(world, observer, rng);
        const PointerOutcome o = outcome(world, observer, was, def);
        if (o.moved) {
            ++moved;
            if (o.followed) ++followed;
            else ++stale;
        } else {
            EXPECT_TRUE(o.followed) << "seed " << seed;
        }
        for (const auto& p : sampler_->check(truth, world, observer)) {
            ++dirty;
            ADD_FAILURE() << "seed " << seed << ": " << p;
        }
    }
    ASSERT_GT(moved, 0) << "the fixture never shuffled the observer's champion";
    EXPECT_EQ(stale, 0) << "chosen_champion stayed on the old slot in " << stale
                        << " of " << moved << " shuffles";
    EXPECT_EQ(followed, moved);
    EXPECT_EQ(dirty, 0);
    std::cout << "[ own champion in deck: " << moved << " moves, " << followed
              << " followed, " << stale << " stale ]\n";
}

TEST_F(SamplerChampionPointer, ObserverOwnChampionWithDuplicateCopiesInTheDeck) {
    // Teemo, Strategist is the Chosen Champion and has two more copies in
    // the main deck. After a shuffle the pointer must name one of the
    // copies (CR 103.3.a.3: every same-name copy is the Chosen Champion),
    // under both samplers.
    for (DeterminizerMode mode : {DeterminizerMode::Uniform, DeterminizerMode::Weighted}) {
        GameState truth = newGame("teemo.txt", "fiora.txt", 44);
        const PlayerId observer = PlayerId::Player1;
        const GameObjectId was = truth.player(observer).chosen_champion;
        ASSERT_NE(was, kInvalidId);
        const CardDefId def = truth.getObject(was).card_def_id;
        putInDeck(truth, was, observer);
        int in_deck = 0;
        for (auto id : truth.player(observer).main_deck)
            if (truth.getObject(id).card_def_id == def) ++in_deck;
        ASSERT_GE(in_deck, 2) << "expected duplicate champion copies in the deck";

        const WorldSampler& sampler = samplerFor(mode);
        int moved = 0, followed = 0, dirty = 0;
        for (int seed = 1; seed <= 64; ++seed) {
            GameState world = truth;
            std::mt19937_64 rng(static_cast<uint64_t>(seed) * 0xA0761D6478BD642Full);
            sampler.sample(world, observer, rng);
            const PointerOutcome o = outcome(world, observer, was, def);
            EXPECT_TRUE(o.followed) << toString(mode) << " seed " << seed;
            if (o.moved) ++moved;
            if (o.followed) ++followed;
            EXPECT_EQ(copiesOf(world, observer, def), copiesOf(truth, observer, def));
            for (const auto& p : sampler.check(truth, world, observer)) {
                ++dirty;
                ADD_FAILURE() << toString(mode) << " seed " << seed << ": " << p;
            }
        }
        EXPECT_GT(moved, 0) << "the shuffle never moved the champion card off its object";
        EXPECT_EQ(followed, 64);
        EXPECT_EQ(dirty, 0);
        std::cout << "[ own champion with duplicates (" << toString(mode) << "): " << moved
                  << " moves, " << followed << "/64 pointers on a copy ]\n";
    }
}

TEST_F(SamplerChampionPointer, CheckReportsAStaleChampionPointer) {
    GameState truth = newGame("fiora.txt", "teemo.txt", 33);
    const PlayerId observer = PlayerId::Player1;
    const PlayerId opp = PlayerId::Player2;
    const GameObjectId opp_champ = truth.player(opp).chosen_champion;
    const GameObjectId own_champ = truth.player(observer).chosen_champion;
    ASSERT_NE(opp_champ, kInvalidId);
    ASSERT_NE(own_champ, kInvalidId);
    // A public-zone champion is identity-known, so the new check applies
    // without any extra fact.
    const knowledge::GameKnowledgeView view(truth, observer);
    ASSERT_TRUE(view.about(opp_champ).identity_known);

    GameObjectId other = kInvalidId;
    for (auto id : truth.player(opp).main_deck) {
        if (truth.getObject(id).card_def_id != truth.getObject(opp_champ).card_def_id) {
            other = id;
            break;
        }
    }
    ASSERT_NE(other, kInvalidId);

    GameState stale_opp = truth;
    stale_opp.player(opp).chosen_champion = other;
    const auto opp_problems = sampler_->check(truth, stale_opp, observer);
    bool saw_opp = false;
    for (const auto& p : opp_problems)
        if (p.find("opponent's Chosen Champion") != std::string::npos) saw_opp = true;
    EXPECT_TRUE(saw_opp) << "check() did not report a stale opponent pointer";

    GameObjectId own_other = kInvalidId;
    for (auto id : truth.player(observer).main_deck) {
        if (truth.getObject(id).card_def_id != truth.getObject(own_champ).card_def_id) {
            own_other = id;
            break;
        }
    }
    ASSERT_NE(own_other, kInvalidId);
    GameState stale_own = truth;
    stale_own.player(observer).chosen_champion = own_other;
    const auto own_problems = sampler_->check(truth, stale_own, observer);
    bool saw_own = false;
    for (const auto& p : own_problems)
        if (p.find("observer's Chosen Champion") != std::string::npos) saw_own = true;
    EXPECT_TRUE(saw_own) << "check() did not report a stale observer pointer";

    // An unmodified copy is clean.
    const auto clean = sampler_->check(truth, truth, observer);
    for (const auto& p : clean) ADD_FAILURE() << "truth vs itself: " << p;
}

}  // namespace riftbound::test::sampler_champion_pointer
