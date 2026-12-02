/// Tournament-weighted determinization (Phase 3; agents/deck_prior.h,
/// DeterminizerMode::Weighted in agents/determinizer.h) and the shared
/// search-seat parser (agents/search_agent_spec.h).
///
///   - DeterminizerLeakWeighted: a weighted world is a function of what its
///     player knows and of the RNG only (every hidden card of the opponent
///     that the observer does not know mutated: same world for the same seed),
///     and agrees with what its player knows (WorldSampler::check), at every
///     decision of real games with the real tournament prior.
///   - WeightedPriorConditioning: on a synthetic two-archetype corpus, seeing
///     archetype A's cards concentrates the unseen cards on A; an off-list
///     tech card does not collapse the draw to uniform; a legend with no list
///     is drawn exactly as Uniform draws it; sizes and copy limits hold.
///   - The index: the 2,548-list corpus loads once (shared cache), legal on
///     the date, deduplicated, with smoothed marginals.

#include <gtest/gtest.h>

#include "agents/deck_prior.h"
#include "agents/determinizer.h"
#include "agents/random_player_agent.h"
#include "agents/search_agent_spec.h"
#include "cards/card_registry.h"
#include "core/card_db.h"
#include "core/events.h"
#include "core/knowledge_view.h"
#include "engine/game_engine.h"
#include "engine/knowledge_tracker.h"
#include "rules/deck_builder.h"
#include "rules/deck_model.h"
#include "rules/deck_validator.h"
#include "rules/random_deck.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <cstring>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>

extern "C" char** environ;
#include <vector>

namespace riftbound::test::weighted_determinizer {

namespace fs = std::filesystem;

std::string repoRoot() {
    const char* root = std::getenv("RIFTBOUND_ROOT");
    return root && *root ? std::string(root) : std::string("..");
}

/// Everything about a world that a search could read, as text.
std::string worldPrint(const GameState& s) {
    std::vector<GameObjectId> ids;
    for (const auto& [id, obj] : s.objects) ids.push_back(id);
    std::sort(ids.begin(), ids.end());
    std::ostringstream out;
    for (auto id : ids) {
        const GameObject& o = s.getObject(id);
        out << o.id.raw() << ':' << o.card_def_id.raw() << ':' << o.name.get() << ':'
            << static_cast<int>(o.zone.get()) << ':' << o.current_might << ':' << o.is_hidden << ';';
    }
    for (int p = 0; p < 2; ++p) {
        for (const auto& [id, f] : s.knowledge.facts[p]) {
            out << '#' << p << ':' << id.raw() << ':' << static_cast<int>(f.zone) << ':'
                << f.zone_confirmed << ':' << f.held << ':' << static_cast<int>(f.end) << ':'
                << f.anchor << ':' << f.group;
        }
    }
    return out.str();
}

class WeightedDeterminizer : public ::testing::Test {
protected:
    static void SetUpTestSuite() {
        registry_ = new CardRegistry();
        registry_->loadAll();
        db_ = new CardDB();
        db_->buildFromClasses(*registry_);
    }
    static void TearDownTestSuite() {
        delete db_;
        delete registry_;
    }

    /// The real tournament prior (process-wide cache), on today's legality date.
    static std::shared_ptr<const DeckPriorIndex> realPrior() {
        return DeckPriorIndex::shared(*db_, 0, "ALL", {repoRoot() + "/internal/tournament-data"});
    }

    static DeckSubmission tournamentDeck(const std::string& legend_line) {
        std::vector<fs::path> files;
        for (const auto& e : fs::recursive_directory_iterator(repoRoot() + "/internal/tournament-data"))
            if (e.is_regular_file() && e.path().extension() == ".txt") files.push_back(e.path());
        std::sort(files.begin(), files.end());
        for (const auto& f : files) {
            std::ifstream in(f);
            std::stringstream ss;
            ss << in.rdbuf();
            if (ss.str().find("Legend:\n1 " + legend_line + "\n") == std::string::npos) continue;
            DeckSubmission d = DeckValidator::loadFromDeckList(f.string(), *db_);
            if (d.legend != kInvalidId && d.main_deck.size() == 39) return d;
        }
        return {};
    }

    /// Every hidden card of `opp` that `observer` does not know, mutated:
    /// hand and deck cards to other spells, facedown cards to other [Hidden]
    /// cards, rune deck runes to other runes. Returns the cards changed.
    static int mutateUnknown(const GameState& truth, GameState& variant, PlayerId observer,
                             std::mt19937_64& rng) {
        const knowledge::GameKnowledgeView view(truth, observer);
        const PlayerId opp = opponent(observer);
        std::vector<CardDefId> spells, hidden, runes;
        for (const auto& [id, d] : db_->all()) {
            if (d.isTokenCard()) continue;
            if (d.card_type == CardType::Spell) spells.push_back(id);
            if (d.card_type == CardType::Rune) runes.push_back(id);
            if (isMainDeckType(d) && d.keywords.has(Keyword::Hidden)) hidden.push_back(id);
        }
        std::sort(spells.begin(), spells.end());
        std::sort(hidden.begin(), hidden.end());
        std::sort(runes.begin(), runes.end());
        int changed = 0;
        auto change = [&](GameObjectId id, const std::vector<CardDefId>& from) {
            if (from.empty() || view.about(id).identity_known) return;
            const CardDefId was = truth.getObject(id).card_def_id;
            for (int t = 0; t < 8; ++t) {
                const CardDefId now = from[rng() % from.size()];
                if (now == was) continue;
                becomeCard(variant.getObject(id), db_->get(now));
                ++changed;
                return;
            }
        };
        const auto& ps = truth.player(opp);
        for (auto id : ps.hand) change(id, spells);
        for (auto id : ps.main_deck) change(id, spells);
        for (auto id : ps.rune_deck) change(id, runes);
        for (const auto& bf : truth.battlefields)
            for (auto id : bf.facedown)
                if (truth.getObject(id).owner == opp) change(id, hidden);
        return changed;
    }

    static CardRegistry* registry_;
    static CardDB* db_;
};

CardRegistry* WeightedDeterminizer::registry_ = nullptr;
CardDB* WeightedDeterminizer::db_ = nullptr;

// ─── The index over the real corpus ────────────────────────────────────────

TEST_F(WeightedDeterminizer, TheTournamentCorpusLoadsOnceLegalAndDeduplicated) {
    const auto start = std::chrono::steady_clock::now();
    const auto prior = realPrior();
    const double first_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    ASSERT_NE(prior, nullptr);
    // Shared: a second request (another thread, another game) is the same index.
    const auto again = realPrior();
    EXPECT_EQ(prior.get(), again.get());
    // The 2,548-list corpus includes lists that hold cards now banned on the
    // Radiance list (20261123); those are skipped, leaving a legal prior.
    EXPECT_EQ(prior->usedLists() + prior->skippedLists(), 2548);
    EXPECT_GT(prior->usedLists(), 1500) << "skipped " << prior->skippedLists();
    EXPECT_GT(prior->legendCount(), 30u);
    std::cout << "[ deck prior: " << prior->usedLists() << " lists used, " << prior->skippedLists()
              << " skipped, " << prior->legendCount() << " legends, load " << prior->loadMillis()
              << " ms (first request " << first_ms << " ms) ]\n";
    RecordProperty("prior_lists", prior->usedLists());
    RecordProperty("prior_load_ms", static_cast<int>(prior->loadMillis()));

    // A popular legend: merged lists, sorted, 39 cards each, legal on the date.
    const CardDef* riven = db_->findByName("Riven, The Exile");
    ASSERT_NE(riven, nullptr);
    const LegendPrior* lp = prior->find(riven->id);
    ASSERT_NE(lp, nullptr);
    EXPECT_GT(lp->lists, 20);
    double weight = 0.0;
    for (const PriorDeck& d : lp->decks) {
        weight += d.base_weight;
        int n = 0;
        for (size_t i = 0; i < d.main_counts.size(); ++i) {
            n += d.main_counts[i].second;
            if (i) { EXPECT_LT(d.main_counts[i - 1].first, d.main_counts[i].first); }
            EXPECT_TRUE(isLegendPoolCard(db_->get(d.main_counts[i].first), *riven,
                                         prior->legalityDate()));
        }
        EXPECT_EQ(n, 39);
        for (CardDefId h : d.hidden_cards) EXPECT_TRUE(db_->get(h).keywords.has(Keyword::Hidden));
    }
    EXPECT_DOUBLE_EQ(weight, lp->lists);
    EXPECT_LE(lp->decks.size(), static_cast<size_t>(lp->lists));
    // Smoothed marginal over the whole legal pool: every card >= epsilon.
    const DeckModel model(*db_, prior->legalityDate());
    EXPECT_EQ(lp->card_weights.size(), model.poolFor(riven->id).cards.size());
    for (const auto& [id, w] : lp->card_weights) EXPECT_GE(w, DeckPriorIndex::kLaplaceEpsilon);
    EXPECT_EQ(lp->rune_domain_weights.size(), model.poolFor(riven->id).runes.size());
}

// ─── Zero leakage + consistency across real games ──────────────────────────

TEST_F(WeightedDeterminizer, DeterminizerLeakWeighted) {
    const auto prior = realPrior();
    const WorldSampler weighted(*db_, prior);
    ASSERT_EQ(weighted.mode(), DeterminizerMode::Weighted);
    std::vector<std::pair<DeckSubmission, DeckSubmission>> games;
    games.emplace_back(tournamentDeck("Riven, The Exile"), tournamentDeck("Kai'Sa, Daughter of the Void"));
    games.emplace_back(tournamentDeck("Kennen, Heart of the Tempest"), tournamentDeck("Evelynn, Agony's Embrace"));
    games.emplace_back(tournamentDeck("Rengar, Pridestalker"), tournamentDeck("Vex, Gloomist"));
    for (const auto& [a, b] : games) {
        ASSERT_NE(a.legend, kInvalidId);
        ASSERT_NE(b.legend, kInvalidId);
    }
    long decisions = 0, worlds = 0, leak_checks = 0, mutated = 0, from_prior = 0, from_list = 0;
    std::vector<std::string> problems;
    uint64_t seed = 20261130;
    for (const auto& [d1, d2] : games) {
        ++seed;
        EventBus bus;
        GameEngine engine(*db_, bus, *registry_);
        RandomPlayerAgent picker(seed * 7919 + 1);
        engine.beginGame(d1, d2, seed);
        for (int n = 0; n < 4000 && !engine.isStepDone(); ++n) {
            const StepResult step = engine.currentStep();
            const GameState& state = engine.state();
            ++decisions;
            for (PlayerId observer : {PlayerId::Player1, PlayerId::Player2}) {
                const uint64_t s = seed * 1000 + static_cast<uint64_t>(n) * 2 +
                                   (observer == PlayerId::Player2 ? 1 : 0);
                GameState world = state;
                std::mt19937_64 rng(s);
                const WorldDraw draw = weighted.sample(world, observer, rng);
                ++worlds;
                if (draw.prior_deck >= 0) ++from_prior;
                from_list += draw.from_list;
                for (const auto& p : weighted.check(state, world, observer))
                    if (problems.size() < 20)
                        problems.push_back("decision " + std::to_string(n) + " (" +
                                           toString(observer) + "): " + p);
                if (n % 3 != 0) continue;
                // Mutate every hidden card of the opponent the observer does not know.
                GameState variant = state;
                std::mt19937_64 vrng(s ^ 0x9E3779B97F4A7C15ull);
                const int changed = mutateUnknown(state, variant, observer, vrng);
                if (changed == 0) continue;
                mutated += changed;
                GameState a = state, b = variant;
                std::mt19937_64 ra(s), rb(s);
                weighted.sample(a, observer, ra);
                weighted.sample(b, observer, rb);
                ++leak_checks;
                if (worldPrint(a) != worldPrint(b) && problems.size() < 20)
                    problems.push_back("decision " + std::to_string(n) +
                                       ": the weighted world depends on cards " +
                                       toString(observer) + " cannot see");
            }
            const Intent chosen = picker.selectAction(state, step.legal);
            const auto it = std::find(step.legal.begin(), step.legal.end(), chosen);
            engine.applyChoice(static_cast<int>(it - step.legal.begin()));
        }
    }
    for (const auto& p : problems) ADD_FAILURE() << p;
    EXPECT_GT(decisions, 200);
    EXPECT_GT(leak_checks, 100);
    EXPECT_EQ(from_prior, worlds) << "every legend here has tournament lists";
    EXPECT_GT(from_list, 0);
    std::cout << "[ weighted determinizer: " << decisions << " decisions, " << worlds
              << " worlds checked, " << leak_checks << " leak checks (" << mutated
              << " hidden cards mutated), " << from_list << " cards from sampled lists ]\n";
}

// ─── Conditioning on a synthetic two-archetype corpus ──────────────────────

class WeightedConditioning : public WeightedDeterminizer {
protected:
    void SetUp() override {
        date_ = legalityDate();
        const RandomDeckBuilder builder(*db_, date_);
        // Two decks of different legends: the observer (P1) and the opponent (P2).
        for (uint64_t s = 1; s < 200 && opp_.legend == kInvalidId; ++s) {
            DeckSubmission d = builder.build(s);
            if (d.legend == kInvalidId) continue;
            if (me_.legend == kInvalidId) { me_ = d; continue; }
            if (d.legend != me_.legend) opp_ = d;
        }
        ASSERT_NE(opp_.legend, kInvalidId);
        const DeckModel model(*db_, date_);
        std::set<std::string> names;
        std::vector<CardDefId> picks;
        for (CardDefId id : model.poolFor(opp_.legend).cards) {
            const CardDef& d = db_->get(id);
            if (d.keywords.has(Keyword::Unique) || d.keywords.has(Keyword::Hidden) ||
                d.unlimited_copies || d.super_type != SuperType::None)
                continue;
            if (!names.insert(d.name).second) continue;
            picks.push_back(id);
        }
        ASSERT_GE(picks.size(), 27u);
        a_.assign(picks.begin(), picks.begin() + 13);
        b_.assign(picks.begin() + 13, picks.begin() + 26);
        tech_ = picks[26];
        auto listOf = [&](const std::vector<CardDefId>& cards) {
            TournamentList l;
            l.legend = opp_.legend;
            l.champion = opp_.chosen_champion;
            for (CardDefId c : cards) for (int i = 0; i < 3; ++i) l.main.push_back(c);
            std::map<CardDefId, int> runes;
            for (CardDefId r : opp_.rune_deck) ++runes[r];
            l.runes.assign(runes.begin(), runes.end());
            return l;
        };
        std::vector<TournamentList> corpus;
        for (int i = 0; i < 5; ++i) corpus.push_back(listOf(a_));
        for (int i = 0; i < 5; ++i) corpus.push_back(listOf(b_));
        prior_ = DeckPriorIndex::build(*db_, corpus, date_);
    }

    /// A position after a few random decisions where P1 knows the identity of
    /// at least 3 of P2's Main Deck cards (chosen champion aside), each of
    /// them rewritten: the first to `first` (when set), the rest to A's cards
    /// in order. Returns the game state.
    GameState positionSeeing(CardDefId first, uint64_t seed, int* seen_out) {
        EventBus bus;
        GameEngine engine(*db_, bus, *registry_);
        RandomPlayerAgent picker(seed);
        engine.beginGame(me_, opp_, seed);
        for (int n = 0; n < 3000 && !engine.isStepDone(); ++n) {
            const GameState& st = engine.state();
            const knowledge::GameKnowledgeView view(st, PlayerId::Player1);
            std::vector<GameObjectId> known;
            std::vector<GameObjectId> ids;
            for (const auto& [id, obj] : st.objects)
                if (obj.owner == PlayerId::Player2 && !obj.is_token) ids.push_back(id);
            std::sort(ids.begin(), ids.end());
            for (auto id : ids) {
                if (id == st.player(PlayerId::Player2).chosen_champion) continue;
                const CardKnowledge k = view.about(id);
                if (k.identity_known && isMainDeckType(db_->get(k.card_def_id))) known.push_back(id);
            }
            if (known.size() >= 3 && known.size() <= 10) {
                GameState out = st;
                size_t next_a = 0;
                for (size_t i = 0; i < known.size(); ++i) {
                    const CardDefId to = (i == 0 && first != kInvalidId) ? first : a_[next_a++];
                    becomeCard(out.getObject(known[i]), db_->get(to));
                }
                *seen_out = static_cast<int>(known.size());
                return out;
            }
            const StepResult step = engine.currentStep();
            const Intent chosen = picker.selectAction(st, step.legal);
            const auto it = std::find(step.legal.begin(), step.legal.end(), chosen);
            engine.applyChoice(static_cast<int>(it - step.legal.begin()));
        }
        *seen_out = 0;
        return engine.state();
    }

    struct Share { long a = 0, b = 0, other = 0, worlds = 0, deck_a = 0; };

    /// Over `n` worlds of P1's: where P2's unknown hand and deck slots came from.
    Share shareOf(const WorldSampler& sampler, const GameState& truth, int n) {
        Share s;
        const std::set<CardDefId> in_a(a_.begin(), a_.end()), in_b(b_.begin(), b_.end());
        const knowledge::GameKnowledgeView view(truth, PlayerId::Player1);
        std::vector<GameObjectId> slots;
        for (auto id : truth.player(PlayerId::Player2).hand)
            if (!view.about(id).identity_known) slots.push_back(id);
        for (auto id : truth.player(PlayerId::Player2).main_deck)
            if (!view.about(id).identity_known) slots.push_back(id);
        for (int k = 0; k < n; ++k) {
            GameState world = truth;
            std::mt19937_64 rng(1000 + k);
            const WorldDraw draw = sampler.sample(world, PlayerId::Player1, rng);
            ++s.worlds;
            if (draw.prior_deck >= 0 &&
                prior_->find(opp_.legend)->decks[draw.prior_deck].copies(a_[0]) > 0)
                ++s.deck_a;
            EXPECT_TRUE(sampler.check(truth, world, PlayerId::Player1).empty());
            for (auto id : slots) {
                const CardDefId c = world.getObject(id).card_def_id;
                if (in_a.count(c)) ++s.a;
                else if (in_b.count(c)) ++s.b;
                else ++s.other;
            }
        }
        return s;
    }

    int date_ = 0;
    DeckSubmission me_, opp_;
    std::vector<CardDefId> a_, b_;
    CardDefId tech_ = kInvalidId;
    std::shared_ptr<const DeckPriorIndex> prior_;
};

TEST_F(WeightedConditioning, WeightedPriorConditioning) {
    const LegendPrior* lp = prior_->find(opp_.legend);
    ASSERT_NE(lp, nullptr);
    ASSERT_EQ(lp->decks.size(), 2u);   // 5 + 5 identical lists merged
    EXPECT_DOUBLE_EQ(lp->decks[0].base_weight, 5.0);
    EXPECT_DOUBLE_EQ(lp->decks[1].base_weight, 5.0);
    EXPECT_EQ(lp->lists, 10);

    int seen = 0;
    const GameState truth = positionSeeing(kInvalidId, 4242, &seen);
    ASSERT_GE(seen, 3);
    const WorldSampler weighted(*db_, prior_);
    const WorldSampler uniform(*db_);
    const Share w = shareOf(weighted, truth, 150);
    const Share u = shareOf(uniform, truth, 150);
    const double total = static_cast<double>(w.a + w.b + w.other);
    ASSERT_GT(total, 0);
    const double wa = w.a / total, wb = w.b / total;
    const double ua = u.a / static_cast<double>(u.a + u.b + u.other);
    std::cout << "[ conditioning: " << seen << " A cards seen; weighted A " << wa << " B " << wb
              << " other " << w.other / total << "; uniform A " << ua << "; list A drawn "
              << w.deck_a << "/" << w.worlds << " ]\n";
    EXPECT_EQ(w.deck_a, w.worlds) << "seeing A's cards should select A's list";
    EXPECT_GT(wa, 0.75);
    EXPECT_LT(wb, 0.15);
    EXPECT_GT(wa, 4 * ua) << "the weighted draw looks uniform";
}

TEST_F(WeightedConditioning, AnOffListTechCardIsASoftMismatchNotACollapse) {
    int seen = 0;
    const GameState truth = positionSeeing(tech_, 777, &seen);
    ASSERT_GE(seen, 3);
    const WorldSampler weighted(*db_, prior_);
    const Share w = shareOf(weighted, truth, 150);
    const double total = static_cast<double>(w.a + w.b + w.other);
    ASSERT_GT(total, 0);
    std::cout << "[ tech card: weighted A " << w.a / total << " B " << w.b / total << " ]\n";
    EXPECT_EQ(w.deck_a, w.worlds);
    EXPECT_GT(w.a / total, 0.70) << "an off-list card collapsed the prior";
    EXPECT_LT(w.b / total, 0.15);
}

TEST_F(WeightedConditioning, AnOffChampionListIsASoftPenaltyNotAFallback) {
    // Only lists with another chosen champion than the one seen: their core
    // cards still shape the draw (beta_champ is a log-weight penalty, shared by
    // every list here, not a filter).
    const CardDef& seen_champ = db_->get(opp_.chosen_champion);
    const DeckModel model(*db_, date_);
    CardDefId other = kInvalidId;
    for (CardDefId id : model.poolFor(opp_.legend).cards) {
        const CardDef& d = db_->get(id);
        if (id != opp_.chosen_champion && d.super_type == SuperType::Champion &&
            d.card_type == CardType::Unit &&
            d.hasTag(db_->get(opp_.legend).legendChampionTag())) {
            other = id;
            break;
        }
    }
    if (other == kInvalidId) GTEST_SKIP() << "no second champion for " << seen_champ.name;
    TournamentList l;
    l.legend = opp_.legend;
    l.champion = other;
    for (CardDefId c : a_) for (int i = 0; i < 3; ++i) l.main.push_back(c);
    prior_ = DeckPriorIndex::build(*db_, {l, l, l}, date_);
    ASSERT_NE(prior_->find(opp_.legend), nullptr);
    int seen = 0;
    const GameState truth = positionSeeing(kInvalidId, 4242, &seen);
    ASSERT_GE(seen, 3);
    const WorldSampler weighted(*db_, prior_);
    const Share w = shareOf(weighted, truth, 60);
    const double total = static_cast<double>(w.a + w.b + w.other);
    EXPECT_EQ(w.deck_a, w.worlds);
    EXPECT_GT(w.a / total, 0.75);
}

TEST_F(WeightedConditioning, ALegendWithNoListIsDrawnExactlyAsUniform) {
    // P2 observes P1, whose legend has no list in the synthetic corpus.
    ASSERT_EQ(prior_->find(me_.legend), nullptr);
    EventBus bus;
    GameEngine engine(*db_, bus, *registry_);
    engine.beginGame(me_, opp_, 99);
    RandomPlayerAgent picker(5);
    const WorldSampler weighted(*db_, prior_);
    const WorldSampler uniform(*db_);
    int compared = 0;
    for (int n = 0; n < 400 && !engine.isStepDone(); ++n) {
        if (n % 5 == 0) {
            GameState a = engine.state(), b = engine.state();
            std::mt19937_64 ra(n + 17), rb(n + 17);
            const WorldDraw da = weighted.sample(a, PlayerId::Player2, ra);
            uniform.sample(b, PlayerId::Player2, rb);
            EXPECT_EQ(da.prior_deck, -1);
            EXPECT_EQ(worldPrint(a), worldPrint(b)) << "decision " << n;
            ++compared;
        }
        const StepResult step = engine.currentStep();
        const Intent chosen = picker.selectAction(engine.state(), step.legal);
        const auto it = std::find(step.legal.begin(), step.legal.end(), chosen);
        engine.applyChoice(static_cast<int>(it - step.legal.begin()));
    }
    EXPECT_GT(compared, 20);
}

TEST_F(WeightedConditioning, SizesCopyLimitsAndSeedsHold) {
    int seen = 0;
    const GameState truth = positionSeeing(kInvalidId, 31337, &seen);
    ASSERT_GE(seen, 3);
    const WorldSampler weighted(*db_, prior_);
    for (int k = 0; k < 60; ++k) {
        GameState w1 = truth, w2 = truth;
        std::mt19937_64 r1(k), r2(k);
        weighted.sample(w1, PlayerId::Player1, r1);
        weighted.sample(w2, PlayerId::Player1, r2);
        EXPECT_EQ(worldPrint(w1), worldPrint(w2)) << "same seed, different world";
        const auto problems = weighted.check(truth, w1, PlayerId::Player1);
        for (const auto& p : problems) ADD_FAILURE() << p;
        const auto& t2 = truth.player(PlayerId::Player2);
        const auto& p2 = w1.player(PlayerId::Player2);
        EXPECT_EQ(p2.hand.size(), t2.hand.size());
        EXPECT_EQ(p2.main_deck.size(), t2.main_deck.size());
        EXPECT_EQ(p2.rune_deck.size(), t2.rune_deck.size());
        for (auto id : p2.rune_deck)
            EXPECT_EQ(db_->get(w1.getObject(id).card_def_id).card_type, CardType::Rune);
    }
}

// ─── The shared search-seat parser ─────────────────────────────────────────

TEST(SearchAgentSpecParse, DetWeightedAndUniform) {
    SearchAgentSpec s = parseSearchAgentSpec("alpha");
    EXPECT_EQ(s.kind, "alpha");
    EXPECT_EQ(s.sims, kDefaultAlphaSims);
    EXPECT_EQ(s.det, DeterminizerMode::Uniform);
    EXPECT_FALSE(s.det_set);

    s = parseSearchAgentSpec("alpha:sims=50,det=weighted");
    EXPECT_EQ(s.sims, 50);
    EXPECT_EQ(s.det, DeterminizerMode::Weighted);
    EXPECT_TRUE(s.det_set);
    EXPECT_FALSE(s.perfect_world);
    EXPECT_EQ(s.det_region, "ALL");

    s = parseSearchAgentSpec("alpha:det=weighted");
    EXPECT_EQ(s.sims, kDefaultAlphaSims);
    EXPECT_EQ(s.det, DeterminizerMode::Weighted);

    s = parseSearchAgentSpec("ismcts:sims=25,world=sampled,det=uniform");
    EXPECT_EQ(s.kind, "ismcts");
    EXPECT_EQ(s.sims, 25);
    EXPECT_EQ(s.det, DeterminizerMode::Uniform);
    EXPECT_TRUE(s.det_set);

    s = parseSearchAgentSpec("ismcts:sims=25,det=weighted,det_region=eu+NA");
    EXPECT_EQ(s.det, DeterminizerMode::Weighted);
    EXPECT_EQ(s.det_region, "NA,EU");

    s = parseSearchAgentSpec("alpha:sims=8,world=perfect");
    EXPECT_TRUE(s.perfect_world);
    s = parseSearchAgentSpec("mcts:sims=3");
    EXPECT_EQ(s.kind, "mcts");
    EXPECT_EQ(s.sims, 3);
    EXPECT_STREQ(toString(DeterminizerMode::Weighted), "weighted");
    EXPECT_STREQ(toString(DeterminizerMode::Uniform), "uniform");
}

TEST(SearchAgentSpecParse, RejectsDetWhereNoWorldIsDrawn) {
    auto rejects = [](const std::string& spec, const std::string& needle) {
        try {
            parseSearchAgentSpec(spec);
            ADD_FAILURE() << spec << " was accepted";
        } catch (const std::invalid_argument& e) {
            EXPECT_NE(std::string(e.what()).find(needle), std::string::npos)
                << spec << ": " << e.what();
        }
    };
    rejects("mcts:sims=5,det=weighted", "det= applies only");
    rejects("mcts:sims=5,det=uniform", "det= applies only");
    rejects("alpha:world=perfect,det=weighted", "world=perfect");
    rejects("ismcts:sims=5,det=uniform,world=perfect", "world=perfect");
    rejects("alpha:det=bogus", "det must be uniform or weighted");
    rejects("alpha:det_region=NA", "needs det=weighted");
    rejects("alpha:det=weighted,det_region=MARS", "det_region");
    rejects("random:det=weighted", "Unknown agent kind");
    rejects("ismcts", "requires sims");
    rejects("alpha:sims=0", "requires sims");
    rejects("alpha:sims=x", "whole number");
    rejects("alpha:foo=1", "unrecognised option");
}

TEST(SearchAgentSpecParse, SelectCAndGumbelKeys) {
    SearchAgentSpec s = parseSearchAgentSpec("alpha");
    EXPECT_EQ(s.select, "uct");
    EXPECT_FALSE(s.select_set);
    EXPECT_DOUBLE_EQ(s.c, kDefaultAgentC);
    EXPECT_DOUBLE_EQ(s.gumbel_scale, 0.0);
    EXPECT_TRUE(s.model.empty());

    s = parseSearchAgentSpec("alpha:sims=16,select=gumbel,det=weighted");
    EXPECT_EQ(s.select, "gumbel");
    EXPECT_TRUE(s.select_set);
    EXPECT_EQ(s.sims, 16);
    EXPECT_EQ(s.det, DeterminizerMode::Weighted);
    EXPECT_DOUBLE_EQ(s.gumbel_scale, 0.0);  // agent-seat Q6 default

    s = parseSearchAgentSpec(
        "ismcts:sims=32,select=gumbel,c=1.5,m=8,c_visit=40,c_scale=0.1,gscale=1,nonroot=puct");
    EXPECT_EQ(s.select, "gumbel");
    EXPECT_DOUBLE_EQ(s.c, 1.5);
    EXPECT_EQ(s.gumbel_m, 8);
    EXPECT_DOUBLE_EQ(s.gumbel_c_visit, 40.0);
    EXPECT_DOUBLE_EQ(s.gumbel_c_scale, 0.1);
    EXPECT_DOUBLE_EQ(s.gumbel_scale, 1.0);
    EXPECT_EQ(s.gumbel_nonroot, "puct");

    s = parseSearchAgentSpec("alpha:select=puct,c=3,model=/tmp/ckpt.pt");
    EXPECT_EQ(s.select, "puct");
    EXPECT_DOUBLE_EQ(s.c, 3.0);
    EXPECT_EQ(s.model, "/tmp/ckpt.pt");

    EXPECT_EQ(expandSearchAgentAlias("ismcts:100"), "ismcts:sims=100");
    EXPECT_EQ(expandSearchAgentAlias("ismcts-perfect:50"), "ismcts:sims=50,world=perfect");
    EXPECT_EQ(expandSearchAgentAlias("mcts:20"), "mcts:sims=20");
    EXPECT_EQ(expandSearchAgentAlias("alpha:sims=16,select=gumbel"),
              "alpha:sims=16,select=gumbel");
    EXPECT_EQ(parseSearchAgentSpec(expandSearchAgentAlias("ismcts-perfect:8")).perfect_world,
              true);

    EXPECT_EQ(appendSearchSelect("alpha:sims=25", "gumbel"), "alpha:sims=25,select=gumbel");
    EXPECT_EQ(appendSearchSelect("alpha:sims=25,select=puct", "gumbel"),
              "alpha:sims=25,select=puct");
    EXPECT_EQ(appendSearchSelect("alpha", "uct"), "alpha:select=uct");
}

TEST(SearchAgentSpecParse, RejectsSelectAndGumbelKeysInTheWrongPlace) {
    auto rejects = [](const std::string& spec, const std::string& needle) {
        try {
            parseSearchAgentSpec(spec);
            ADD_FAILURE() << spec << " was accepted";
        } catch (const std::invalid_argument& e) {
            EXPECT_NE(std::string(e.what()).find(needle), std::string::npos)
                << spec << ": " << e.what();
        }
    };
    rejects("mcts:sims=5,select=gumbel", "select= applies only");
    rejects("mcts:sims=5,c=2", "select= applies only");
    rejects("mcts:sims=5,m=8", "select= applies only");
    rejects("ismcts:sims=8,m=4", "need select=gumbel");
    rejects("alpha:gscale=1", "need select=gumbel");
    rejects("alpha:select=uct,c_visit=50", "need select=gumbel");
    rejects("ismcts:sims=8,select=bayes", "select must be");
    rejects("alpha:model=", "non-empty path");
    rejects("ismcts:sims=8,model=/tmp/x.pt", "model= applies only");
    rejects("alpha:select=gumbel,gscale=-1", "gscale must be >= 0");
    rejects("alpha:select=gumbel,select=uct", "select= is given more than once");
    rejects("alpha:sims=8,sims=16", "sims= is given more than once");
    rejects("alpha:select=uct,c=0", "c must be > 0");
    rejects("ismcts:sims=8,c=-1", "c must be > 0");
    // appendSearchSelect matches the select key exactly, not a substring.
    EXPECT_EQ(appendSearchSelect("alpha:model=/tmp/select=x.pt", "gumbel"),
              "alpha:model=/tmp/select=x.pt,select=gumbel");
    EXPECT_EQ(appendSearchSelect("alpha:sims=8,select=uct", "gumbel"), "alpha:sims=8,select=uct");
    EXPECT_EQ(appendSearchSelect("alpha", "puct"), "alpha:select=puct");
}


// ─── Short game through the riftbound binary ────────────────────────────────

struct CapturedGame {
    int code = -1;
    std::string output;
    std::string error;
};

std::string riftboundBinary() {
    std::error_code ec;
    const fs::path exe = fs::canonical("/proc/self/exe", ec);
    if (ec) return {};
    return (exe.parent_path() / "riftbound").string();
}

CapturedGame runRiftbound(const std::string& bin, const std::vector<std::string>& args) {
    CapturedGame out;
    int pipefd[2];
    if (pipe(pipefd) != 0) {
        out.error = std::string("pipe: ") + std::strerror(errno);
        return out;
    }
    posix_spawn_file_actions_t actions;
    posix_spawn_file_actions_init(&actions);
    posix_spawn_file_actions_adddup2(&actions, pipefd[1], STDOUT_FILENO);
    posix_spawn_file_actions_adddup2(&actions, pipefd[1], STDERR_FILENO);
    posix_spawn_file_actions_addclose(&actions, pipefd[0]);
    posix_spawn_file_actions_addclose(&actions, pipefd[1]);

    std::vector<std::string> owned;
    owned.push_back(bin);
    owned.insert(owned.end(), args.begin(), args.end());
    std::vector<char*> argv;
    for (std::string& s : owned) argv.push_back(s.data());
    argv.push_back(nullptr);

    pid_t pid = 0;
    const int spawned = posix_spawn(&pid, bin.c_str(), &actions, nullptr, argv.data(), environ);
    posix_spawn_file_actions_destroy(&actions);
    close(pipefd[1]);
    if (spawned != 0) {
        close(pipefd[0]);
        out.error = std::string("posix_spawn: ") + std::strerror(spawned);
        return out;
    }
    char buf[4096];
    ssize_t n = 0;
    while ((n = read(pipefd[0], buf, sizeof buf)) > 0)
        out.output.append(buf, static_cast<std::size_t>(n));
    close(pipefd[0]);
    int status = 0;
    if (waitpid(pid, &status, 0) < 0) {
        out.error = std::string("waitpid: ") + std::strerror(errno);
        return out;
    }
    out.code = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
    return out;
}

std::string outputTail(const std::string& text, std::size_t n = 2000) {
    if (text.size() <= n) return text;
    return text.substr(text.size() - n);
}

TEST(WeightedAlphaGame, CheckWorldsPassAndSameSeedsPlayTheSameGame) {
    const std::string bin = riftboundBinary();
    if (bin.empty() || !fs::is_regular_file(bin)) {
        GTEST_SKIP() << "riftbound binary not next to the test executable";
    }
    const char* root = std::getenv("RIFTBOUND_ROOT");
    const fs::path base = root && *root ? fs::path(root) : fs::path("..");
    const std::string deck1 = fs::absolute(base / "decks" / "yi_rebuild.txt").string();
    const std::string deck2 = fs::absolute(base / "decks" / "fiora.txt").string();
    ASSERT_TRUE(fs::is_regular_file(deck1)) << deck1;
    ASSERT_TRUE(fs::is_regular_file(deck2)) << deck2;

    const char* previous = std::getenv("RIFTBOUND_ISMCTS_CHECK_WORLDS");
    const std::string saved = previous ? previous : "";
    ASSERT_EQ(::setenv("RIFTBOUND_ISMCTS_CHECK_WORLDS", "1", 1), 0);

    const std::vector<std::string> args = {
        "--deck1", deck1, "--deck2", deck2,
        "--agent1", "alpha:sims=25,det=weighted",
        "--agent2", "random",
        "--seed", "20261130",
        "--wild",
        "--web", "off", "--render-html", "off",
    };
    const CapturedGame first = runRiftbound(bin, args);
    const CapturedGame second = runRiftbound(bin, args);

    if (saved.empty()) ::unsetenv("RIFTBOUND_ISMCTS_CHECK_WORLDS");
    else ::setenv("RIFTBOUND_ISMCTS_CHECK_WORLDS", saved.c_str(), 1);

    ASSERT_TRUE(first.error.empty()) << first.error;
    ASSERT_TRUE(second.error.empty()) << second.error;
    ASSERT_EQ(first.code, 0) << outputTail(first.output);
    ASSERT_EQ(second.code, 0) << outputTail(second.output);
    EXPECT_EQ(first.output.find("ENGINE_EXCEPTION"), std::string::npos) << outputTail(first.output);
    EXPECT_EQ(first.output.find("contradicts what"), std::string::npos) << outputTail(first.output);
    const bool finished = first.output.find(" wins. ") != std::string::npos ||
                          first.output.find("No winner. ") != std::string::npos;
    EXPECT_TRUE(finished) << outputTail(first.output);
    EXPECT_EQ(first.output, second.output) << "same seeds must play the same game";
}

}  // namespace riftbound::test::weighted_determinizer
