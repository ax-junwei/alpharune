// Phase 4: the shared information-set search (agents/ismcts_search.h) with
// PUCT + Dirichlet root noise, the observer-only feature vector, and honest
// V3 self-play (training/self_play_game.h) without LibTorch.
//
//   IsMctsPuctLeakTest            mutate every hidden opponent card (hand,
//                                 deck, facedown, runes) the searcher does not
//                                 know -> bit-identical root visits, values,
//                                 prior, root_value and chosen action under
//                                 PUCT + det=weighted + Dirichlet noise, with
//                                 an evaluator that reads EVERY card.
//   FeatureExtractorZeroLeakTest  the same mutation -> bit-identical
//                                 extractStateFeatures(state, observer, db).
//   IsMctsPuctPriorTest           a skewed prior steers PUCT visits onto the
//                                 favoured action at a low budget; a live
//                                 option without a world_0 prior gets the
//                                 fill and Dirichlet noise.
//   SelfPlayV3HonestAndDeterministicTest
//                                 one game with check_worlds, det=weighted,
//                                 mcts_sims=8: no WorldSampler::check
//                                 violation, every pi sums to 1, the same seed
//                                 gives bit-identical replay tuples.
//
// Run:    RIFTBOUND_ROOT=. ./build/src/openspiel/riftbound_openspiel_tests
//             --gtest_filter='IsMctsPuct*:FeatureExtractorZeroLeak*:SelfPlayV3*'

#include <gtest/gtest.h>

#include "action_vocab.h"
#include "riftbound_game.h"
#include "riftbound_state.h"

#include "agents/deck_prior.h"
#include "agents/determinizer.h"
#include "agents/ismcts_search.h"
#include "core/game_state.h"
#include "engine/knowledge_tracker.h"
#include "ml/feature_extractor.h"
#include "rules/deck_model.h"
#include "training/heuristic_evaluator.h"
#include "training/self_play_game.h"

#include "open_spiel/spiel.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace riftbound::test::ismcts_search {

using ::riftbound::openspiel::RiftboundGame;
using ::riftbound::openspiel::RiftboundState;

std::string repoRoot() {
    const char* root = std::getenv("RIFTBOUND_ROOT");
    return root && *root ? std::string(root) : std::string(".");
}

std::string tournamentRoot() { return repoRoot() + "/internal/tournament-data"; }

/// Two tournament lists (Riven vs Kai'Sa), so det=weighted conditions on
/// real lists of both legends.
std::string rivenDeck() {
    return tournamentRoot() + "/budapest-showdown-2026-11-28/013-kristijan-masic.txt";
}
std::string kaisaDeck() {
    return tournamentRoot() + "/budapest-showdown-2026-11-28/008-cc-jey.txt";
}

std::shared_ptr<const ::open_spiel::Game> loadTournamentGame(int seed) {
    return ::open_spiel::LoadGame("riftbound(deck1=" + rivenDeck() + ",deck2=" + kaisaDeck() +
                                  ",seed=" + std::to_string(seed) + ")");
}

const RiftboundState& rbOf(const ::open_spiel::State& s) {
    return static_cast<const RiftboundState&>(s);
}

const CardDB& dbOf(const ::open_spiel::Game& game) {
    return static_cast<const RiftboundGame&>(game).cardDb();
}

std::shared_ptr<const DeckPriorIndex> realPrior(const CardDB& db) {
    return DeckPriorIndex::shared(db, 0, "ALL", {tournamentRoot()});
}

PlayerId pidOf(::open_spiel::Player p) {
    return p == 0 ? PlayerId::Player1 : PlayerId::Player2;
}

/// Every hidden card of `observer`'s opponent that `observer` does not know,
/// rewritten in place: hand and deck cards to other spells, facedown cards to
/// other [Hidden] cards, rune-deck runes to other runes. Returns the count.
int mutateUnknown(GameState& g, PlayerId observer, const CardDB& db, std::mt19937_64& rng) {
    const GameState truth = g;
    const knowledge::GameKnowledgeView view(truth, observer);
    const PlayerId opp = opponent(observer);
    std::vector<CardDefId> spells, hidden, runes;
    for (const auto& [id, d] : db.all()) {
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
            becomeCard(g.getObject(id), db.get(now));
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

/// A digest of EVERY object of the position, hidden cards included.
uint64_t fullDigest(const GameState& s) {
    std::vector<GameObjectId> ids;
    for (const auto& [id, obj] : s.objects) ids.push_back(id);
    std::sort(ids.begin(), ids.end());
    uint64_t h = 1469598103934665603ull;
    auto mix = [&](uint64_t x) { h = (h ^ x) * 1099511628211ull; };
    for (auto id : ids) {
        const GameObject& o = s.getObject(id);
        mix(id.raw());
        mix(o.card_def_id.raw());
        mix(static_cast<uint64_t>(o.zone.get()));
    }
    return h;
}

/// A probe that would expose any leak: its value and prior are functions of
/// every card of the state it is handed, the opponent's hidden cards too.
class ProbeEvaluator : public ::open_spiel::algorithms::Evaluator {
public:
    std::vector<double> Evaluate(const ::open_spiel::State& state) override {
        ++evaluations;
        if (state.IsTerminal()) return state.Returns();
        const uint64_t h = fullDigest(rbOf(state).engineState());
        const double v = static_cast<double>(h % 2001) / 1000.0 - 1.0;
        return {v, -v};
    }
    ::open_spiel::ActionsAndProbs Prior(const ::open_spiel::State& state) override {
        ++priors;
        ::open_spiel::ActionsAndProbs out;
        if (state.IsTerminal()) return out;
        const uint64_t h = fullDigest(rbOf(state).engineState());
        const auto legal = state.LegalActions();
        double sum = 0.0;
        for (auto a : legal) {
            const double w = 1.0 + static_cast<double>((h ^ (static_cast<uint64_t>(a) *
                                                             0x9E3779B97F4A7C15ull)) % 97);
            out.emplace_back(a, w);
            sum += w;
        }
        for (auto& [a, p] : out) p /= sum;
        return out;
    }
    long evaluations = 0;
    long priors = 0;
};

/// Value 0 everywhere; the prior puts `heavy` on the largest (or smallest)
/// legal id and 1 on every other.
class SkewedPrior : public ::open_spiel::algorithms::Evaluator {
public:
    SkewedPrior(double heavy, bool favour_largest, bool all_zero = false)
        : heavy_(heavy), largest_(favour_largest), zero_(all_zero) {}
    std::vector<double> Evaluate(const ::open_spiel::State& state) override {
        if (state.IsTerminal()) return state.Returns();
        return {0.0, 0.0};
    }
    ::open_spiel::ActionsAndProbs Prior(const ::open_spiel::State& state) override {
        ::open_spiel::ActionsAndProbs out;
        const auto legal = state.LegalActions();
        if (legal.empty()) return out;
        const auto fav = largest_ ? legal.back() : legal.front();
        double sum = 0.0;
        for (auto a : legal) {
            const double w = zero_ ? 0.0 : (a == fav ? heavy_ : 1.0);
            out.emplace_back(a, w);
            sum += w;
        }
        if (sum > 0.0) for (auto& [a, p] : out) p /= sum;
        return out;
    }

private:
    double heavy_;
    bool largest_;
    bool zero_;
};

/// Decisions of a random game worth searching: more than one option, the
/// battlefields in play.
template <typename Fn>
void forEachDecision(const ::open_spiel::Game& game, uint64_t seed, int max_decisions,
                     Fn&& fn) {
    auto state = game.NewInitialState();
    std::mt19937_64 rng(seed);
    for (int n = 0; n < max_decisions && !state->IsTerminal(); ++n) {
        const auto legal = state->LegalActions();
        if (legal.empty()) break;
        const auto& rb = rbOf(*state);
        if (legal.size() > 1 && !rb.engineState().battlefields.empty()) {
            if (!fn(n, rb)) return;
        }
        std::uniform_int_distribution<size_t> pick(0, legal.size() - 1);
        state->ApplyAction(legal[pick(rng)]);
    }
}

bool sameSummary(const SearchSummary& a, const SearchSummary& b) {
    return a.searched == b.searched && a.chosen == b.chosen && a.visits == b.visits &&
           a.value == b.value && a.prior == b.prior && a.root_value == b.root_value &&
           a.simulations == b.simulations;
}

IsMctsSearchOptions puctOptions(int sims, double alpha = 0.3, double eps = 0.25) {
    IsMctsSearchOptions o;
    o.policy = SelectionPolicy::PUCT;
    o.c = 1.4;
    o.max_simulations = sims;
    o.root_player_keys = true;
    o.dirichlet_alpha = alpha;
    o.dirichlet_fraction = eps;
    return o;
}

SearchSummary searchOnce(const RiftboundState& root, PlayerId observer,
                         const std::vector<Intent>& live, const WorldSampler* sampler,
                         std::shared_ptr<::open_spiel::algorithms::Evaluator> evaluator,
                         const IsMctsSearchOptions& options, uint64_t seed,
                         long* violations = nullptr) {
    IsMctsSearch search(seed, std::move(evaluator), options);
    DeterminizedWorlds worlds(sampler, sampler != nullptr,
                              DeterminizedWorlds::OnViolation::Count);
    SearchSummary s = search.step(
        [&]() { return worlds.make(root, observer, search.rng()); }, live);
    if (violations) *violations += worlds.violations();
    return s;
}

// ─── IsMctsPuctLeakTest ────────────────────────────────────────────────────

/// The worlds of a search of `root` for `observer` as if the real position
/// had other hidden opponent cards: each world is the root with every card
/// `observer` does not know rewritten (`mutateUnknown`, the same rewrite in
/// every world) and then — `sampler` set — drawn by the sampler exactly as
/// `DeterminizedWorlds::make` draws it (sampler seed, then engine reseed,
/// both from the search RNG). Without a sampler (the perfect-world control)
/// the rewritten position itself is searched, its engine RNG reseeded with
/// `engine_seed`.
struct VariantWorlds {
    const RiftboundState& root;
    PlayerId observer;
    const CardDB& db;
    const WorldSampler* sampler;
    uint64_t mutation_seed;
    bool mutate;
    uint64_t engine_seed = 0;
    int changed = 0;

    std::unique_ptr<RiftboundState> make(std::mt19937_64& rng) {
        std::unique_ptr<RiftboundState> world(static_cast<RiftboundState*>(root.Clone().release()));
        const uint64_t draw_seed = sampler ? rng() : 0;
        const uint64_t reseed = sampler ? rng() : engine_seed;
        world->editHiddenInformation(
            [&](GameState& g) {
                if (mutate) {
                    std::mt19937_64 m(mutation_seed);
                    changed = mutateUnknown(g, observer, db, m);
                }
                if (sampler) {
                    std::mt19937_64 draw(draw_seed);
                    sampler->sample(g, observer, draw);
                }
            },
            reseed);
        return world;
    }
};

SearchSummary searchVariant(VariantWorlds& worlds, const std::vector<Intent>& live,
                            std::shared_ptr<::open_spiel::algorithms::Evaluator> evaluator,
                            const IsMctsSearchOptions& options, uint64_t seed) {
    IsMctsSearch search(seed, std::move(evaluator), options);
    return search.step([&]() { return worlds.make(search.rng()); }, live);
}

TEST(IsMctsPuctLeakTest, HiddenOpponentCardsDoNotChangeThePuctSearch) {
    auto game = loadTournamentGame(4242);
    ASSERT_NE(game, nullptr);
    const CardDB& db = dbOf(*game);
    // Two samplers (each with its own posterior cache), so the variant's
    // posterior is computed from its own evidence, not reused.
    const WorldSampler sampler(db, realPrior(db));
    const WorldSampler variant_sampler(db, realPrior(db));
    ASSERT_EQ(sampler.mode(), DeterminizerMode::Weighted);
    const auto& rb_game = static_cast<const RiftboundGame&>(*game);
    ASSERT_NE(sampler.prior()->find(rb_game.deck1().legend), nullptr);
    ASSERT_NE(sampler.prior()->find(rb_game.deck2().legend), nullptr);

    int compared = 0, mutated = 0, perfect_differs = 0;
    long violations = 0;
    for (uint64_t game_seed : {11ull, 12ull}) {
        forEachDecision(*game, game_seed, 400, [&](int n, const RiftboundState& rb) {
            if (n % 9 != 0) return true;
            const PlayerId observer = pidOf(rb.CurrentPlayer());
            const uint64_t s = game_seed * 100003 + static_cast<uint64_t>(n);
            const std::vector<Intent> live = rb.legalIntents();
            // Dirichlet noise on: it must be drawn from the search RNG only.
            const auto opts = puctOptions(24, 0.3, 0.25);
            // The production path (DeterminizedWorlds, checked) ...
            const SearchSummary a = searchOnce(rb, observer, live, &sampler,
                                               std::make_shared<ProbeEvaluator>(), opts, s,
                                               &violations);
            // ... against the same search as if every unknown opponent card
            // were another card.
            VariantWorlds variant{rb, observer, db, &variant_sampler, s ^ 0xABCDEFull, true};
            const SearchSummary b =
                searchVariant(variant, live, std::make_shared<ProbeEvaluator>(), opts, s);
            if (variant.changed == 0) return true;
            EXPECT_TRUE(sameSummary(a, b))
                << "decision " << n << ": the PUCT search depends on cards "
                << toString(observer) << " cannot see";
            EXPECT_EQ(a.prior.size(), live.size());
            double psum = 0.0;
            for (double p : a.prior) psum += p;
            EXPECT_NEAR(psum, 1.0, 1e-9);
            // Control: searching the real (rewritten) position, the same probe
            // does see the difference.
            VariantWorlds same{rb, observer, db, nullptr, s ^ 0xABCDEFull, false, s ^ 0x55};
            VariantWorlds other{rb, observer, db, nullptr, s ^ 0xABCDEFull, true, s ^ 0x55};
            const SearchSummary pa =
                searchVariant(same, live, std::make_shared<ProbeEvaluator>(), opts, s);
            const SearchSummary pb =
                searchVariant(other, live, std::make_shared<ProbeEvaluator>(), opts, s);
            if (!sameSummary(pa, pb)) ++perfect_differs;
            ++compared;
            mutated += variant.changed;
            return compared < 16;
        });
    }
    EXPECT_GE(compared, 8);
    EXPECT_EQ(violations, 0);
    EXPECT_GT(perfect_differs, 0) << "the probe evaluator must be able to see a leak";
    std::cout << "[ PUCT leak: " << compared << " decisions compared, " << mutated
              << " hidden cards mutated, perfect-world control differed at "
              << perfect_differs << " ]\n";
}

// ─── FeatureExtractorZeroLeakTest ──────────────────────────────────────────

TEST(FeatureExtractorZeroLeakTest, HiddenOpponentCardsDoNotChangeTheFeatures) {
    auto game = loadTournamentGame(777);
    ASSERT_NE(game, nullptr);
    const CardDB& db = dbOf(*game);
    int compared = 0, mutated = 0;
    for (uint64_t game_seed : {21ull, 22ull, 23ull}) {
        auto state = game->NewInitialState();
        std::mt19937_64 rng(game_seed);
        for (int n = 0; n < 1500 && !state->IsTerminal(); ++n) {
            const auto legal = state->LegalActions();
            if (legal.empty()) break;
            const GameState& truth = rbOf(*state).engineState();
            for (PlayerId observer : {PlayerId::Player1, PlayerId::Player2}) {
                GameState variant = truth;
                std::mt19937_64 m(game_seed * 7919 + static_cast<uint64_t>(n) * 2 +
                                  (observer == PlayerId::Player2 ? 1 : 0));
                const int changed = mutateUnknown(variant, observer, db, m);
                if (changed == 0) continue;
                const auto a = ml::extractStateFeatures(truth, observer, db);
                const auto b = ml::extractStateFeatures(variant, observer, db);
                ASSERT_EQ(a.size(), static_cast<size_t>(ml::kStateFeatureDim));
                if (a != b) {
                    size_t first = 0;
                    while (first < a.size() && a[first] == b[first]) ++first;
                    ADD_FAILURE() << "decision " << n << " (" << toString(observer)
                                  << "): feature " << first << " reads a hidden opponent card";
                    return;
                }
                ++compared;
                mutated += changed;
            }
            std::uniform_int_distribution<size_t> pick(0, legal.size() - 1);
            state->ApplyAction(legal[pick(rng)]);
        }
    }
    EXPECT_GT(compared, 300);
    std::cout << "[ feature zero-leak: " << compared << " (state, observer) pairs, " << mutated
              << " hidden cards mutated ]\n";
}

// ─── IsMctsPuctPriorTest ───────────────────────────────────────────────────

TEST(IsMctsPuctPriorTest, ASkewedPriorSteersVisitsAtALowBudget) {
    auto game = loadTournamentGame(99);
    ASSERT_NE(game, nullptr);
    const CardDB& db = dbOf(*game);
    const WorldSampler sampler(db, realPrior(db));
    constexpr int kSims = 8;
    int checked = 0;
    forEachDecision(*game, 31, 600, [&](int n, const RiftboundState& rb) {
        const std::vector<Intent> live = rb.legalIntents();
        if (live.size() < 3) return true;
        const PlayerId observer = pidOf(rb.CurrentPlayer());
        const uint64_t s = 5000 + static_cast<uint64_t>(n);
        const auto no_noise = puctOptions(kSims, 0.0, 0.0);
        for (bool largest : {true, false}) {
            const SearchSummary sum = searchOnce(rb, observer, live, &sampler,
                                                 std::make_shared<SkewedPrior>(60.0, largest),
                                                 no_noise, s);
            const int offered = static_cast<int>(
                std::count_if(sum.prior.begin(), sum.prior.end(), [](double p) { return p > 0; }));
            if (offered < 3) return true;
            const size_t fav = static_cast<size_t>(
                std::max_element(sum.prior.begin(), sum.prior.end()) - sum.prior.begin());
            EXPECT_GT(sum.prior[fav], 0.8) << "decision " << n;
            EXPECT_GE(sum.visits[fav], kSims - 1)
                << "decision " << n << ": the favoured action got " << sum.visits[fav]
                << " of " << kSims << " visits";
            EXPECT_EQ(sum.chosen, static_cast<int>(fav));
        }
        // A uniform prior spreads the same budget.
        const SearchSummary flat = searchOnce(rb, observer, live, &sampler,
                                              std::make_shared<SkewedPrior>(1.0, true),
                                              no_noise, s);
        EXPECT_LT(*std::max_element(flat.visits.begin(), flat.visits.end()), kSims - 1)
            << "decision " << n;
        // An all-zero prior falls back to uniform over the offered options.
        const SearchSummary zero = searchOnce(rb, observer, live, &sampler,
                                              std::make_shared<SkewedPrior>(1.0, true, true),
                                              no_noise, s);
        int zsum = 0;
        for (int v : zero.visits) zsum += v;
        EXPECT_EQ(zsum, kSims);
        EXPECT_EQ(zero.prior.size(), flat.prior.size());
        for (size_t i = 0; i < zero.prior.size() && i < flat.prior.size(); ++i)
            EXPECT_NEAR(zero.prior[i], flat.prior[i], 1e-12);
        // Dirichlet noise: a distribution, a function of the seed, and it moves
        // the prior.
        const auto noisy = puctOptions(kSims, 0.3, 0.25);
        const SearchSummary n1 = searchOnce(rb, observer, live, &sampler,
                                            std::make_shared<SkewedPrior>(60.0, true), noisy, s);
        const SearchSummary n2 = searchOnce(rb, observer, live, &sampler,
                                            std::make_shared<SkewedPrior>(60.0, true), noisy, s);
        const SearchSummary clean = searchOnce(rb, observer, live, &sampler,
                                               std::make_shared<SkewedPrior>(60.0, true),
                                               no_noise, s);
        EXPECT_TRUE(sameSummary(n1, n2));
        EXPECT_NE(n1.prior, clean.prior);
        double psum = 0.0;
        for (double p : n1.prior) psum += p;
        EXPECT_NEAR(psum, 1.0, 1e-9);
        // UCT (the agents' rule) reports no prior.
        IsMctsSearchOptions uct;
        uct.max_simulations = kSims;
        EXPECT_TRUE(searchOnce(rb, observer, live, &sampler,
                               std::make_shared<SkewedPrior>(60.0, true), uct, s)
                        .prior.empty());
        ++checked;
        return checked < 6;
    });
    EXPECT_GE(checked, 3);
}

/// Value 0 everywhere; the whole prior on the smallest legal id, no entry
/// for any other action (as a policy head that never saw them would give).
class FrontOnlyPrior : public ::open_spiel::algorithms::Evaluator {
public:
    std::vector<double> Evaluate(const ::open_spiel::State& state) override {
        if (state.IsTerminal()) return state.Returns();
        return {0.0, 0.0};
    }
    ::open_spiel::ActionsAndProbs Prior(const ::open_spiel::State& state) override {
        const auto legal = state.LegalActions();
        if (legal.empty()) return {};
        return {{legal.front(), 1.0}};
    }
};

/// Phase 4 follow-up: a live option without a prior on world_0 (the
/// evaluator gave none, or world_0 does not offer it) used to keep prior 0
/// and no Dirichlet noise for the whole search. It now gets the small fill
/// (0.05 / |eligible ∪ offered| before renormalisation) and takes noise like the rest.
TEST(IsMctsPuctPriorTest, LiveOptionsWithoutAWorld0PriorAreFilledAndNoised) {
    auto game = loadTournamentGame(99);
    ASSERT_NE(game, nullptr);
    const CardDB& db = dbOf(*game);
    const WorldSampler sampler(db, realPrior(db));
    constexpr int kSims = 8;
    constexpr double kFill = 0.05;
    int checked = 0, foreign_checked = 0;
    std::vector<Intent> earlier;   // a decision's options, for the next one
    forEachDecision(*game, 31, 600, [&](int n, const RiftboundState& rb) {
        const std::vector<Intent> live = rb.legalIntents();
        const std::vector<Intent> previous = earlier;
        earlier = live;
        if (live.size() < 3) return true;
        const PlayerId observer = pidOf(rb.CurrentPlayer());
        const uint64_t s = 7000 + static_cast<uint64_t>(n);
        const auto no_noise = puctOptions(kSims, 0.0, 0.0);
        const SearchSummary clean = searchOnce(rb, observer, live, &sampler,
                                               std::make_shared<FrontOnlyPrior>(), no_noise, s);
        EXPECT_EQ(clean.prior.size(), live.size());
        if (clean.prior.size() != live.size()) return false;
        const int m = static_cast<int>(std::count_if(clean.prior.begin(), clean.prior.end(),
                                                     [](double p) { return p > 0.0; }));
        if (m < 2) return true;   // one option worth searching: nothing to fill
        double psum = 0.0;
        for (double p : clean.prior) psum += p;
        EXPECT_NEAR(psum, 1.0, 1e-12) << "decision " << n;
        // One option holds the evaluator's prior; every other eligible one
        // has exactly the fill.
        const double total = 1.0 + kFill * (m - 1) / m;
        const double fill = (kFill / m) / total;
        int favoured = 0, filled = 0;
        for (double p : clean.prior) {
            if (p <= 0.0) continue;
            if (std::abs(p - 1.0 / total) < 1e-12) ++favoured;
            else if (std::abs(p - fill) < 1e-12) ++filled;
        }
        EXPECT_EQ(favoured, 1) << "decision " << n;
        EXPECT_EQ(filled, m - 1) << "decision " << n;
        int visited = 0;
        for (int v : clean.visits) visited += v;
        EXPECT_EQ(visited, kSims);

        // Dirichlet noise reaches every eligible option, the filled ones too,
        // and is a function of the seed.
        const auto noisy = puctOptions(kSims, 0.3, 0.25);
        const SearchSummary n1 = searchOnce(rb, observer, live, &sampler,
                                            std::make_shared<FrontOnlyPrior>(), noisy, s);
        const SearchSummary n2 = searchOnce(rb, observer, live, &sampler,
                                            std::make_shared<FrontOnlyPrior>(), noisy, s);
        EXPECT_TRUE(sameSummary(n1, n2));
        double nsum = 0.0;
        for (size_t i = 0; i < live.size(); ++i) {
            nsum += n1.prior[i];
            if (clean.prior[i] > 0.0) {
                EXPECT_GT(n1.prior[i], 0.0) << "decision " << n << " option " << i;
                EXPECT_NE(n1.prior[i], clean.prior[i]) << "decision " << n << " option " << i
                                                       << ": no noise";
            } else {
                EXPECT_EQ(n1.prior[i], 0.0) << "decision " << n << " option " << i;
            }
        }
        EXPECT_NEAR(nsum, 1.0, 1e-9);

        // A live option no world offers (an option of the previous decision
        // that is not legal now): when it is worth searching it gets the
        // fill and noise, never a visit, and the search is otherwise sound.
        Intent foreign;
        bool have_foreign = false;
        for (const Intent& i : previous) {
            if (std::find(live.begin(), live.end(), i) == live.end()) {
                foreign = i;
                have_foreign = true;
                break;
            }
        }
        if (have_foreign) {
            std::vector<Intent> wider = live;
            wider.push_back(foreign);
            const size_t fi = wider.size() - 1;
            const SearchSummary w = searchOnce(rb, observer, wider, &sampler,
                                               std::make_shared<FrontOnlyPrior>(), no_noise, s);
            EXPECT_EQ(w.prior.size(), wider.size());
            if (w.prior.size() != wider.size()) return false;
            EXPECT_EQ(w.visits[fi], 0) << "decision " << n;
            EXPECT_NE(w.chosen, static_cast<int>(fi));
            double wsum = 0.0;
            for (double p : w.prior) wsum += p;
            EXPECT_NEAR(wsum, 1.0, 1e-12);
            if (w.prior[fi] > 0.0) {
                const int wm = static_cast<int>(std::count_if(
                    w.prior.begin(), w.prior.end(), [](double p) { return p > 0.0; }));
                const double wfill = (kFill / wm) / (1.0 + kFill * (wm - 1) / wm);
                EXPECT_NEAR(w.prior[fi], wfill, 1e-12) << "decision " << n;
                const SearchSummary wn = searchOnce(rb, observer, wider, &sampler,
                                                    std::make_shared<FrontOnlyPrior>(), noisy, s);
                EXPECT_GT(wn.prior[fi], 0.0);
                EXPECT_NE(wn.prior[fi], w.prior[fi]) << "decision " << n << ": no noise";
                EXPECT_EQ(wn.visits[fi], 0);
                ++foreign_checked;
            }
        }
        ++checked;
        return checked < 8;
    });
    EXPECT_GE(checked, 3);
    std::cout << "[ root prior fill: " << checked << " decisions, " << foreign_checked
              << " with an option no world offers ]\n";
}

TEST(IsMctsPuctPriorTest, EvaluateAndPriorFallsBackToTwoCalls) {
    auto game = loadTournamentGame(5);
    auto state = game->NewInitialState();
    ProbeEvaluator probe;
    const ValueAndPrior vp = evaluateAndPrior(probe, *state);
    EXPECT_EQ(probe.evaluations, 1);
    EXPECT_EQ(probe.priors, 1);
    EXPECT_EQ(vp.value, probe.Evaluate(*state));
    EXPECT_EQ(vp.prior, probe.Prior(*state));
}

// ─── SelfPlayV3HonestAndDeterministicTest (no LibTorch) ────────────────────

TEST(SelfPlayV3HonestAndDeterministicTest, HeuristicBootstrapGameIsHonestAndRepeatable) {
    auto game = loadTournamentGame(2026);
    ASSERT_NE(game, nullptr);
    training::SelfPlayConfig cfg;
    cfg.mcts_sims = 8;
    cfg.max_decisions = 600;
    cfg.use_model = false;
    cfg.world = training::SelfPlayWorld::Sampled;
    cfg.det = DeterminizerMode::Weighted;
    cfg.check_worlds = true;
    cfg.det_roots = {tournamentRoot()};
    const training::SelfPlayWorker worker(dbOf(*game), cfg);
    ASSERT_EQ(worker.determinizerMode(), DeterminizerMode::Weighted);

    auto play = [&]() {
        std::mt19937 rng(424242);
        return worker.playGame(*game, std::make_shared<training::HeuristicValueEvaluator>(), rng);
    };
    const training::SelfPlayGameRecord a = play();
    const training::SelfPlayGameRecord b = play();

    EXPECT_GT(a.decisions, 20);
    EXPECT_GT(a.searched_decisions, 10);
    EXPECT_GT(a.worlds_checked, 0);
    EXPECT_EQ(a.worlds_checked, a.searched_decisions * cfg.mcts_sims);
    EXPECT_EQ(a.world_check_violations, 0);
    for (const auto& p : a.world_check_problems) ADD_FAILURE() << p;
    ASSERT_EQ(a.samples.size(), static_cast<size_t>(a.decisions));
    for (size_t i = 0; i < a.samples.size(); ++i) {
        const auto& s = a.samples[i];
        ASSERT_EQ(s.flat_state.size(), static_cast<size_t>(ml::kStateFeatureDim));
        ASSERT_EQ(s.policy_over_legal.size(), s.legal_actions.size());
        ASSERT_TRUE(std::is_sorted(s.legal_actions.begin(), s.legal_actions.end()));
        double sum = 0.0;
        for (float p : s.policy_over_legal) {
            EXPECT_GE(p, 0.0f);
            sum += p;
        }
        EXPECT_NEAR(sum, 1.0, 1e-5) << "tuple " << i;
        EXPECT_GE(s.value, -1.0f);
        EXPECT_LE(s.value, 1.0f);
        EXPECT_NE(std::find(s.legal_actions.begin(), s.legal_actions.end(),
                            a.actions_played[i]),
                  s.legal_actions.end());
    }
    // Bit-identical replay tuples for the same seed.
    ASSERT_EQ(a.samples.size(), b.samples.size());
    EXPECT_EQ(a.actions_played, b.actions_played);
    EXPECT_EQ(a.returns, b.returns);
    for (size_t i = 0; i < a.samples.size(); ++i) {
        EXPECT_EQ(a.samples[i].flat_state, b.samples[i].flat_state) << "tuple " << i;
        EXPECT_EQ(a.samples[i].legal_actions, b.samples[i].legal_actions) << "tuple " << i;
        EXPECT_EQ(a.samples[i].policy_over_legal, b.samples[i].policy_over_legal) << "tuple " << i;
        EXPECT_EQ(a.samples[i].value, b.samples[i].value) << "tuple " << i;
    }
    std::cout << "[ self-play (heuristic, det=weighted, sims=8): " << a.decisions
              << " decisions, " << a.searched_decisions << " searched, " << a.worlds_checked
              << " worlds checked, " << a.world_check_violations << " violations, exit="
              << a.exit_reason << " ]\n";
}

TEST(SelfPlayV3HonestAndDeterministicTest, ConfigStringsParse) {
    EXPECT_EQ(training::parseSelfPlayWorld("sampled"), training::SelfPlayWorld::Sampled);
    EXPECT_EQ(training::parseSelfPlayWorld("perfect"), training::SelfPlayWorld::Perfect);
    EXPECT_THROW(training::parseSelfPlayWorld("exact"), std::invalid_argument);
    EXPECT_EQ(training::parseDeterminizerMode("weighted"), DeterminizerMode::Weighted);
    EXPECT_EQ(training::parseDeterminizerMode("uniform"), DeterminizerMode::Uniform);
    EXPECT_THROW(training::parseDeterminizerMode("bayes"), std::invalid_argument);
    const training::SelfPlayConfig defaults;
    EXPECT_EQ(defaults.world, training::SelfPlayWorld::Sampled);
    EXPECT_EQ(defaults.det, DeterminizerMode::Weighted);
    EXPECT_EQ(defaults.det_region, "ALL");
    EXPECT_FALSE(defaults.check_worlds);
}

}  // namespace riftbound::test::ismcts_search
