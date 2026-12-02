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
//   IsMctsGumbel*                 SelectionPolicy::Gumbel: the same leak
//                                 test (pi', completed Q, g, candidates),
//                                 exactly 2 * sims + |U| RNG draws, the
//                                 Sequential-Halving budget with scripted
//                                 worlds that hide candidates, determinism,
//                                 gumbel_scale = 0, option validation.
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
#include "agents/gumbel.h"
#include "agents/ismcts_search.h"
#include "agents/search_agent_spec.h"
#include "core/game_state.h"
#include "engine/knowledge_tracker.h"
#include "ml/feature_extractor.h"
#include "rules/deck_model.h"
#include "training/heuristic_evaluator.h"
#include "training/self_play_game.h"

#include "open_spiel/spiel.h"

#include <algorithm>
#include <cmath>
#include <limits>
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
           a.simulations == b.simulations && a.improved_policy == b.improved_policy &&
           a.completed_q == b.completed_q && a.gumbel == b.gumbel &&
           a.considered == b.considered && a.root_value_hat == b.root_value_hat &&
           a.sh_misses == b.sh_misses && a.sh_reassigned == b.sh_reassigned;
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
        EXPECT_EQ(a.samples[i].skip_policy, b.samples[i].skip_policy) << "tuple " << i;
        EXPECT_EQ(a.samples[i].value, b.samples[i].value) << "tuple " << i;
    }
    std::cout << "[ self-play (heuristic, det=weighted, sims=8): " << a.decisions
              << " decisions, " << a.searched_decisions << " searched, " << a.worlds_checked
              << " worlds checked, " << a.world_check_violations << " violations, exit="
              << a.exit_reason << " ]\n";
}

TEST(SelfPlayV3HonestAndDeterministicTest, HeuristicGumbelGameIsHonestAndRepeatable) {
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
    cfg.select = SelectionPolicy::Gumbel;
    cfg.policy_target = training::PolicyTarget::Improved;
    cfg.gumbel_act = training::GumbelAct::SH;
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
    ASSERT_EQ(a.samples.size(), b.samples.size());
    EXPECT_EQ(a.actions_played, b.actions_played);
    EXPECT_EQ(a.returns, b.returns);
    for (size_t i = 0; i < a.samples.size(); ++i) {
        EXPECT_EQ(a.samples[i].flat_state, b.samples[i].flat_state) << "tuple " << i;
        EXPECT_EQ(a.samples[i].legal_actions, b.samples[i].legal_actions) << "tuple " << i;
        EXPECT_EQ(a.samples[i].policy_over_legal, b.samples[i].policy_over_legal) << "tuple " << i;
        EXPECT_EQ(a.samples[i].skip_policy, b.samples[i].skip_policy) << "tuple " << i;
        EXPECT_EQ(a.samples[i].value, b.samples[i].value) << "tuple " << i;
    }
    // S2 mask setting: off (the SelfPlayConfig default) marks nothing; on
    // marks exactly the forced / unsearched / chosen=-1 tuples and changes
    // nothing else about the game.
    int marked = 0;
    for (const auto& s : a.samples) EXPECT_FALSE(s.skip_policy);
    {
        training::SelfPlayConfig on_cfg = cfg;
        on_cfg.mask_uniform_policy = true;
        const training::SelfPlayWorker on_worker(dbOf(*game), on_cfg);
        std::mt19937 rng(424242);
        const training::SelfPlayGameRecord c =
            on_worker.playGame(*game, std::make_shared<training::HeuristicValueEvaluator>(), rng);
        ASSERT_EQ(c.samples.size(), a.samples.size());
        EXPECT_EQ(c.actions_played, a.actions_played);
        for (size_t i = 0; i < c.samples.size(); ++i) {
            EXPECT_EQ(c.samples[i].flat_state, a.samples[i].flat_state) << "tuple " << i;
            EXPECT_EQ(c.samples[i].policy_over_legal, a.samples[i].policy_over_legal)
                << "tuple " << i;
            EXPECT_EQ(c.samples[i].value, a.samples[i].value) << "tuple " << i;
            if (c.samples[i].skip_policy) ++marked;
        }
        EXPECT_GT(marked, 0);
        // Every unsearched tuple is marked; a searched one only on chosen=-1.
        EXPECT_GE(marked, c.decisions - c.searched_decisions);
        EXPECT_LE(marked, c.decisions);
    }
    std::cout << "[ self-play (heuristic Gumbel, target=improved, act=sh, sims=8): "
              << a.decisions << " decisions, " << a.searched_decisions << " searched, "
              << marked << " masked with policy_mask=on, "
              << a.worlds_checked << " worlds checked, " << a.world_check_violations
              << " violations, exit=" << a.exit_reason << " ]\n";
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
    EXPECT_EQ(defaults.select, SelectionPolicy::PUCT);
    EXPECT_EQ(defaults.policy_target, training::PolicyTarget::Visits);
    EXPECT_EQ(defaults.gumbel_act, training::GumbelAct::SH);
    EXPECT_EQ(defaults.gumbel_scale, 1.0);
    EXPECT_EQ(defaults.gumbel_m, 0);
    EXPECT_EQ(training::parsePolicyTarget("visits"), training::PolicyTarget::Visits);
    EXPECT_EQ(training::parsePolicyTarget("improved"), training::PolicyTarget::Improved);
    EXPECT_THROW(training::parsePolicyTarget("auto"), std::invalid_argument);
    EXPECT_EQ(training::resolvePolicyTarget(SelectionPolicy::PUCT, "auto"),
              training::PolicyTarget::Visits);
    EXPECT_EQ(training::resolvePolicyTarget(SelectionPolicy::Gumbel, "auto"),
              training::PolicyTarget::Improved);
    EXPECT_EQ(training::resolvePolicyTarget(SelectionPolicy::Gumbel, "visits"),
              training::PolicyTarget::Visits);
    EXPECT_THROW(training::resolvePolicyTarget(SelectionPolicy::PUCT, "improved"),
                 std::invalid_argument);
    EXPECT_EQ(training::parseGumbelAct("sh"), training::GumbelAct::SH);
    EXPECT_EQ(training::parseGumbelAct("temperature"), training::GumbelAct::Temperature);
    EXPECT_THROW(training::parseGumbelAct("argmax"), std::invalid_argument);
}

TEST(SelfPlayV3HonestAndDeterministicTest, LegalIndexAndPolicyFromMassAndChosenNone) {
    using training::legalIndexOfLiveChoice;
    using training::policyFromMass;
    using training::pickSelfPlayAction;
    const std::vector<int> ids{10, 30, 20};
    const std::vector<::open_spiel::Action> legal{10, 20, 30, 40};
    EXPECT_EQ(legalIndexOfLiveChoice(0, ids, legal), 0u);
    EXPECT_EQ(legalIndexOfLiveChoice(1, ids, legal), 2u);  // 30
    EXPECT_EQ(legalIndexOfLiveChoice(2, ids, legal), 1u);  // 20
    EXPECT_EQ(legalIndexOfLiveChoice(-1, ids, legal), legal.size());
    EXPECT_EQ(legalIndexOfLiveChoice(3, ids, legal), legal.size());
    EXPECT_EQ(legalIndexOfLiveChoice(0, std::vector<int>{99}, legal), legal.size());

    const auto p = policyFromMass({1.0, 1.0, 2.0});
    ASSERT_EQ(p.size(), 3u);
    EXPECT_NEAR(p[0], 0.25f, 1e-6);
    EXPECT_NEAR(p[1], 0.25f, 1e-6);
    EXPECT_NEAR(p[2], 0.50f, 1e-6);
    const auto u = policyFromMass({0.0, 0.0, 0.0});
    ASSERT_EQ(u.size(), 3u);
    EXPECT_NEAR(u[0], 1.0f / 3.0f, 1e-6);
    EXPECT_NEAR(u[1], 1.0f / 3.0f, 1e-6);
    EXPECT_NEAR(u[2], 1.0f / 3.0f, 1e-6);
    const auto nanp = policyFromMass({std::numeric_limits<double>::quiet_NaN(), -1.0, 0.0});
    ASSERT_EQ(nanp.size(), 3u);
    EXPECT_NEAR(nanp[0], 1.0f / 3.0f, 1e-6);

    training::SelfPlayConfig gumbel;
    gumbel.select = SelectionPolicy::Gumbel;
    gumbel.gumbel_act = training::GumbelAct::SH;
    SearchSummary none;
    none.chosen = -1;
    const std::vector<::open_spiel::Action> three{1, 2, 3};
    std::mt19937 rng_a(7), rng_b(7);
    const size_t a = pickSelfPlayAction(gumbel, /*searched=*/true, none, {}, three,
                                        {0, 0, 0}, 0, rng_a);
    const size_t b = pickSelfPlayAction(gumbel, true, none, {}, three, {0, 0, 0}, 0, rng_b);
    EXPECT_EQ(a, b);
    EXPECT_LT(a, three.size());
    // The fallback is a uniform draw, not legal[0]: many seeds shouldn't
    // all collapse to index 0.
    int nonzero = 0;
    for (int seed = 1; seed <= 64; ++seed) {
        std::mt19937 rng(static_cast<uint32_t>(seed));
        if (pickSelfPlayAction(gumbel, true, none, {}, three, {0, 0, 0}, 0, rng) != 0)
            ++nonzero;
    }
    EXPECT_GT(nonzero, 0);

    SearchSummary chosen;
    chosen.chosen = 1;  // live id 30 -> legal index 2
    std::mt19937 rng(1);
    EXPECT_EQ(pickSelfPlayAction(gumbel, true, chosen, ids, legal, {0, 0, 0, 0}, 0, rng),
              2u);

    // PUCT unsearched after the temperature drop still picks legal[0]
    // (first among equals) — defaults must not change.
    training::SelfPlayConfig puct;
    puct.temperature_drop_at_decision = 0;
    std::mt19937 rng_p(99);
    EXPECT_EQ(pickSelfPlayAction(puct, false, none, {}, three, {0, 0, 0}, 10, rng_p), 0u);
}

// ─── IsMctsGumbel* (Phase 5 PR A) ──────────────────────────────────────────

IsMctsSearchOptions gumbelOptions(int sims, int m = 0, double gscale = 1.0) {
    IsMctsSearchOptions o;
    o.policy = SelectionPolicy::Gumbel;
    o.c = 1.4;
    o.max_simulations = sims;
    o.root_player_keys = true;
    o.dirichlet_alpha = 0.0;
    o.dirichlet_fraction = 0.0;
    o.gumbel_m = m;
    o.gumbel_scale = gscale;
    return o;
}

int countPositive(const std::vector<double>& v) {
    return static_cast<int>(std::count_if(v.begin(), v.end(), [](double p) { return p > 0.0; }));
}

/// The invariants every Gumbel summary keeps.
void expectGumbelInvariants(const SearchSummary& s, const IsMctsSearchOptions& o, size_t live,
                            const std::string& where) {
    ASSERT_EQ(s.improved_policy.size(), live) << where;
    ASSERT_EQ(s.considered.size(), live) << where;
    ASSERT_EQ(s.gumbel.size(), live) << where;
    ASSERT_EQ(s.completed_q.size(), live) << where;
    EXPECT_EQ(s.simulations, o.max_simulations) << where;
    const int u = countPositive(s.prior);
    double psum = 0.0;
    for (double p : s.improved_policy) psum += p;
    if (u > 0) {
        EXPECT_NEAR(psum, 1.0, 1e-9) << where;
    }
    const int considered =
        static_cast<int>(std::count(s.considered.begin(), s.considered.end(), 1));
    EXPECT_EQ(considered, gumbelConsideredCount(o, u)) << where;
    int visits = 0, best = 0;
    for (size_t i = 0; i < live; ++i) {
        visits += s.visits[i];
        if (!s.considered[i]) {
            EXPECT_EQ(s.visits[i], 0) << where << " option " << i;
        }
        if (s.prior[i] <= 0.0) {
            EXPECT_EQ(s.improved_policy[i], 0.0) << where;
        }
        best = std::max(best, s.visits[i]);
    }
    EXPECT_LE(visits + s.sh_misses, o.max_simulations) << where;
    if (best > 0) {
        ASSERT_GE(s.chosen, 0) << where;
        EXPECT_TRUE(s.considered[static_cast<size_t>(s.chosen)]) << where;
        EXPECT_EQ(s.visits[static_cast<size_t>(s.chosen)], best)
            << where << ": the final action is not among the most visited";
    }
}

TEST(IsMctsGumbelLeakTest, HiddenOpponentCardsDoNotChangeTheGumbelSearch) {
    auto game = loadTournamentGame(4242);
    ASSERT_NE(game, nullptr);
    const CardDB& db = dbOf(*game);
    const WorldSampler weighted(db, realPrior(db));
    const WorldSampler weighted_variant(db, realPrior(db));
    const WorldSampler uniform(db);
    const WorldSampler uniform_variant(db);
    ASSERT_EQ(weighted.mode(), DeterminizerMode::Weighted);
    ASSERT_EQ(uniform.mode(), DeterminizerMode::Uniform);

    int compared = 0, mutated = 0, perfect_differs = 0;
    long violations = 0;
    for (int sims : {16, 50}) {
        for (bool use_weighted : {true, false}) {
            const WorldSampler& sampler = use_weighted ? weighted : uniform;
            const WorldSampler& variant_sampler = use_weighted ? weighted_variant : uniform_variant;
            int here = 0;
            for (uint64_t game_seed : {11ull, 12ull}) {
                forEachDecision(*game, game_seed, 400, [&](int n, const RiftboundState& rb) {
                    if (n % 9 != 0) return true;
                    const PlayerId observer = pidOf(rb.CurrentPlayer());
                    const uint64_t s = game_seed * 100003 + static_cast<uint64_t>(n) + sims;
                    const std::vector<Intent> live = rb.legalIntents();
                    const auto opts = gumbelOptions(sims);
                    const SearchSummary a = searchOnce(rb, observer, live, &sampler,
                                                       std::make_shared<ProbeEvaluator>(), opts,
                                                       s, &violations);
                    VariantWorlds variant{rb, observer, db, &variant_sampler, s ^ 0xABCDEFull,
                                          true};
                    const SearchSummary b = searchVariant(
                        variant, live, std::make_shared<ProbeEvaluator>(), opts, s);
                    if (variant.changed == 0) return true;
                    const std::string where = "sims " + std::to_string(sims) +
                                              (use_weighted ? " weighted" : " uniform") +
                                              " decision " + std::to_string(n);
                    EXPECT_TRUE(sameSummary(a, b))
                        << where << ": the Gumbel search depends on cards "
                        << toString(observer) << " cannot see";
                    expectGumbelInvariants(a, opts, live.size(), where);
                    VariantWorlds same{rb, observer, db, nullptr, s ^ 0xABCDEFull, false, s ^ 0x55};
                    VariantWorlds other{rb, observer, db, nullptr, s ^ 0xABCDEFull, true, s ^ 0x55};
                    const SearchSummary pa =
                        searchVariant(same, live, std::make_shared<ProbeEvaluator>(), opts, s);
                    const SearchSummary pb =
                        searchVariant(other, live, std::make_shared<ProbeEvaluator>(), opts, s);
                    if (!sameSummary(pa, pb)) ++perfect_differs;
                    ++compared;
                    ++here;
                    mutated += variant.changed;
                    return here < 6;
                });
            }
        }
    }
    EXPECT_GE(compared, 16);
    EXPECT_EQ(violations, 0);
    EXPECT_GT(perfect_differs, 0) << "the probe evaluator must be able to see a leak";
    std::cout << "[ Gumbel leak: " << compared << " decisions compared, " << mutated
              << " hidden cards mutated, perfect-world control differed at " << perfect_differs
              << " ]\n";
}

TEST(IsMctsGumbelSearchTest, DrawsExactlyTwoPerWorldPlusOnePerRootOption) {
    auto game = loadTournamentGame(99);
    ASSERT_NE(game, nullptr);
    const CardDB& db = dbOf(*game);
    const WorldSampler sampler(db, realPrior(db));
    int checked = 0;
    forEachDecision(*game, 31, 600, [&](int n, const RiftboundState& rb) {
        const std::vector<Intent> live = rb.legalIntents();
        if (live.size() < 3) return true;
        const PlayerId observer = pidOf(rb.CurrentPlayer());
        const uint64_t seed = 9000 + static_cast<uint64_t>(n);
        for (int sims : {16, 32}) {
            for (double gscale : {1.0, 0.0}) {
                for (bool sampled : {true, false}) {
                    const auto opts = gumbelOptions(sims, 0, gscale);
                    IsMctsSearch search(seed, std::make_shared<ProbeEvaluator>(), opts);
                    DeterminizedWorlds worlds(sampled ? &sampler : nullptr, sampled,
                                              DeterminizedWorlds::OnViolation::Count);
                    int made = 0;
                    const SearchSummary s = search.step(
                        [&]() {
                            ++made;
                            return worlds.make(rb, observer, search.rng());
                        },
                        live);
                    const std::string where = "decision " + std::to_string(n) + " sims " +
                                              std::to_string(sims) + " gscale " +
                                              std::to_string(gscale) +
                                              (sampled ? " sampled" : " perfect");
                    EXPECT_EQ(made, sims) << where;
                    const int u = countPositive(s.prior);
                    EXPECT_GT(u, 0) << where;
                    if (u <= 0) return false;
                    std::mt19937_64 reference(seed);
                    reference.discard(static_cast<unsigned long long>((sampled ? 2 * sims : 0) + u));
                    EXPECT_TRUE(search.rng() == reference)
                        << where << ": not exactly " << (sampled ? 2 * sims : 0) << " + " << u
                        << " draws";
                    expectGumbelInvariants(s, opts, live.size(), where);
                    int visits = 0;
                    for (int v : s.visits) visits += v;
                    EXPECT_EQ(visits + s.sh_misses, sims) << where;
                    EXPECT_EQ(s.sh_misses, 0) << where;
                    if (gscale == 0.0) {
                        for (double g : s.gumbel) EXPECT_EQ(g, 0.0) << where;
                    } else {
                        int noisy = 0;
                        for (double g : s.gumbel) noisy += g != 0.0;
                        EXPECT_EQ(noisy, u) << where;
                    }
                    EXPECT_TRUE(std::isfinite(s.root_value_hat)) << where;
                    // Same seed, same search.
                    IsMctsSearch again(seed, std::make_shared<ProbeEvaluator>(), opts);
                    DeterminizedWorlds worlds2(sampled ? &sampler : nullptr, sampled,
                                               DeterminizedWorlds::OnViolation::Count);
                    const SearchSummary s2 = again.step(
                        [&]() { return worlds2.make(rb, observer, again.rng()); }, live);
                    EXPECT_TRUE(sameSummary(s, s2)) << where;
                }
            }
        }
        ++checked;
        return checked < 4;
    });
    EXPECT_GE(checked, 3);
}

TEST(IsMctsGumbelSearchTest, NoNoiseMakesTheSearchIndependentOfTheSeed) {
    auto game = loadTournamentGame(99);
    ASSERT_NE(game, nullptr);
    int checked = 0, seeds_matter = 0;
    forEachDecision(*game, 31, 600, [&](int n, const RiftboundState& rb) {
        const std::vector<Intent> live = rb.legalIntents();
        if (live.size() < 3) return true;
        const PlayerId observer = pidOf(rb.CurrentPlayer());
        // Perfect worlds take no draw; with gumbel_scale = 0 the search is a
        // function of the position only.
        const SearchSummary a = searchOnce(rb, observer, live, nullptr,
                                           std::make_shared<ProbeEvaluator>(),
                                           gumbelOptions(16, 0, 0.0), 1);
        const SearchSummary b = searchOnce(rb, observer, live, nullptr,
                                           std::make_shared<ProbeEvaluator>(),
                                           gumbelOptions(16, 0, 0.0), 987654321);
        EXPECT_TRUE(sameSummary(a, b)) << "decision " << n;
        const SearchSummary c = searchOnce(rb, observer, live, nullptr,
                                           std::make_shared<ProbeEvaluator>(),
                                           gumbelOptions(16, 0, 1.0), 1);
        const SearchSummary d = searchOnce(rb, observer, live, nullptr,
                                           std::make_shared<ProbeEvaluator>(),
                                           gumbelOptions(16, 0, 1.0), 987654321);
        EXPECT_NE(c.gumbel, d.gumbel);
        if (!sameSummary(c, d)) ++seeds_matter;
        ++checked;
        return checked < 4;
    });
    EXPECT_GE(checked, 3);
    EXPECT_GT(seeds_matter, 0);
}

/// Per-rank visits of a stable ranking (SPEC §1.2 table).
std::vector<int> scheduledRankVisits(int m, int n) {
    const auto seq = gumbel::consideredVisitSequence(m, n);
    std::vector<int> visits(static_cast<size_t>(std::max(m, 1)), 0);
    for (int t : seq)
        for (auto& v : visits)
            if (v == t) { ++v; break; }
    return visits;
}

/// Value 0 everywhere, an even prior over every legal action.
class FlatZero : public ::open_spiel::algorithms::Evaluator {
public:
    std::vector<double> Evaluate(const ::open_spiel::State& state) override {
        if (state.IsTerminal()) return state.Returns();
        return {0.0, 0.0};
    }
    ::open_spiel::ActionsAndProbs Prior(const ::open_spiel::State& state) override {
        ::open_spiel::ActionsAndProbs out;
        const auto legal = state.LegalActions();
        for (auto a : legal) out.emplace_back(a, 1.0 / static_cast<double>(legal.size()));
        return out;
    }
};

TEST(IsMctsGumbelBudgetTest, VisitsFollowTheHalvingScheduleOnAStableRanking) {
    auto game = loadTournamentGame(99);
    ASSERT_NE(game, nullptr);
    int checked = 0, schedules = 0;
    forEachDecision(*game, 31, 600, [&](int n, const RiftboundState& rb) {
        const std::vector<Intent> live = rb.legalIntents();
        if (live.size() < 5) return true;
        const PlayerId observer = pidOf(rb.CurrentPlayer());
        for (int sims : {16, 32, 50}) {
            for (int m : {1, 2, 3, 4, 8, 16, 20}) {
                const auto opts = gumbelOptions(sims, m, 1.0);
                // Perfect worlds, every value 0: every Q is equal, so the
                // ranking is g + logit throughout and the visits are the
                // schedule's per-rank visits.
                const SearchSummary s = searchOnce(rb, observer, live, nullptr,
                                                   std::make_shared<FlatZero>(), opts,
                                                   777 + static_cast<uint64_t>(n));
                const std::string where = "decision " + std::to_string(n) + " sims " +
                                          std::to_string(sims) + " m " + std::to_string(m);
                expectGumbelInvariants(s, opts, live.size(), where);
                bool flat = true;
                for (size_t i = 0; i < live.size(); ++i)
                    if (s.visits[i] > 0 && s.value[i] != 0.0) flat = false;
                if (!flat) continue;   // a terminal line broke the tie
                int total = 0;
                std::vector<int> got;
                for (size_t i = 0; i < live.size(); ++i) {
                    total += s.visits[i];
                    if (s.considered[i]) got.push_back(s.visits[i]);
                }
                EXPECT_EQ(total, sims) << where;
                EXPECT_EQ(s.sh_misses, 0) << where;
                EXPECT_EQ(s.sh_reassigned, 0) << where;
                std::sort(got.rbegin(), got.rend());
                std::vector<int> want =
                    scheduledRankVisits(static_cast<int>(got.size()), sims);
                std::sort(want.rbegin(), want.rend());
                EXPECT_EQ(got, want) << where;
                ++schedules;
            }
        }
        ++checked;
        return checked < 3;
    });
    EXPECT_GE(checked, 2);
    EXPECT_GE(schedules, 30);
    std::cout << "[ Gumbel schedule: " << schedules << " (decision, sims, m) cells matched ]\n";
}

TEST(IsMctsGumbelBudgetTest, ACandidateNoWorldOffersIsReassignedNeverMissed) {
    auto game = loadTournamentGame(99);
    ASSERT_NE(game, nullptr);
    const CardDB& db = dbOf(*game);
    const WorldSampler sampler(db, realPrior(db));
    int checked = 0, reassigned = 0;
    std::vector<Intent> earlier;
    forEachDecision(*game, 31, 600, [&](int n, const RiftboundState& rb) {
        const std::vector<Intent> live = rb.legalIntents();
        const std::vector<Intent> previous = earlier;
        earlier = live;
        if (live.size() < 3) return true;
        std::vector<Intent> wider = live;
        for (const Intent& i : previous)
            if (std::find(live.begin(), live.end(), i) == live.end()) {
                wider.push_back(i);
                break;
            }
        if (wider.size() == live.size()) return true;
        const size_t fi = wider.size() - 1;
        const PlayerId observer = pidOf(rb.CurrentPlayer());
        for (int sims : {16, 32}) {
            // Every option of U is a candidate, the foreign one too.
            const auto opts = gumbelOptions(sims, 64, 1.0);
            const SearchSummary s = searchOnce(rb, observer, wider, &sampler,
                                               std::make_shared<ProbeEvaluator>(), opts,
                                               4242 + static_cast<uint64_t>(n));
            if (s.prior[fi] <= 0.0) return true;   // not worth searching: not in U
            const std::string where = "decision " + std::to_string(n) + " sims " +
                                      std::to_string(sims);
            expectGumbelInvariants(s, opts, wider.size(), where);
            EXPECT_TRUE(s.considered[fi]) << where;
            EXPECT_EQ(s.visits[fi], 0) << where;
            EXPECT_GT(s.sh_reassigned, 0) << where;
            EXPECT_EQ(s.sh_misses, 0) << where;
            int total = 0;
            for (int v : s.visits) total += v;
            EXPECT_EQ(total, sims) << where;
            EXPECT_NE(s.chosen, static_cast<int>(fi)) << where;
            reassigned += s.sh_reassigned;
        }
        ++checked;
        return checked < 4;
    });
    EXPECT_GE(checked, 2);
    std::cout << "[ Gumbel hidden candidate: " << checked << " decisions, " << reassigned
              << " reassignments, 0 misses ]\n";
}

/// One world (simulation 3) offers none of the root's candidates. The
/// schedule index is ΣN, so that miss does not drop or starve the
/// candidate: later worlds still spend the remaining budget on it.
TEST(IsMctsGumbelBudgetTest, AMissDoesNotStarveACandidate) {
    auto game = loadTournamentGame(99);
    ASSERT_NE(game, nullptr);
    std::vector<std::unique_ptr<::open_spiel::State>> kept;
    forEachDecision(*game, 31, 600, [&](int, const RiftboundState& rb) {
        kept.push_back(rb.Clone());
        return kept.size() < 300;
    });
    int checked = 0;
    for (size_t r = 0; r < kept.size() && checked < 3; ++r) {
        const auto& root = rbOf(*kept[r]);
        const std::vector<Intent> mine = root.legalIntents();
        if (mine.size() < 3) continue;
        const RiftboundState* other = nullptr;
        for (size_t o = r + 1; o < kept.size() && !other; ++o) {
            const auto& cand = rbOf(*kept[o]);
            if (cand.CurrentPlayer() != root.CurrentPlayer()) continue;
            bool disjoint = true;
            for (const Intent& i : cand.legalIntents())
                if (std::find(mine.begin(), mine.end(), i) != mine.end()) disjoint = false;
            if (disjoint) other = &cand;
        }
        if (!other) continue;
        // Include the other decision's options in `live` so the bad world
        // offers something (those options) and the empty-offer early return
        // does not fire. They are not Gumbel candidates (fill prior only),
        // so simulation 3 is a miss, not a reassignment.
        std::vector<Intent> live = mine;
        for (const Intent& i : other->legalIntents()) live.push_back(i);
        for (int sims : {16, 32}) {
            for (int m : {1, 2, 4}) {
                if (m > static_cast<int>(mine.size())) continue;
                const auto opts = gumbelOptions(sims, m, 0.0);
                IsMctsSearch search(55, std::make_shared<ProbeEvaluator>(), opts);
                int made = 0;
                const SearchSummary s = search.step(
                    [&]() -> std::unique_ptr<RiftboundState> {
                        const RiftboundState& from = made++ == 3 ? *other : root;
                        return std::unique_ptr<RiftboundState>(
                            static_cast<RiftboundState*>(from.Clone().release()));
                    },
                    live);
                const std::string where = "root " + std::to_string(r) + " sims " +
                                          std::to_string(sims) + " m " + std::to_string(m);
                EXPECT_EQ(made, sims) << where;
                expectGumbelInvariants(s, opts, live.size(), where);
                for (size_t i = mine.size(); i < live.size(); ++i)
                    EXPECT_FALSE(s.considered[i]) << where;
                // One miss, then the remaining budget is spent: no cascade.
                EXPECT_EQ(s.sh_misses, 1) << where;
                EXPECT_EQ(s.sh_reassigned, 0) << where;
                int total = 0, best = 0;
                for (int v : s.visits) {
                    total += v;
                    best = std::max(best, v);
                }
                EXPECT_EQ(total + s.sh_misses, sims) << where;
                EXPECT_EQ(total, sims - 1) << where;
                if (m == 1) {
                    EXPECT_EQ(best, sims - 1)
                        << where << ": the sole candidate was starved after the miss";
                } else {
                    EXPECT_GE(best, 1) << where;
                }
            }
        }
        ++checked;
    }
    EXPECT_GE(checked, 1);
    std::cout << "[ Gumbel miss does not starve: " << checked
              << " roots, 1 miss then remaining budget spent ]\n";
}

/// Alternating worlds over QA's decision pair 8/19 (Riven vs Kai'Sa, game
/// seed 99, walk seed 31, first 300 searched decisions): A and B are the
/// same player's decisions, they share some options, and at least one of
/// A's options is missing from B. Worlds are A, B, A, B, ... so that
/// option is offered only every other world.
TEST(IsMctsGumbelBudgetTest, AlternatingWorldsOverAnOverlappingDecisionPair) {
    auto game = loadTournamentGame(99);
    ASSERT_NE(game, nullptr);
    std::vector<std::unique_ptr<::open_spiel::State>> kept;
    forEachDecision(*game, 31, 600, [&](int, const RiftboundState& rb) {
        kept.push_back(rb.Clone());
        return kept.size() < 300;
    });
    ASSERT_GT(kept.size(), 19u);
    // QA's four overlapping pairs were 4/17, 5/31, 8/19, 9/22. Pair 8/19
    // is the one the report used to show a lagging candidate (offered
    // only in A) under the old schedule index.
    constexpr size_t kA = 8, kB = 19;
    const auto& A = rbOf(*kept[kA]);
    const auto& B = rbOf(*kept[kB]);
    ASSERT_EQ(A.CurrentPlayer(), B.CurrentPlayer()) << "pair 8/19 is no longer the same player";
    const std::vector<Intent> ia = A.legalIntents();
    const std::vector<Intent> ib = B.legalIntents();
    std::vector<char> inB(ia.size(), 0);
    int common = 0, onlyA = 0;
    for (size_t i = 0; i < ia.size(); ++i) {
        inB[i] = std::find(ib.begin(), ib.end(), ia[i]) != ib.end();
        common += inB[i] ? 1 : 0;
        onlyA += inB[i] ? 0 : 1;
    }
    ASSERT_GE(common, 2) << "pair 8/19 no longer overlaps";
    ASSERT_GE(onlyA, 1) << "pair 8/19 no longer hides an option of A";
    ASSERT_LT(common, static_cast<int>(ia.size()));
    ASSERT_LT(common, static_cast<int>(ib.size()));

    int cells = 0;
    for (int sims : {16, 32}) {
        for (int m : {1, 2, 4}) {
            const auto opts = gumbelOptions(sims, m, 0.0);
            IsMctsSearch search(77, std::make_shared<ProbeEvaluator>(), opts);
            int made = 0;
            const SearchSummary s = search.step(
                [&]() -> std::unique_ptr<RiftboundState> {
                    const RiftboundState& from = (made++ % 2 == 0) ? A : B;
                    return std::unique_ptr<RiftboundState>(
                        static_cast<RiftboundState*>(from.Clone().release()));
                },
                ia);
            const std::string where = "pair 8/19 sims " + std::to_string(sims) +
                                      " m " + std::to_string(m);
            EXPECT_EQ(made, sims) << where;
            expectGumbelInvariants(s, opts, ia.size(), where);
            int total = 0, hidden_considered = 0, hidden_visits = 0;
            for (size_t i = 0; i < ia.size(); ++i) {
                total += s.visits[i];
                if (s.considered[i] && !inB[i]) {
                    ++hidden_considered;
                    hidden_visits += s.visits[i];
                }
            }
            EXPECT_EQ(total + s.sh_misses, sims) << where;
            if (m >= static_cast<int>(ia.size())) {
                // Every option of A is a candidate, including those B hides.
                EXPECT_GE(hidden_considered, 1) << where;
                // QA fix (b): a lagging survivor offered only in A must still
                // get visits (before the fix: 0 of 16 and 0 of 32).
                EXPECT_GE(hidden_visits, 1)
                    << where << ": A-only candidate dropped (fix b)";
            }
            // A miss must not cascade: later A worlds still spend budget.
            if (s.sh_misses > 0) {
                EXPECT_EQ(total, sims - s.sh_misses) << where;
                EXPECT_GE(total, 1) << where << ": starved after a miss";
            }
            ++cells;
            std::cout << "[ Gumbel alternating 8/19 sims=" << sims << " m=" << m
                      << " misses=" << s.sh_misses << " reassigned=" << s.sh_reassigned
                      << " sumN=" << total << " hidden_cand=" << hidden_considered
                      << " hidden_visits=" << hidden_visits << " ]\n";
        }
    }
    EXPECT_EQ(cells, 6);
}

/// S1: catch-up is restricted to the frozen survivor set from the cut, so
/// an eliminated candidate cannot receive a visit after a later score flip
/// would have ranked it back into the current top-S.
TEST(IsMctsGumbelBudgetTest, EliminatedCandidateNeverGetsAVisitAfterElimination) {
    // A 4-candidate, 16-sim schedule: t=0,1 (S=4) then t=2..5 (S=2).
    // After the cut, survivors {0,1} have 3 visits and the eliminated
    // {2,3} have 2. Scores then flip so 2 and 3 are the current top-2, and
    // only they are offered (N == t finds no one). Catch-up must miss
    // rather than revive 2 or 3 — without the freeze it would visit them.
    const std::vector<int> considered{0, 1, 2, 3};
    const auto seq = gumbel::consideredVisitSequence(4, 16);
    ASSERT_EQ(seq.size(), 16u);
    const int t_cut = seq[8];  // first post-cut target (2)
    EXPECT_EQ(std::count(seq.begin(), seq.end(), t_cut), 2);
    EXPECT_EQ(std::count(seq.begin(), seq.end(), 0), 4);
    EXPECT_EQ(std::count(seq.begin(), seq.end(), 1), 4);

    const std::map<int, double> at_cut{{0, 4.0}, {1, 3.0}, {2, 2.0}, {3, 1.0}};
    const auto phase0 = gumbelHalvingSurvivors(considered, {}, 4, at_cut);
    ASSERT_EQ(phase0, considered);
    const auto survivors = gumbelHalvingSurvivors(considered, phase0, 2, at_cut);
    EXPECT_EQ(survivors, (std::vector<int>{0, 1}));

    // After the two t=2 visits, scores flip: eliminated now outrank everyone.
    const std::map<int, double> flipped{{0, 0.0}, {1, 0.5}, {2, 9.0}, {3, 8.0}};
    const std::map<int, int> visits{{0, 3}, {1, 3}, {2, 2}, {3, 2}};
    const std::map<int, ::open_spiel::Action> only_elim{{2, 2}, {3, 3}};
    const int t = 3;
    // Re-ranking all considered by the flipped scores would pick 2 or 3
    // (N=2 < 3, offered, current top-S). The frozen set must not.
    const auto naive = gumbelHalvingSurvivors(considered, {}, 2, flipped);
    EXPECT_EQ(naive, (std::vector<int>{2, 3})) << "the fixture no longer flips the top-S";
    EXPECT_GE(gumbelCatchUpCandidate(naive, only_elim, visits, t, flipped), 2)
        << "naive catch-up should revive an eliminated candidate";

    const int pick = gumbelCatchUpCandidate(survivors, only_elim, visits, t, flipped);
    EXPECT_EQ(pick, -1) << "catch-up revived eliminated live index " << pick;

    // A lagging frozen survivor is still eligible (the point of fix (b)).
    const std::map<int, int> lag{{0, 2}, {1, 3}, {2, 2}, {3, 2}};
    const std::map<int, ::open_spiel::Action> offers_lag{{0, 0}, {2, 2}, {3, 3}};
    EXPECT_EQ(gumbelCatchUpCandidate(survivors, offers_lag, lag, t, flipped), 0);

    // Re-ranking the frozen pool by the flipped scores may reorder it, but
    // it cannot admit 2 or 3. (selectRootGumbel does not re-rank when S is
    // unchanged; this guards the helper.)
    const auto frozen = gumbelHalvingSurvivors(considered, survivors, 2, flipped);
    ASSERT_EQ(frozen.size(), 2u);
    EXPECT_NE(std::find(frozen.begin(), frozen.end(), 0), frozen.end());
    EXPECT_NE(std::find(frozen.begin(), frozen.end(), 1), frozen.end());
}

TEST(IsMctsGumbelSearchTest, NonRootPuctAblationAndOptionChecks) {
    auto game = loadTournamentGame(99);
    ASSERT_NE(game, nullptr);
    const CardDB& db = dbOf(*game);
    const WorldSampler sampler(db, realPrior(db));
    int checked = 0;
    forEachDecision(*game, 31, 600, [&](int n, const RiftboundState& rb) {
        const std::vector<Intent> live = rb.legalIntents();
        if (live.size() < 3) return true;
        auto opts = gumbelOptions(24);
        opts.gumbel_nonroot = GumbelNonRoot::Puct;
        const SearchSummary s = searchOnce(rb, pidOf(rb.CurrentPlayer()), live, &sampler,
                                           std::make_shared<ProbeEvaluator>(), opts,
                                           31337 + static_cast<uint64_t>(n));
        expectGumbelInvariants(s, opts, live.size(), "decision " + std::to_string(n));
        ++checked;
        return checked < 3;
    });
    EXPECT_GE(checked, 2);

    auto ev = std::make_shared<ProbeEvaluator>();
    auto with = [](auto edit) {
        auto o = gumbelOptions(16);
        edit(o);
        return o;
    };
    EXPECT_THROW(IsMctsSearch(1, ev, with([](auto& o) { o.dirichlet_fraction = 0.25; o.dirichlet_alpha = 0.3; })),
                 std::invalid_argument);
    EXPECT_THROW(IsMctsSearch(1, ev, with([](auto& o) {
                     o.dirichlet_fraction = std::numeric_limits<double>::quiet_NaN();
                 })),
                 std::invalid_argument);
    EXPECT_THROW(IsMctsSearch(1, ev, with([](auto& o) { o.gumbel_m = -1; })), std::invalid_argument);
    EXPECT_THROW(IsMctsSearch(1, ev, with([](auto& o) { o.gumbel_c_visit = -1; })),
                 std::invalid_argument);
    EXPECT_THROW(IsMctsSearch(1, ev, with([](auto& o) { o.gumbel_c_scale = -0.1; })),
                 std::invalid_argument);
    EXPECT_THROW(IsMctsSearch(1, ev, with([](auto& o) { o.gumbel_scale = -1; })),
                 std::invalid_argument);
    EXPECT_NO_THROW(IsMctsSearch(1, ev, with([](auto& o) { o.gumbel_scale = 0; })));
    // PUCT keeps its Dirichlet noise.
    EXPECT_NO_THROW(IsMctsSearch(1, ev, puctOptions(16)));

    EXPECT_EQ(parseSelectionPolicy("uct"), SelectionPolicy::UCT);
    EXPECT_EQ(parseSelectionPolicy("puct"), SelectionPolicy::PUCT);
    EXPECT_EQ(parseSelectionPolicy("gumbel"), SelectionPolicy::Gumbel);
    EXPECT_THROW(parseSelectionPolicy("Gumbel"), std::invalid_argument);
    EXPECT_STREQ(toString(SelectionPolicy::Gumbel), "gumbel");
    EXPECT_STREQ(toString(SelectionPolicy::PUCT), "puct");
    EXPECT_STREQ(toString(SelectionPolicy::UCT), "uct");
    EXPECT_EQ(parseGumbelNonRoot("deterministic"), GumbelNonRoot::Deterministic);
    EXPECT_EQ(parseGumbelNonRoot("puct"), GumbelNonRoot::Puct);
    EXPECT_THROW(parseGumbelNonRoot("uct"), std::invalid_argument);

    // JT Q1: m = min(16, sims / 2) by default, capped at the options.
    EXPECT_EQ(gumbelConsideredLimit(gumbelOptions(16)), 8);
    EXPECT_EQ(gumbelConsideredLimit(gumbelOptions(50)), 16);
    EXPECT_EQ(gumbelConsideredLimit(gumbelOptions(1)), 1);
    EXPECT_EQ(gumbelConsideredCount(gumbelOptions(50), 5), 5);
    EXPECT_EQ(gumbelConsideredLimit(gumbelOptions(16, 16)), 16);   // explicit m wins
    // Defaults do not change: UCT for IsMctsSearchOptions, PUCT for self-play.
    EXPECT_EQ(IsMctsSearchOptions{}.policy, SelectionPolicy::UCT);
    EXPECT_EQ(IsMctsSearchOptions{}.gumbel_m, 0);
    EXPECT_EQ(IsMctsSearchOptions{}.gumbel_c_visit, 50.0);
    EXPECT_EQ(IsMctsSearchOptions{}.gumbel_c_scale, 1.0);
    EXPECT_EQ(IsMctsSearchOptions{}.gumbel_scale, 1.0);
}

TEST(SearchAgentSpecParse, SelectCAndGumbelKeys) {
    SearchAgentSpec spec = parseSearchAgentSpec("alpha");
    EXPECT_EQ(spec.select, "uct");
    EXPECT_FALSE(spec.select_set);
    EXPECT_DOUBLE_EQ(spec.c, kDefaultAgentC);
    EXPECT_DOUBLE_EQ(spec.gumbel_scale, 0.0);
    EXPECT_TRUE(spec.model.empty());

    spec = parseSearchAgentSpec("alpha:sims=16,select=gumbel,det=weighted");
    EXPECT_EQ(spec.select, "gumbel");
    EXPECT_EQ(spec.sims, 16);
    EXPECT_DOUBLE_EQ(spec.gumbel_scale, 0.0);

    spec = parseSearchAgentSpec(
        "ismcts:sims=32,select=gumbel,c=1.5,m=8,c_visit=40,c_scale=0.1,gscale=1,nonroot=puct");
    EXPECT_EQ(spec.select, "gumbel");
    EXPECT_DOUBLE_EQ(spec.c, 1.5);
    EXPECT_EQ(spec.gumbel_m, 8);
    EXPECT_DOUBLE_EQ(spec.gumbel_c_visit, 40.0);
    EXPECT_DOUBLE_EQ(spec.gumbel_c_scale, 0.1);
    EXPECT_DOUBLE_EQ(spec.gumbel_scale, 1.0);
    EXPECT_EQ(spec.gumbel_nonroot, "puct");

    spec = parseSearchAgentSpec("alpha:select=puct,c=3,model=/tmp/ckpt.pt");
    EXPECT_EQ(spec.select, "puct");
    EXPECT_EQ(spec.model, "/tmp/ckpt.pt");

    EXPECT_EQ(expandSearchAgentAlias("ismcts:100"), "ismcts:sims=100");
    EXPECT_EQ(expandSearchAgentAlias("ismcts-perfect:50"), "ismcts:sims=50,world=perfect");
    EXPECT_EQ(expandSearchAgentAlias("mcts:20"), "mcts:sims=20");
    EXPECT_EQ(appendSearchSelect("alpha:sims=25", "gumbel"), "alpha:sims=25,select=gumbel");
    EXPECT_EQ(appendSearchSelect("alpha:sims=25,select=puct", "gumbel"),
              "alpha:sims=25,select=puct");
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

/// The opponent's Chosen Champion as `observer` sees it before a redraw:
/// its object, its card def, and whether it is floating (identity known,
/// slot not: in Hand, MainDeck or Facedown).
struct FloatingChampion {
    GameObjectId object = kInvalidId;
    CardDefId def = kInvalidId;
    bool floating = false;
};

FloatingChampion floatingChampion(const GameState& g, PlayerId observer) {
    FloatingChampion f;
    const PlayerId opp = opponent(observer);
    f.object = g.player(opp).chosen_champion;
    if (f.object == kInvalidId || !g.objectExists(f.object)) return f;
    const knowledge::GameKnowledgeView view(g, observer);
    const CardKnowledge k = view.about(f.object);
    const ZoneType z = g.getObject(f.object).zone.get();
    f.floating = k.identity_known && !k.zone_confirmed &&
                 (z == ZoneType::Hand || z == ZoneType::MainDeck ||
                  z == ZoneType::FacedownZone);
    f.def = g.getObject(f.object).card_def_id;
    return f;
}

/// Counts of one corrected alt construction. `pointer_checks` is the number
/// of redraws of a floating champion; `pointer_stale` is how many of them
/// left `chosen_champion` on an object that no longer holds the champion
/// card (the #60 bug: the card moved and the pointer did not follow).
struct ChampionPointerCounts {
    int moves = 0;
    int pointer_checks = 0;
    int pointer_stale = 0;
};

/// After a redraw that started from `before`, check that the opponent's
/// Chosen Champion pointer still names an object holding the champion card.
void checkChampionPointer(const GameState& g, PlayerId observer,
                          const FloatingChampion& before, ChampionPointerCounts& c) {
    if (!before.floating) return;
    ++c.pointer_checks;
    const GameObjectId now = g.player(opponent(observer)).chosen_champion;
    if (now == kInvalidId || !g.objectExists(now) ||
        g.getObject(now).card_def_id != before.def) {
        ++c.pointer_stale;
    }
    // The card moved if the original object no longer holds that def
    // (the pointer may have followed it).
    if (!g.objectExists(before.object) ||
        g.getObject(before.object).card_def_id != before.def) {
        ++c.moves;
    }
}

/// QA's corrected alt construction (REPORT.md, altDraw in qa_sp59_f1.cpp):
/// redraw hidden cards with WorldSampler::sample. With the Chosen-Champion
/// pointer fix (#60) the pointer follows a floating champion to its new
/// object, as it does in every real truth, so the two positions are in the
/// same information set. Without the fix the pointer is left on whatever
/// card now sits in the old slot, which checkChampionPointer reports.
void altDrawCorrected(GameState& g, PlayerId observer, const WorldSampler& drawer,
                      std::mt19937_64& rng, ChampionPointerCounts& c) {
    const FloatingChampion before = floatingChampion(g, observer);
    drawer.sample(g, observer, rng);
    checkChampionPointer(g, observer, before, c);
}

/// Worlds of a search of `root` as if the real position were a corrected
/// alt draw T' (fixed `alt_seed`), then sampled as DeterminizedWorlds::make
/// does. T' is built on each clone of the live root, never cloned itself
/// (editHiddenInformation states cannot be cloned at some decisions).
/// Both redraws (T' and the search world) check the champion pointer.
struct CorrectedAltWorlds {
    const RiftboundState& root;
    PlayerId observer;
    const WorldSampler& drawer;
    uint64_t alt_seed;
    ChampionPointerCounts counts;
    int champ_moves = 0;  // T' relocations, counted once per search
    bool counted = false;

    std::unique_ptr<RiftboundState> make(std::mt19937_64& rng) {
        std::unique_ptr<RiftboundState> world(
            static_cast<RiftboundState*>(root.Clone().release()));
        const uint64_t draw_seed = rng();
        const uint64_t reseed = rng();
        world->editHiddenInformation(
            [&](GameState& g) {
                std::mt19937_64 a(alt_seed);
                const int moves_before = counts.moves;
                altDrawCorrected(g, observer, drawer, a, counts);
                if (!counted) {
                    champ_moves += counts.moves - moves_before;
                    counted = true;
                }
                std::mt19937_64 draw(draw_seed);
                const FloatingChampion before = floatingChampion(g, observer);
                drawer.sample(g, observer, draw);
                ChampionPointerCounts ignore_moves;
                checkChampionPointer(g, observer, before, ignore_moves);
                counts.pointer_checks += ignore_moves.pointer_checks;
                counts.pointer_stale += ignore_moves.pointer_stale;
            },
            reseed);
        return world;
    }
};

TEST(SelfPlayV3HonestAndDeterministicTest, GumbelTeemoLeakUsesCorrectedChampionPointer) {
    // P1 Fiora vs P2 Teemo: Teemo's champion can return to hand and become
    // a floating (identity known, slot not) Chosen Champion. The self-play
    // Gumbel leak test of spec §6.1, built QA's corrected way.
    const std::string d1 = repoRoot() + "/decks/fiora.txt";
    const std::string d2 = repoRoot() + "/decks/teemo.txt";
    auto ev = std::make_shared<training::HeuristicValueEvaluator>();
    IsMctsSearchOptions opts;
    opts.policy = SelectionPolicy::Gumbel;
    opts.max_simulations = 8;
    opts.gumbel_scale = 1.0;
    opts.root_player_keys = true;
    opts.dirichlet_fraction = 0.0;

    int compared = 0, differ = 0, champ_moves = 0, decisions_all = 0;
    int pointer_checks = 0, pointer_stale = 0;
    const int kMaxDecisions = 250;
    for (int game_seed : {11, 13, 17, 19, 23}) {
        if (champ_moves > 0 && compared > 10) break;
        auto game = ::open_spiel::LoadGame("riftbound(deck1=" + d1 + ",deck2=" + d2 +
                                          ",seed=" + std::to_string(game_seed) + ")");
        ASSERT_NE(game, nullptr);
        const CardDB& db = dbOf(*game);
        const WorldSampler drawer(db, DeckPriorIndex::shared(db, 0, "ALL", {tournamentRoot()}));
        ASSERT_EQ(drawer.mode(), DeterminizerMode::Weighted);

        auto state = game->NewInitialState();
        int decisions = 0;
        while (!state->IsTerminal() && decisions < kMaxDecisions) {
            const auto legal = state->LegalActions();
            if (legal.empty()) break;
            const auto& rb = rbOf(*state);
            const std::vector<Intent> live = rb.legalIntents();
            const bool searchable = legal.size() > 1 && live.size() > 1 &&
                                    !rb.engineState().battlefields.empty();
            int pick = 0;
            if (searchable) {
                const PlayerId pid = pidOf(state->CurrentPlayer());
                const uint64_t seed = 424242 + static_cast<uint64_t>(game_seed) * 1000 +
                                      static_cast<uint64_t>(decisions) * 17;
                DeterminizedWorlds worlds(&drawer, /*check=*/true);
                IsMctsSearch search(seed, ev, opts);
                const SearchSummary truth = search.step(
                    [&]() { return worlds.make(rb, pid, search.rng()); }, live);

                CorrectedAltWorlds alt{rb, pid, drawer, 0xC0FFEEULL ^ seed, {}, 0, false};
                IsMctsSearch alt_search(seed, ev, opts);
                const SearchSummary variant = alt_search.step(
                    [&]() { return alt.make(alt_search.rng()); }, live);
                champ_moves += alt.champ_moves;
                pointer_checks += alt.counts.pointer_checks;
                pointer_stale += alt.counts.pointer_stale;

                ++compared;
                if (truth.chosen != variant.chosen ||
                    truth.improved_policy != variant.improved_policy ||
                    truth.visits != variant.visits ||
                    truth.completed_q != variant.completed_q ||
                    truth.considered != variant.considered ||
                    truth.gumbel != variant.gumbel) {
                    ++differ;
                }
                EXPECT_EQ(worlds.violations(), 0);
                if (!truth.improved_policy.empty()) {
                    double sum = 0;
                    for (double p : truth.improved_policy) sum += p;
                    EXPECT_NEAR(sum, 1.0, 1e-9);
                }
                pick = 0;
                const auto ids = ::riftbound::openspiel::actionIds(live, rb.engineState());
                if (truth.chosen >= 0 && static_cast<size_t>(truth.chosen) < ids.size()) {
                    const auto it = std::lower_bound(
                        legal.begin(), legal.end(),
                        static_cast<::open_spiel::Action>(ids[truth.chosen]));
                    if (it != legal.end() && *it == ids[truth.chosen])
                        pick = static_cast<int>(it - legal.begin());
                }
            }
            state->ApplyAction(legal[static_cast<size_t>(pick)]);
            ++decisions;
        }
        decisions_all += decisions;
    }

    EXPECT_GT(compared, 10);
    EXPECT_EQ(differ, 0) << differ << " of " << compared
                         << " Gumbel Teemo searches changed after a corrected alt draw";
    EXPECT_GT(champ_moves, 0)
        << "expected the Teemo champion to float and be relocated at least once";
    // The #60 property itself: every redraw of a floating champion leaves
    // chosen_champion on an object that holds the champion card.
    EXPECT_GT(pointer_checks, 0);
    EXPECT_EQ(pointer_stale, 0)
        << pointer_stale << " of " << pointer_checks
        << " floating-champion redraws left a stale Chosen Champion pointer";
    std::cout << "[ S3 Gumbel Teemo leak (corrected champion pointer): " << compared
              << " searches compared, " << differ << " differ, " << champ_moves
              << " floating-champion relocations, " << pointer_checks
              << " pointer checks, " << pointer_stale << " stale, " << decisions_all
              << " decisions ]\n";
}

}  // namespace riftbound::test::ismcts_search
