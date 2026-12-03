// PR 3: deck explorer — Wilson 95% intervals, paired-seed seat swaps, the
// promotion gate, CardTelemetryCollector (on real GameEngine / BatchRunner
// games), candidate dedup, successive-halving determinism, and QA & Rules'
// three PR 2 cleanups. Section 7: deck list files as pinned candidates, the
// verdict baseline, swap builds that start from a list, per-pair scores, and
// games the engine did not finish.

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include "agents/random_agent.h"
#include "agents/random_player_agent.h"
#include "cards/card_registry.h"
#include "core/card_db.h"
#include "core/events.h"
#include "engine/batch_runner.h"
#include "engine/card_telemetry.h"
#include "engine/game_engine.h"
#include "rules/deck_builder.h"
#include "rules/deck_explorer.h"
#include "rules/deck_validator.h"
#include "rules/region_filter.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <functional>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace riftbound::test::deck_explorer_pr3 {

namespace fs = std::filesystem;
namespace ex = ::riftbound::explorer;

CardRegistry g_registry;
CardDB g_db;

constexpr char kKaisa[] = "Kai'Sa, Daughter of the Void";
constexpr char kRivenExile[] = "Riven, The Exile";

class DeckExplorerTest : public ::testing::Test {
public:
    static void SetUpTestSuite() {
        g_registry.loadAll();
        g_db.buildFromClasses(g_registry);
    }
};

struct ExplorerScratch {
    fs::path path;
    explicit ExplorerScratch(const std::string& tag) {
        static int counter = 0;
        const auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
        path = fs::temp_directory_path() /
               ("rb_pr3_" + std::string(info ? info->name() : "suite") + "_" + tag + "_" +
                std::to_string(++counter));
        fs::remove_all(path);
        fs::create_directories(path);
    }
    ~ExplorerScratch() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

void writeText(const fs::path& p, const std::string& text) {
    fs::create_directories(p.parent_path());
    std::ofstream out(p);
    out << text;
}

std::string slurp(const fs::path& p) {
    std::ifstream in(p);
    std::stringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

/// Two legal, different Kai'Sa decks built once for the telemetry tests.
const DeckSubmission& kaisaAnchor() {
    static const DeckSubmission d = [] {
        DeckBuildOptions o;
        o.mode = BuildMode::Ranked;
        o.swap_budget = 0;
        return buildLegendDeck(g_db, kKaisa, o).deck;
    }();
    return d;
}
const DeckSubmission& kaisaLegacy() {
    static const DeckSubmission d = buildLegendDeck(g_db, kKaisa).deck;
    return d;
}

// ═══ 1. Wilson 95% ═══════════════════════════════════════════════════════════

TEST_F(DeckExplorerTest, WilsonEdgeCases) {
    const double z = ex::kWilsonZ;
    const double z2 = z * z;
    // 0/0: the whole interval.
    ex::WilsonInterval w = ex::wilson95(0, 0);
    EXPECT_DOUBLE_EQ(w.low, 0.0);
    EXPECT_DOUBLE_EQ(w.high, 1.0);
    // 0/N: low 0, high z^2 / (N + z^2).
    w = ex::wilson95(0, 20);
    EXPECT_NEAR(w.low, 0.0, 1e-12);
    EXPECT_NEAR(w.high, z2 / (20.0 + z2), 1e-12);
    // N/N: high 1, low N / (N + z^2).
    w = ex::wilson95(20, 20);
    EXPECT_NEAR(w.high, 1.0, 1e-12);
    EXPECT_NEAR(w.low, 20.0 / (20.0 + z2), 1e-12);
    // 50/100: symmetric about 0.5, [0.4038, 0.5962].
    w = ex::wilson95(50, 100);
    EXPECT_NEAR(w.center, 0.5, 1e-12);
    EXPECT_NEAR(w.low, 0.40383, 1e-4);
    EXPECT_NEAR(w.high, 0.59617, 1e-4);
    EXPECT_NEAR(w.low + w.high, 1.0, 1e-12);
    // The spec's formula, by hand, for an asymmetric case.
    const double N = 50, p = 35.0 / 50.0;
    const double denom = 1 + z2 / N;
    const double center = (p + z2 / (2 * N)) / denom;
    const double half = (z / denom) * std::sqrt(p * (1 - p) / N + z2 / (4 * N * N));
    w = ex::wilson95(35, 50);
    EXPECT_NEAR(w.low, center - half, 1e-12);
    EXPECT_NEAR(w.high, center + half, 1e-12);
    EXPECT_GT(w.low, 0.5);
}

// ═══ 2. Paired delta and the promotion gate ═════════════════════════════════

TEST_F(DeckExplorerTest, PairedDeltaMeanAndStandardError) {
    ex::PairedDelta d = ex::pairedDelta({});
    EXPECT_EQ(d.n, 0);
    EXPECT_DOUBLE_EQ(d.low, 0.0);
    d = ex::pairedDelta({1, 1, 1, 1});
    EXPECT_DOUBLE_EQ(d.mean, 1.0);
    EXPECT_DOUBLE_EQ(d.se, 0.0);
    EXPECT_DOUBLE_EQ(d.low, 1.0);
    d = ex::pairedDelta({1, -1});
    EXPECT_DOUBLE_EQ(d.mean, 0.0);
    EXPECT_NEAR(d.stddev, std::sqrt(2.0), 1e-12);
    EXPECT_NEAR(d.se, 1.0, 1e-12);
    EXPECT_NEAR(d.low, -1.96, 1e-12);
    d = ex::pairedDelta({1, 0, 0, 1, 0, -1, 1, 0});
    EXPECT_NEAR(d.mean, 0.25, 1e-12);
    EXPECT_NEAR(d.low, d.mean - 1.96 * d.se, 1e-12);
}

TEST_F(DeckExplorerTest, PromotionGateHeadToHead) {
    auto gate = [](int64_t w, int64_t l, int64_t t) {
        ex::GateInput in;
        in.head_to_head = true;
        in.wins = w;
        in.losses = l;
        in.no_result = t;
        return ex::promotionGate(in);
    };
    EXPECT_EQ(gate(35, 15, 0).verdict, ex::Verdict::Promote);       // Wilson low ~0.56
    EXPECT_EQ(gate(24, 20, 0).verdict, ex::Verdict::Inconclusive);  // ahead, CI overlaps .5
    EXPECT_EQ(gate(20, 30, 0).verdict, ex::Verdict::KeepBaseline);
    EXPECT_EQ(gate(25, 25, 0).verdict, ex::Verdict::KeepBaseline);  // p == .5 is not ahead
    EXPECT_EQ(gate(30, 5, 0).verdict, ex::Verdict::Inconclusive);   // 35 decided < 40
    EXPECT_EQ(gate(40, 10, 10).verdict, ex::Verdict::Inconclusive); // 16.7% no-result > 10%
    const ex::GateResult edge = gate(36, 18, 6);                     // exactly 10% no-result
    EXPECT_NEAR(edge.timeout_rate, 0.10, 1e-12);
    EXPECT_EQ(edge.verdict, ex::Verdict::Promote);
    EXPECT_EQ(gate(20, 20, 0).decided, 40);
    EXPECT_STREQ(ex::toString(ex::Verdict::Promote), "PROMOTE");
    EXPECT_STREQ(ex::toString(ex::Verdict::Inconclusive), "INCONCLUSIVE");
    EXPECT_STREQ(ex::toString(ex::Verdict::KeepBaseline), "KEEP_BASELINE");
}

TEST_F(DeckExplorerTest, PromotionGateGauntlet) {
    auto gate = [](int64_t w, int64_t l, double p_base, std::vector<int> d) {
        ex::GateInput in;
        in.head_to_head = false;
        in.wins = w;
        in.losses = l;
        in.p_base = p_base;
        in.paired = ex::pairedDelta(d);
        return ex::promotionGate(in);
    };
    // +10% WR, every paired difference >= 0 with some +1: PROMOTE.
    std::vector<int> good(50, 0);
    for (int i = 0; i < 10; ++i) good[static_cast<std::size_t>(i * 5)] = 1;
    EXPECT_EQ(gate(30, 20, 0.50, good).verdict, ex::Verdict::Promote);
    // Same WR but noisy pairs (paired low <= 0): INCONCLUSIVE.
    std::vector<int> noisy(50, 0);
    for (int i = 0; i < 15; ++i) noisy[static_cast<std::size_t>(i)] = 1;
    for (int i = 15; i < 25; ++i) noisy[static_cast<std::size_t>(i)] = -1;
    const ex::GateResult n = gate(30, 20, 0.50, noisy);
    EXPECT_LE(n.paired_low, 0.0);
    EXPECT_EQ(n.verdict, ex::Verdict::Inconclusive);
    // +2% < +3%: INCONCLUSIVE even with clean pairs.
    EXPECT_EQ(gate(26, 24, 0.50, good).verdict, ex::Verdict::Inconclusive);
    // Behind the anchor: KEEP_BASELINE.
    EXPECT_EQ(gate(20, 30, 0.50, std::vector<int>(50, -1)).verdict, ex::Verdict::KeepBaseline);
    EXPECT_NEAR(gate(30, 20, 0.45, good).delta_wr, 0.15, 1e-12);
}

// ═══ 3. Paired-seed seat-swap schedule ══════════════════════════════════════

TEST_F(DeckExplorerTest, PairedScheduleSwapsSeatsOnEverySeed) {
    const auto s = ex::pairedSchedule(3, 10, 100);
    ASSERT_EQ(s.size(), 60u);
    std::map<std::pair<int, uint64_t>, std::pair<int, int>> seats;  // (opp, seed) -> (#P1, #P2)
    for (const ex::ScheduledGame& g : s) {
        EXPECT_EQ(g.seed, 100u + static_cast<uint64_t>(g.pair));
        auto& c = seats[{g.opponent, g.seed}];
        (g.candidate_p1 ? c.first : c.second)++;
    }
    EXPECT_EQ(seats.size(), 30u);
    for (const auto& [k, c] : seats) {
        EXPECT_EQ(c.first, 1);
        EXPECT_EQ(c.second, 1);
    }
    EXPECT_TRUE(ex::pairedSchedule(0, 10, 1).empty());
    EXPECT_EQ(ex::pairedSchedule(1, 1, 7).front().candidate_p1, true);
}

/// A runner that decides each game from (seat-1 deck, seat-2 deck, seed) and
/// remembers what it was asked to play.
class FakeRunner : public ex::MatchRunner {
public:
    std::map<std::string, int> strength;
    std::vector<std::string> calls;
    void play(const ex::Entrant& p1, const ex::Entrant& p2, int games, uint64_t base_seed,
              const std::string& agent, AggregateResults& out, CardTelemetryCollector*) override {
        calls.push_back(p1.name + "|" + p2.name + "|" + std::to_string(base_seed) + "|" + agent);
        out.games.assign(static_cast<std::size_t>(games), GameRecord{});
        for (int i = 0; i < games; ++i) {
            const uint64_t seed = base_seed + static_cast<uint64_t>(i);
            GameRecord& g = out.games[static_cast<std::size_t>(i)];
            g.done = true;
            g.seed = seed;
            const uint64_t h = (seed * 2654435761u + static_cast<uint64_t>(p1.name.size()) * 97 +
                                static_cast<uint64_t>(p2.name.size()) * 31) % 10;
            const int edge = strength[p1.name] - strength[p2.name];
            if (h == 9) {
                g.timeout = true;  // no winner
            } else {
                g.winner = static_cast<int>(h) < 5 + edge ? PlayerId::Player1 : PlayerId::Player2;
            }
        }
    }
};

TEST_F(DeckExplorerTest, EvaluateEntrantPlaysEverySeedFromBothSeats) {
    FakeRunner runner;
    ex::Entrant cand{"cand", {}, "", ""};
    std::vector<ex::Entrant> opps = {{"o1", {}, "", ""}, {"o2", {}, "", ""}};
    const ex::CandidateResult r = ex::evaluateEntrant(cand, opps, runner, "random", 5, 11, false);
    ASSERT_EQ(runner.calls.size(), 4u);
    EXPECT_EQ(runner.calls[0], "cand|o1|11|random");
    EXPECT_EQ(runner.calls[1], "o1|cand|11|random");
    EXPECT_EQ(runner.calls[2], "cand|o2|11|random");
    EXPECT_EQ(runner.calls[3], "o2|cand|11|random");
    EXPECT_EQ(r.scores.size(), 20u);
    EXPECT_EQ(r.wins + r.losses + r.draws + r.timeouts, 20);
    ASSERT_EQ(r.matchups.size(), 2u);
    EXPECT_EQ(r.matchups[0].wins + r.matchups[0].losses + r.matchups[0].timeouts, 10);
    int score_sum = 0;
    for (int x : r.scores) score_sum += x;
    EXPECT_EQ(score_sum, r.wins);
}

TEST_F(DeckExplorerTest, PairedSeatSwapIsSymmetricOnRealGames) {
    // A deck against itself on the paired schedule: every seed is played
    // from both seats, so the mirror's P1 and P2 wins split the games.
    {
        ex::BatchMatchRunner runner(g_db, g_registry, 1);
        ex::Entrant a{"a", kaisaAnchor(), "", ""};
        ex::Entrant b{"b", kaisaLegacy(), "", ""};
        const ex::CandidateResult ra = ex::evaluateEntrant(a, {b}, runner, "random-player:pass=0", 4, 3, false);
        const ex::CandidateResult rb = ex::evaluateEntrant(b, {a}, runner, "random-player:pass=0", 4, 3, false);
        // The same 8 (seed, seat) games seen from the other side.
        EXPECT_EQ(ra.wins, rb.losses);
        EXPECT_EQ(ra.losses, rb.wins);
        EXPECT_EQ(ra.timeouts, rb.timeouts);
        EXPECT_EQ(ra.wins + ra.losses + ra.draws + ra.timeouts, 8);
        ASSERT_EQ(ra.scores.size(), 8u);
        // Game A of pair p for `a` is game B of pair p for `b`.
        for (std::size_t p = 0; p < 4; ++p) {
            const int a_first = ra.scores[2 * p], a_second = ra.scores[2 * p + 1];
            const int b_first = rb.scores[2 * p], b_second = rb.scores[2 * p + 1];
            if (ra.timeouts == 0) {
                EXPECT_EQ(a_first, 1 - b_second);
                EXPECT_EQ(a_second, 1 - b_first);
            }
        }
    }
}

// ═══ 4. CardTelemetryCollector ══════════════════════════════════════════════

TEST_F(DeckExplorerTest, TelemetryDerivedRatesAndLowSample) {
    CardTelemetryStats s;
    s.games_in_deck = 50;
    s.wins_in_deck = 30;
    s.losses_in_deck = 20;
    s.games_drawn = 30;
    s.wins_drawn = 20;
    s.losses_drawn = 10;
    s.games_played = 20;
    s.wins_played = 15;
    s.losses_played = 5;
    s.games_stuck_in_hand = 6;
    s.total_plays = 25;
    s.total_printed_energy = 75;
    s.total_energy_spent = 50;
    s.total_turn_played = 125;
    CardTelemetryDerived d = deriveTelemetry(s);
    EXPECT_EQ(d.n_drawn, 30);
    EXPECT_EQ(d.n_not_drawn, 20);
    EXPECT_NEAR(d.wr_drawn, 20.0 / 30.0, 1e-12);
    EXPECT_NEAR(d.wr_not_drawn, 10.0 / 20.0, 1e-12);
    EXPECT_NEAR(d.delta_drawn_wr, 20.0 / 30.0 - 0.5, 1e-12);
    EXPECT_NEAR(d.delta_played_wr, 0.75 - 0.5, 1e-12);
    EXPECT_NEAR(d.stuck_rate, 6.0 / 30.0, 1e-12);
    EXPECT_NEAR(d.avg_discount_realized, 1.0, 1e-12);
    EXPECT_NEAR(d.avg_turn_played, 5.0, 1e-12);
    EXPECT_FALSE(d.low_sample);
    // n_not_drawn < 5 flags low sample.
    s.wins_drawn = 28;
    s.losses_drawn = 18;
    EXPECT_TRUE(deriveTelemetry(s).low_sample);
    // n_drawn < 10 flags low sample.
    CardTelemetryStats few;
    few.wins_in_deck = 20;
    few.losses_in_deck = 20;
    few.wins_drawn = 5;
    few.losses_drawn = 4;
    EXPECT_TRUE(deriveTelemetry(few).low_sample);
    // Zero denominators are 0, not NaN.
    const CardTelemetryDerived z = deriveTelemetry(CardTelemetryStats{});
    EXPECT_EQ(z.delta_drawn_wr, 0.0);
    EXPECT_EQ(z.delta_played_wr, 0.0);
    EXPECT_EQ(z.stuck_rate, 0.0);
    EXPECT_EQ(z.avg_discount_realized, 0.0);
    EXPECT_TRUE(z.low_sample);
    // Drawn every game: nothing to compare against, delta 0.
    CardTelemetryStats always;
    always.wins_in_deck = always.wins_drawn = 7;
    always.losses_in_deck = always.losses_drawn = 3;
    EXPECT_EQ(deriveTelemetry(always).delta_drawn_wr, 0.0);
}

TEST_F(DeckExplorerTest, TelemetryMergeAndNameAggregation) {
    const CardDef* a = g_db.findByName("Hextech Ray");
    ASSERT_NE(a, nullptr);
    CardTelemetryCollector x, y;
    x.seat(PlayerId::Player1)[a->id].games_in_deck = 2;
    x.seat(PlayerId::Player1)[a->id].total_plays = 3;
    x.recordGame(PlayerId::Player1, SeatOutcome::Win);
    x.recordGame(PlayerId::Player1, SeatOutcome::Timeout);
    y.seat(PlayerId::Player1)[a->id].games_in_deck = 5;
    y.seat(PlayerId::Player2)[a->id].games_in_deck = 7;
    y.recordGame(PlayerId::Player2, SeatOutcome::Loss);
    x.merge(y);
    EXPECT_EQ(x.seat(PlayerId::Player1).at(a->id).games_in_deck, 7);
    EXPECT_EQ(x.seat(PlayerId::Player1).at(a->id).total_plays, 3);
    EXPECT_EQ(x.seat(PlayerId::Player2).at(a->id).games_in_deck, 7);
    EXPECT_EQ(x.games(PlayerId::Player1).games, 2);
    EXPECT_EQ(x.games(PlayerId::Player1).timeouts, 1);
    EXPECT_EQ(x.games(PlayerId::Player2).losses, 1);
    // mergeSeat moves P2's counters into P1.
    CardTelemetryCollector z;
    z.mergeSeat(y, PlayerId::Player2, PlayerId::Player1);
    EXPECT_EQ(z.seat(PlayerId::Player1).at(a->id).games_in_deck, 7);
    EXPECT_TRUE(z.seat(PlayerId::Player2).empty());
    EXPECT_EQ(z.games(PlayerId::Player1).losses, 1);
    // Summaries fold seats by lower-case name.
    const auto both = x.summarize(g_db);
    ASSERT_EQ(both.size(), 1u);
    EXPECT_EQ(both[0].name, "hextech ray");
    EXPECT_EQ(both[0].stats.games_in_deck, 14);
    EXPECT_EQ(x.summarize(g_db, true, false)[0].stats.games_in_deck, 7);
}

/// Independent tally of a game's CardPlayedEvents for deck cards of a seat.
struct PlayTally {
    std::array<int64_t, 2> plays{};
    std::array<int64_t, 2> energy{};
};

TEST_F(DeckExplorerTest, TelemetryOnARealGameIsConsistent) {
    const DeckSubmission& d1 = kaisaAnchor();
    const DeckSubmission& d2 = kaisaLegacy();
    for (uint64_t seed : {5u, 17u, 41u}) {
        EventBus events;
        GameEngine engine(g_db, events, g_registry);
        RandomPlayerAgent a1(seed * 2, 0.0), a2(seed * 2 + 1, 0.0);
        CardTelemetryCollector t;
        // Independent cross-check: deck-card plays and energy per seat.
        PlayTally tally;
        auto conn = events.on_card_played.connect([&](const CardPlayedEvent& e) {
            const GameState& st = engine.state();
            const GameObject& obj = st.getObject(e.object);
            const int seat = obj.owner == PlayerId::Player2 ? 1 : 0;
            const CardDef& def = g_db.get(obj.card_def_id);
            if (def.isTokenCard()) return;
            const DeckSubmission& deck = seat == 0 ? d1 : d2;
            const bool in_deck = std::find(deck.main_deck.begin(), deck.main_deck.end(), obj.card_def_id) !=
                                     deck.main_deck.end() ||
                                 deck.chosen_champion == obj.card_def_id;
            if (!in_deck) return;
            ++tally.plays[static_cast<std::size_t>(seat)];
            tally.energy[static_cast<std::size_t>(seat)] += e.energy_spent;
        });
        const GameResult res = engine.runGame(d1, d2, a1, a2, seed, &t);
        conn.disconnect();

        for (int s = 0; s < 2; ++s) {
            const PlayerId pid = s == 0 ? PlayerId::Player1 : PlayerId::Player2;
            const DeckSubmission& deck = s == 0 ? d1 : d2;
            const auto& g = t.games(pid);
            EXPECT_EQ(g.games, 1);
            EXPECT_EQ(g.wins + g.losses + g.draws + g.timeouts, 1);
            EXPECT_EQ(g.wins, res.winner == pid ? 1 : 0);
            std::set<CardDefId> defs(deck.main_deck.begin(), deck.main_deck.end());
            defs.insert(deck.chosen_champion);
            const auto& m = t.seat(pid);
            EXPECT_EQ(m.size(), defs.size()) << "every deck card, no token";
            int64_t opening = 0, plays = 0, energy = 0;
            for (const auto& [id, st] : m) {
                EXPECT_TRUE(defs.count(id));
                EXPECT_EQ(st.games_in_deck, 1);
                EXPECT_LE(st.games_in_opening_hand, st.games_drawn);
                EXPECT_LE(st.games_drawn, 1);
                EXPECT_LE(st.games_played, 1);
                EXPECT_EQ(st.wins_in_deck + st.losses_in_deck + st.draws_in_deck + st.timeouts_in_deck, 1);
                EXPECT_EQ(st.wins_drawn + st.losses_drawn + st.draws_drawn + st.timeouts_drawn, st.games_drawn);
                EXPECT_EQ(st.wins_played + st.losses_played + st.draws_played + st.timeouts_played, st.games_played);
                if (st.games_stuck_in_hand) {
                    EXPECT_EQ(st.games_drawn, 1);
                    EXPECT_EQ(st.games_played, 0);
                }
                EXPECT_GE(st.total_plays, st.games_played);
                EXPECT_EQ(st.total_plays > 0, st.games_played == 1);
                if (id == deck.chosen_champion) { EXPECT_EQ(st.games_in_opening_hand, 0); }
                opening += st.games_in_opening_hand;
                plays += st.total_plays;
                energy += st.total_energy_spent;
            }
            // 4 cards after the mulligan: 1..4 distinct names.
            EXPECT_GE(opening, 1);
            EXPECT_LE(opening, 4);
            EXPECT_EQ(plays, tally.plays[static_cast<std::size_t>(s)]);
            EXPECT_EQ(energy, tally.energy[static_cast<std::size_t>(s)]);
        }

        // The same game without telemetry: identical result (telemetry does
        // not perturb play), and a second recorded run gives identical stats.
        EventBus ev2;
        GameEngine e2(g_db, ev2, g_registry);
        RandomPlayerAgent b1(seed * 2, 0.0), b2(seed * 2 + 1, 0.0);
        const GameResult plain = e2.runGame(d1, d2, b1, b2, seed);
        EXPECT_EQ(plain.winner, res.winner);
        EXPECT_EQ(plain.total_turns, res.total_turns);
        EXPECT_EQ(plain.total_decisions, res.total_decisions);

        EventBus ev3;
        GameEngine e3(g_db, ev3, g_registry);
        RandomPlayerAgent c1(seed * 2, 0.0), c2(seed * 2 + 1, 0.0);
        CardTelemetryCollector t3;
        e3.runGame(d1, d2, c1, c2, seed, &t3);
        EXPECT_EQ(t3.seat(PlayerId::Player1), t.seat(PlayerId::Player1));
        EXPECT_EQ(t3.seat(PlayerId::Player2), t.seat(PlayerId::Player2));
    }
}

TEST_F(DeckExplorerTest, TelemetryUntrackedSeatRecordsNothing) {
    EventBus events;
    GameEngine engine(g_db, events, g_registry);
    RandomPlayerAgent a1(1, 0.0), a2(2, 0.0);
    CardTelemetryCollector t;
    t.setTracked(PlayerId::Player2, false);
    engine.runGame(kaisaAnchor(), kaisaLegacy(), a1, a2, 9, &t);
    EXPECT_EQ(t.games(PlayerId::Player1).games, 1);
    EXPECT_EQ(t.games(PlayerId::Player2).games, 0);
    EXPECT_TRUE(t.seat(PlayerId::Player2).empty());
    EXPECT_FALSE(t.seat(PlayerId::Player1).empty());
}

TEST_F(DeckExplorerTest, BatchTelemetryMergesDeterministicallyAcrossThreads) {
    auto run = [&](int threads, CardTelemetryCollector& t, std::vector<GameRecord>& games) {
        GameConfig cfg;
        cfg.base_seed = 21;
        cfg.quiet = true;
        cfg.agent1_spec = cfg.agent2_spec = "random-player:pass=0";
        AggregateResults agg;
        agg.record_games = true;
        BatchRunner batch(g_db, g_registry, threads);
        batch.runBatch(kaisaAnchor(), kaisaLegacy(), 6, cfg, agg, &t);
        games = agg.games;
        EXPECT_EQ(agg.games_completed.load(), 6);
        EXPECT_EQ(agg.p1_wins.load() + agg.p2_wins.load() + agg.draws.load(), 6);
    };
    CardTelemetryCollector t1, t3;
    std::vector<GameRecord> g1, g3;
    run(1, t1, g1);
    run(3, t3, g3);
    EXPECT_EQ(t1.games(PlayerId::Player1).games, 6);
    EXPECT_EQ(t1.games(PlayerId::Player2).games, 6);
    EXPECT_EQ(t1.games(PlayerId::Player1), t3.games(PlayerId::Player1));
    EXPECT_EQ(t1.seat(PlayerId::Player1), t3.seat(PlayerId::Player1));
    EXPECT_EQ(t1.seat(PlayerId::Player2), t3.seat(PlayerId::Player2));
    ASSERT_EQ(g1.size(), 6u);
    ASSERT_EQ(g3.size(), 6u);
    for (std::size_t i = 0; i < 6; ++i) {
        EXPECT_TRUE(g1[i].done);
        EXPECT_EQ(g1[i].seed, 21u + i);
        EXPECT_EQ(g1[i].winner, g3[i].winner);
        EXPECT_EQ(g1[i].turns, g3[i].turns);
    }
    // Every deck card of P1 was in all 6 decks.
    for (const auto& [id, st] : t1.seat(PlayerId::Player1)) EXPECT_EQ(st.games_in_deck, 6);
    // No telemetry pointer: the batch still runs, nothing recorded anywhere.
    GameConfig cfg;
    cfg.base_seed = 21;
    cfg.quiet = true;
    AggregateResults agg;
    BatchRunner(g_db, g_registry, 2).runBatch(kaisaAnchor(), kaisaLegacy(), 2, cfg, agg);
    EXPECT_EQ(agg.games_completed.load(), 2);
    EXPECT_TRUE(agg.games.empty());
}

// ═══ 5. Candidates and successive halving ═══════════════════════════════════

TEST_F(DeckExplorerTest, CandidateSpecsMatchTheSchedule) {
    DeckBuildOptions base;
    base.legality_date = 20261123;
    const auto one = ex::candidateSpecs(base, 1);
    ASSERT_EQ(one.size(), 8u);
    const std::vector<std::string> names = {"anchor", "legacy", "ranked_b3", "ranked_b6",
                                            "sleeper_b4", "sleeper_b6", "sleeper_agg", "alt_archetype"};
    for (std::size_t i = 0; i < names.size(); ++i) EXPECT_EQ(one[i].name, names[i]);
    EXPECT_EQ(one[0].options.mode, BuildMode::Ranked);
    EXPECT_EQ(one[0].options.swap_budget, 0);
    EXPECT_EQ(one[1].options.mode, BuildMode::Legacy);
    EXPECT_EQ(one[2].options.swap_budget, 3);
    EXPECT_EQ(one[3].options.swap_budget, 6);
    EXPECT_EQ(one[4].options.mode, BuildMode::Sleeper);
    EXPECT_EQ(one[4].options.swap_budget, 4);
    EXPECT_EQ(one[4].options.max_sleeper_copies, 4);
    EXPECT_DOUBLE_EQ(one[4].options.sleeper_bonus, 0.35);
    EXPECT_EQ(one[5].options.max_sleeper_copies, 6);
    EXPECT_EQ(one[6].options.swap_budget, 8);
    EXPECT_DOUBLE_EQ(one[6].options.sleeper_bonus, 0.50);
    EXPECT_EQ(one[7].options.archetype_index, 0);
    EXPECT_EQ(one[7].options.swap_budget, 10);
    const auto two = ex::candidateSpecs(base, 2);
    EXPECT_EQ(two[7].options.archetype_index, 1);
    EXPECT_EQ(two[7].options.swap_budget, 6);
    for (const auto& s : two) EXPECT_EQ(s.options.legality_date, 20261123);
}

ex::Candidate fakeCandidate(const std::string& name, const std::string& key, bool anchor, double f = 0.0) {
    ex::Candidate c;
    c.name = name;
    c.multiset_key = key;
    c.anchor = anchor;
    c.entrant.name = name;
    c.build.objective_final = f;
    return c;
}

TEST_F(DeckExplorerTest, DedupKeepsAnchorAndRecordsAliases) {
    std::vector<ex::Candidate> v = {fakeCandidate("legacy", "X", false), fakeCandidate("anchor", "X", true),
                                    fakeCandidate("ranked_b3", "Y", false), fakeCandidate("ranked_b6", "Y", false),
                                    fakeCandidate("sleeper_b4", "Z", false)};
    const auto out = ex::dedupCandidates(v);
    ASSERT_EQ(out.size(), 3u);
    EXPECT_EQ(out[0].name, "anchor");
    EXPECT_EQ(out[0].aliases, std::vector<std::string>{"legacy"});
    EXPECT_EQ(out[1].name, "ranked_b3");
    EXPECT_EQ(out[1].aliases, std::vector<std::string>{"ranked_b6"});
    EXPECT_EQ(out[2].name, "sleeper_b4");
}

TEST_F(DeckExplorerTest, GenerateCandidatesIsDedupedAndDeterministic) {
    const auto a = ex::generateCandidates(g_db, kKaisa, DeckBuildOptions{}, {});
    const auto b = ex::generateCandidates(g_db, kKaisa, DeckBuildOptions{}, {});
    ASSERT_FALSE(a.empty());
    ASSERT_LE(a.size(), 8u);
    EXPECT_EQ(a.front().name, "anchor");
    EXPECT_TRUE(a.front().anchor);
    std::set<std::string> keys;
    std::size_t specs = 0;
    const DeckValidator validator(g_db);
    for (const auto& c : a) {
        EXPECT_TRUE(keys.insert(c.multiset_key).second) << c.name;
        specs += 1 + c.aliases.size();
        EXPECT_TRUE(validator.validateOn(c.build.deck, 20261123).is_legal) << c.name;
        EXPECT_EQ(c.multiset_key, ex::multisetKey(g_db, c.build.deck));
    }
    EXPECT_EQ(specs, 8u);
    ASSERT_EQ(a.size(), b.size());
    for (std::size_t i = 0; i < a.size(); ++i) {
        EXPECT_EQ(a[i].name, b[i].name);
        EXPECT_EQ(a[i].multiset_key, b[i].multiset_key);
    }
}

TEST_F(DeckExplorerTest, RankStageTieBreaks) {
    auto r = [](const std::string& n, double wr, double low, double t, double f) {
        ex::CandidateResult c;
        c.candidate = n;
        c.wr = wr;
        c.ci.low = low;
        c.timeout_rate = t;
        c.objective_final = f;
        return c;
    };
    std::vector<ex::CandidateResult> v = {r("e", 0.5, 0.3, 0.0, 1.0), r("d", 0.5, 0.3, 0.0, 1.0),
                                          r("c", 0.5, 0.3, 0.0, 2.0), r("b", 0.5, 0.3, 0.1, 9.0),
                                          r("a", 0.5, 0.4, 0.2, 0.0), r("z", 0.6, 0.1, 0.5, 0.0)};
    ex::rankStage(v);
    std::vector<std::string> order;
    for (const auto& c : v) order.push_back(c.candidate);
    EXPECT_EQ(order, (std::vector<std::string>{"z", "a", "c", "d", "e", "b"}));
}

TEST_F(DeckExplorerTest, SuccessiveHalvingStagesAndDeterminism) {
    std::vector<ex::Candidate> cands;
    const std::vector<std::string> names = {"anchor", "legacy", "ranked_b3", "ranked_b6",
                                            "sleeper_b4", "sleeper_b6", "sleeper_agg", "alt_archetype"};
    for (std::size_t i = 0; i < names.size(); ++i)
        cands.push_back(fakeCandidate(names[i], std::to_string(i), i == 0, static_cast<double>(i)));
    ex::ExplorerConfig cfg;
    cfg.base_seed = 1;
    cfg.stages = {{"stage1", "s1", 10, false, 0}, {"stage2", "s2", 15, false, 2}, {"stage3", "s3", 25, true, 0}};
    auto run = [&](FakeRunner& fr) {
        fr.strength = {{"anchor", 0}, {"legacy", -3}, {"ranked_b3", 1}, {"ranked_b6", 2}, {"sleeper_b4", -1},
                       {"sleeper_b6", 3}, {"sleeper_agg", -2}, {"alt_archetype", 1}};
        return ex::runSuccessiveHalving(cands, {}, fr, cfg);
    };
    FakeRunner f1, f2;
    const ex::ExplorerReport r1 = run(f1);
    const ex::ExplorerReport r2 = run(f2);
    ASSERT_EQ(r1.stages.size(), 3u);
    EXPECT_TRUE(r1.head_to_head);
    EXPECT_EQ(r1.opponents, std::vector<std::string>{"anchor"});
    EXPECT_EQ(r1.stages[0].leaderboard.size(), 8u);
    EXPECT_EQ(r1.stages[0].advanced.size(), 4u);  // max(2, ceil(8/2))
    EXPECT_EQ(r1.stages[1].leaderboard.size(), 4u);
    EXPECT_EQ(r1.stages[1].advanced.size(), 2u);
    // Stage 3: the top 2 plus the anchor when it did not survive.
    const auto& fin = r1.stages[2].leaderboard;
    const bool anchor_survived = std::count(r1.stages[1].advanced.begin(), r1.stages[1].advanced.end(), "anchor") > 0;
    EXPECT_EQ(fin.size(), anchor_survived ? 2u : 3u);
    EXPECT_TRUE(std::any_of(fin.begin(), fin.end(), [](const auto& c) { return c.anchor; }));
    for (const auto& c : fin) {
        EXPECT_TRUE(c.has_telemetry);
        EXPECT_EQ(c.scores.size(), 50u);  // 25 pairs x 2 seats x 1 opponent
    }
    for (const auto& c : r1.stages[0].leaderboard) {
        EXPECT_FALSE(c.has_telemetry);
        EXPECT_EQ(c.scores.size(), 20u);
    }
    // Every candidate in a stage played the same schedule: one call per seat.
    EXPECT_EQ(f1.calls.size(), 2u * (8 + 4 + fin.size()));
    // Deterministic.
    EXPECT_EQ(f1.calls, f2.calls);
    for (std::size_t s = 0; s < 3; ++s) {
        EXPECT_EQ(r1.stages[s].advanced, r2.stages[s].advanced);
        ASSERT_EQ(r1.stages[s].leaderboard.size(), r2.stages[s].leaderboard.size());
        for (std::size_t i = 0; i < r1.stages[s].leaderboard.size(); ++i) {
            EXPECT_EQ(r1.stages[s].leaderboard[i].candidate, r2.stages[s].leaderboard[i].candidate);
            EXPECT_EQ(r1.stages[s].leaderboard[i].scores, r2.stages[s].leaderboard[i].scores);
        }
    }
    EXPECT_EQ(r1.recommended, r2.recommended);
    EXPECT_EQ(r1.verdict, r2.verdict);
    EXPECT_EQ(r1.verdicts.size(), fin.size() - 1);
    // Ranked: each stage's leaderboard is in rankStage order.
    for (const auto& s : r1.stages) {
        auto copy = s.leaderboard;
        ex::rankStage(copy);
        for (std::size_t i = 0; i < copy.size(); ++i) EXPECT_EQ(copy[i].candidate, s.leaderboard[i].candidate);
    }
    // Small K: stage 1 keeps everyone (max 2).
    std::vector<ex::Candidate> two = {cands[0], cands[1]};
    FakeRunner f3;
    f3.strength = f1.strength;
    const auto r3 = ex::runSuccessiveHalving(two, {}, f3, cfg);
    EXPECT_EQ(r3.stages[0].advanced.size(), 2u);
}

TEST_F(DeckExplorerTest, EndToEndOnRealGamesIsDeterministic) {
    auto cands = ex::generateCandidates(g_db, kKaisa, DeckBuildOptions{}, {});
    ex::ExplorerConfig cfg;
    cfg.base_seed = 3;
    cfg.stages = {{"stage1", "random-player:pass=0", 2, false, 0},
                  {"stage2", "random-player:pass=0", 2, false, 2},
                  {"stage3", "random-player:pass=0", 3, true, 0}};
    ex::ReportContext ctx;
    ctx.legend = kKaisa;
    ctx.candidates = cands;
    std::string j1, j2, t1;
    {
        ex::BatchMatchRunner runner(g_db, g_registry, 1);
        const auto r = ex::runSuccessiveHalving(cands, {}, runner, cfg);
        j1 = ex::reportJson(g_db, r, ctx);
        t1 = ex::formatReport(g_db, r, ctx);
        for (const auto& c : r.stages.back().leaderboard) {
            EXPECT_TRUE(c.has_telemetry);
            EXPECT_EQ(c.telemetry.games(PlayerId::Player1).games, 6);
            EXPECT_TRUE(c.telemetry.seat(PlayerId::Player2).empty());
        }
    }
    {
        ex::BatchMatchRunner runner(g_db, g_registry, 3);  // threads do not change results
        const auto r = ex::runSuccessiveHalving(cands, {}, runner, cfg);
        j2 = ex::reportJson(g_db, r, ctx);
    }
    EXPECT_EQ(j1, j2);
    EXPECT_NE(t1.find("Verdict:"), std::string::npos);
    EXPECT_NE(t1.find("Card telemetry:"), std::string::npos);
    EXPECT_NE(j1.find("\"delta_drawn_wr\""), std::string::npos);
}

TEST_F(DeckExplorerTest, GauntletFilesLoadAndRejectIllegal) {
    ExplorerScratch dir("gauntlet");
    const DeckBuild b = buildLegendDeck(g_db, kKaisa);
    writeText(dir.path / "sub" / "b.txt", b.list);
    writeText(dir.path / "a.txt", b.list);
    const auto g = ex::loadGauntletFiles(g_db, {dir.path.string()}, 20261123);
    ASSERT_EQ(g.size(), 2u);
    EXPECT_EQ(g[0].name, "a");
    EXPECT_EQ(g[1].name, "b");
    EXPECT_EQ(g[0].deck.main_deck.size(), 39u);
    EXPECT_THROW(ex::loadGauntletFiles(g_db, {(dir.path / "missing.txt").string()}, 20261123), std::runtime_error);
}

// ═══ 6. QA & Rules' PR 2 cleanups ═══════════════════════════════════════════

/// Saved Riven lists whose champion is Riven, Broken Blade (banned from
/// 20261123), copied into a scratch root.
int copyBrokenBladeLists(const fs::path& root) {
    int n = 0;
    for (const std::string& r : discoverDeckListRoots()) {
        std::vector<fs::path> files;
        for (const auto& e : fs::recursive_directory_iterator(r))
            if (e.is_regular_file() && e.path().extension() == ".txt") files.push_back(e.path());
        std::sort(files.begin(), files.end());
        for (const fs::path& f : files) {
            const std::string text = slurp(f);
            if (text.find("Legend:\n1 Riven, The Exile") == std::string::npos) continue;
            if (text.find("Champion:\n1 Riven, Broken Blade") == std::string::npos) continue;
            try {
                const DeckSubmission d = DeckValidator::loadFromDeckList(f.string(), g_db);
                if (d.main_deck.size() != 39) continue;
            } catch (const std::exception&) {
                continue;
            }
            writeText(root / ("list" + std::to_string(n) + ".txt"), text);
            if (++n == 4) return n;
        }
    }
    return n;
}

TEST_F(DeckExplorerTest, LegendListsUseTheOptionsLegalityDate) {
    const CardDef* blade = g_db.findByName("Riven, Broken Blade");
    ASSERT_NE(blade, nullptr);
    ASSERT_TRUE(blade->bannedOn(20261123));
    ASSERT_FALSE(blade->bannedOn(20261122));
    ExplorerScratch root("riven");
    const int n = copyBrokenBladeLists(root.path);
    if (n == 0) GTEST_SKIP() << "no saved Riven, Broken Blade list in the corpus";
    DeckBuildOptions o;
    o.mode = BuildMode::Ranked;
    o.swap_budget = 0;
    o.legality_date = 20261122;
    const DeckBuild before = buildLegendDeck(g_db, kRivenExile, {root.path.string()}, o);
    EXPECT_EQ(before.region_lists, n) << "the champion is legal the day before the ban";
    o.legality_date = 20261123;
    const DeckBuild after = buildLegendDeck(g_db, kRivenExile, {root.path.string()}, o);
    EXPECT_EQ(after.region_lists, 0) << "the champion is banned on the ban date";
}

TEST_F(DeckExplorerTest, TypeDevTargetsUseTheAdjusted39CardSplit) {
    for (BuildMode mode : {BuildMode::Ranked, BuildMode::Sleeper}) {
        DeckBuildOptions o;
        o.mode = mode;
        const DeckBuild b = buildLegendDeck(g_db, kKaisa, o);
        ASSERT_GT(b.region_lists, 0);
        EXPECT_EQ(b.type_target_units, b.asked_units);
        EXPECT_EQ(b.type_target_spells, b.asked_spells);
        EXPECT_EQ(b.type_target_gear, b.asked_gear);
        EXPECT_EQ(b.type_target_units + b.type_target_spells + b.type_target_gear, 39);
    }
}

TEST_F(DeckExplorerTest, UnmappedRegionHeaderFallsThroughToEventJson) {
    ExplorerScratch dir("region");
    const fs::path ev = dir.path / "event1";
    writeText(ev / "event.json", R"({"region": "EU"})");
    writeText(ev / "worlds.txt", "# region: Worlds\nLegend:\n");
    writeText(ev / "mapped.txt", "# region: NA\nLegend:\n");
    writeText(ev / "none.txt", "Legend:\n");
    EXPECT_EQ(readListRegions(ev / "worlds.txt"), std::vector<std::string>{"EU"});
    EXPECT_EQ(readListRegions(ev / "mapped.txt"), std::vector<std::string>{"NA"});
    EXPECT_EQ(readListRegions(ev / "none.txt"), std::vector<std::string>{"EU"});
    const fs::path lone = dir.path / "lone";
    writeText(lone / "tbd.txt", "# region: TBD\nLegend:\n");
    EXPECT_EQ(readListRegions(lone / "tbd.txt"), std::vector<std::string>{"UNKNOWN"});
    writeText(lone / "mixed.txt", "# region: Worlds | APAC\nLegend:\n");
    EXPECT_EQ(readListRegions(lone / "mixed.txt"), std::vector<std::string>{"APAC"});
}

TEST_F(DeckExplorerTest, ShortUsageNamesSleeperCapAndLegalityDate) {
    std::error_code ec;
    const fs::path exe = fs::canonical("/proc/self/exe", ec);
    const fs::path bin = exe.parent_path() / "riftbound";
    if (ec || !fs::exists(bin)) GTEST_SKIP() << "riftbound binary not built next to the tests";
    const std::string cmd = "\"" + bin.string() + "\" --help 2>&1";
    FILE* p = popen(cmd.c_str(), "r");
    ASSERT_NE(p, nullptr);
    std::string out;
    char buf[4096];
    while (std::size_t n = std::fread(buf, 1, sizeof buf, p)) out.append(buf, n);
    pclose(p);
    const auto common = out.find("Common invocations:");
    ASSERT_NE(common, std::string::npos);
    const auto flags = out.find("Flags", common);
    const std::string usage = out.substr(common, flags - common);
    EXPECT_NE(usage.find("--max-sleeper-copies"), std::string::npos);
    EXPECT_NE(usage.find("--legality-date"), std::string::npos);
}


// ═══ 7. Pinned candidate files, the baseline, unfinished games ══════════════

const std::string& kaisaLegacyListText() {
    static const std::string text = buildLegendDeck(g_db, kKaisa).list;
    return text;
}

/// The message of the std::invalid_argument `f` throws; "" when it throws none.
std::string refusal(const std::function<void()>& f) {
    try {
        f();
    } catch (const std::invalid_argument& e) {
        return e.what();
    }
    return "";
}

/// Copies of each name in the main deck plus the champion.
std::map<std::string, int> fortyCards(const DeckSubmission& d) {
    std::map<std::string, int> m;
    for (CardDefId id : d.main_deck) ++m[g_db.get(id).name];
    if (d.chosen_champion != kInvalidId) ++m[g_db.get(d.chosen_champion).name];
    return m;
}

/// Copies in `a` that are not in `b`: the single-copy swaps between them.
int swapsBetween(const DeckSubmission& a, const DeckSubmission& b) {
    const std::map<std::string, int> ma = fortyCards(a), mb = fortyCards(b);
    int n = 0;
    for (const auto& [name, k] : ma) {
        const auto it = mb.find(name);
        n += std::max(0, k - (it == mb.end() ? 0 : it->second));
    }
    return n;
}

ex::Candidate fakeFileCandidate(const std::string& name, const std::string& key) {
    ex::Candidate c = fakeCandidate(name, key, false);
    c.source = ex::CandidateSource::File;
    return c;
}

TEST_F(DeckExplorerTest, CandidateFileLoadsAsAPinnedCandidate) {
    ExplorerScratch dir("candidate");
    const fs::path p = dir.path / "my-list.txt";
    writeText(p, kaisaLegacyListText());
    const auto files = ex::loadCandidateFiles(g_db, {p.string()}, kKaisa, 20261123);
    ASSERT_EQ(files.size(), 1u);
    const ex::Candidate& c = files[0];
    EXPECT_EQ(c.name, "my-list");
    EXPECT_EQ(c.entrant.name, "my-list");
    EXPECT_EQ(c.source, ex::CandidateSource::File);
    EXPECT_FALSE(c.anchor);
    EXPECT_EQ(c.entrant.path, p.string());
    EXPECT_EQ(c.build.list, kaisaLegacyListText());
    EXPECT_EQ(c.build.build_mode, "file");
    EXPECT_EQ(c.build.deck.main_deck.size(), 39u);
    EXPECT_EQ(c.multiset_key, ex::multisetKey(g_db, c.build.deck));
    // With no --legend the first file's legend is taken, in the deck-list form.
    const auto inferred = ex::loadCandidateFiles(g_db, {p.string()}, "", 20261123);
    ASSERT_EQ(inferred.size(), 1u);
    EXPECT_EQ(ex::legendListName(g_db, inferred[0].build.deck.legend), kKaisa);
    EXPECT_STREQ(ex::toString(ex::CandidateSource::File), "file");
    EXPECT_STREQ(ex::toString(ex::CandidateSource::Generated), "generated");
    EXPECT_TRUE(ex::loadCandidateFiles(g_db, {}, kKaisa, 20261123).empty());
}

TEST_F(DeckExplorerTest, CandidateFilesAreRefusedWithAReason) {
    ExplorerScratch dir("refused");
    // Illegal: the first Main Deck line raised past the copy limit.
    std::string illegal = kaisaLegacyListText();
    const auto at = illegal.find("MainDeck:\n");
    ASSERT_NE(at, std::string::npos);
    const auto line = at + std::string("MainDeck:\n").size();
    illegal.replace(line, illegal.find(' ', line) - line, "9");
    writeText(dir.path / "illegal.txt", illegal);
    EXPECT_NE(refusal([&] { ex::loadCandidateFiles(g_db, {(dir.path / "illegal.txt").string()}, kKaisa, 20261123); })
                  .find("is not legal on 20261123"),
              std::string::npos);
    // Another legend's list.
    writeText(dir.path / "riven.txt", buildLegendDeck(g_db, kRivenExile).list);
    const std::string wrong =
        refusal([&] { ex::loadCandidateFiles(g_db, {(dir.path / "riven.txt").string()}, kKaisa, 20261123); });
    EXPECT_NE(wrong.find("has legend"), std::string::npos) << wrong;
    EXPECT_NE(wrong.find(kKaisa), std::string::npos) << wrong;
    // A second file of another legend than the first, with no --legend.
    writeText(dir.path / "kaisa.txt", kaisaLegacyListText());
    EXPECT_NE(refusal([&] {
                  ex::loadCandidateFiles(g_db, {(dir.path / "kaisa.txt").string(), (dir.path / "riven.txt").string()},
                                         "", 20261123);
              }).find("has legend"),
              std::string::npos);
    // A generated candidate's list file: by name, by case, or once written.
    for (const std::string stem : {"ranked_b3", "Anchor", "ranked b3"}) {
        writeText(dir.path / (stem + ".txt"), kaisaLegacyListText());
        EXPECT_NE(refusal([&] {
                      ex::loadCandidateFiles(g_db, {(dir.path / (stem + ".txt")).string()}, kKaisa, 20261123);
                  }).find("is a generated candidate's"),
                  std::string::npos)
            << stem;
    }
    // Two files that would share one list file: the same stem, or stems
    // that differ in case or in characters the written name replaces.
    writeText(dir.path / "other" / "kaisa.txt", kaisaLegacyListText());
    writeText(dir.path / "KAISA.txt", kaisaLegacyListText());
    writeText(dir.path / "my deck.txt", kaisaLegacyListText());
    writeText(dir.path / "my_deck.txt", kaisaLegacyListText());
    for (const auto& [a, b] : std::vector<std::pair<fs::path, fs::path>>{
             {dir.path / "kaisa.txt", dir.path / "other" / "kaisa.txt"},
             {dir.path / "kaisa.txt", dir.path / "KAISA.txt"},
             {dir.path / "my deck.txt", dir.path / "my_deck.txt"}}) {
        EXPECT_NE(refusal([&] { ex::loadCandidateFiles(g_db, {a.string(), b.string()}, kKaisa, 20261123); })
                      .find("is also another candidate file's"),
                  std::string::npos)
            << b;
    }
    EXPECT_EQ(ex::listFileStem("my deck's #1"), "my_deck_s__1");
    // A path with no file.
    EXPECT_NE(refusal([&] { ex::loadCandidateFiles(g_db, {(dir.path / "none.txt").string()}, kKaisa, 20261123); })
                  .find("no such file"),
              std::string::npos);
}

TEST_F(DeckExplorerTest, CandidateNeedsAGauntletNotHeadToHead) {
    std::vector<ex::Candidate> cands = {fakeCandidate("anchor", "a", true), fakeFileCandidate("mine", "m")};
    FakeRunner runner;
    ex::ExplorerConfig cfg;
    cfg.stages = {{"stage1", "s1", 2, false, 0}, {"stage2", "s2", 2, false, 2}, {"stage3", "s3", 2, true, 0}};
    const std::string why = refusal([&] { ex::runSuccessiveHalving(cands, {}, runner, cfg); });
    EXPECT_NE(why.find("--candidate"), std::string::npos) << why;
    EXPECT_NE(why.find("gauntlet"), std::string::npos) << why;
    EXPECT_TRUE(runner.calls.empty()) << "refused before any game";
}

TEST_F(DeckExplorerTest, CandidateNamedLikeAnOpponentIsRefused) {
    std::vector<ex::Candidate> cands = {fakeCandidate("anchor", "a", true), fakeFileCandidate("mine", "m")};
    std::vector<ex::Entrant> opps = {{"o1", {}, "", ""}, {"mine", {}, "", ""}};
    FakeRunner runner;
    ex::ExplorerConfig cfg;
    cfg.stages = {{"stage1", "s1", 2, false, 0}, {"stage2", "s2", 2, false, 2}, {"stage3", "s3", 2, true, 0}};
    const std::string why = refusal([&] { ex::runSuccessiveHalving(cands, opps, runner, cfg); });
    EXPECT_NE(why.find("'mine' has the name of a gauntlet opponent"), std::string::npos) << why;
    EXPECT_TRUE(runner.calls.empty()) << "refused before any game";
}

/// Eight generated candidates and one file candidate, `mine`, against two
/// opponents; `mine` beats everything.
struct PinnedSetup {
    std::vector<ex::Candidate> cands;
    std::vector<ex::Entrant> opps = {{"o1", {}, "", ""}, {"o2", {}, "", ""}};
    ex::ExplorerConfig cfg;
    PinnedSetup() {
        const std::vector<std::string> names = {"anchor", "legacy", "ranked_b3", "ranked_b6",
                                                "sleeper_b4", "sleeper_b6", "sleeper_agg", "alt_archetype"};
        for (std::size_t i = 0; i < names.size(); ++i)
            cands.push_back(fakeCandidate(names[i], std::to_string(i), i == 0, static_cast<double>(i)));
        cands.push_back(fakeFileCandidate("mine", "m"));
        cfg.base_seed = 1;
        cfg.stages = {{"stage1", "s1", 10, false, 0}, {"stage2", "s2", 15, false, 2}, {"stage3", "s3", 25, true, 0}};
    }
    void strengths(FakeRunner& r) const {
        r.strength = {{"anchor", 0},     {"legacy", -3},     {"ranked_b3", 1},   {"ranked_b6", 2}, {"sleeper_b4", -1},
                      {"sleeper_b6", 3}, {"sleeper_agg", -2}, {"alt_archetype", 1}, {"mine", 5},     {"o1", 0},
                      {"o2", 0}};
    }
};

bool hasCandidate(const ex::StageReport& s, const std::string& name) {
    return std::any_of(s.leaderboard.begin(), s.leaderboard.end(),
                       [&](const ex::CandidateResult& r) { return r.candidate == name; });
}

TEST_F(DeckExplorerTest, PinnedCandidateSkipsToTheFinalStageAndIsTheBaseline) {
    PinnedSetup setup;
    FakeRunner runner;
    setup.strengths(runner);
    std::vector<std::string> seen;
    setup.cfg.on_matchup = [&](const ex::MatchupProgress& p) {
        seen.push_back(p.stage + "|" + p.agent + "|" + p.candidate + "|" + p.result.opponent);
        EXPECT_EQ(p.result.wins + p.result.losses + p.result.draws + p.result.timeouts + p.result.errors,
                  2 * static_cast<int64_t>(p.result.scores.size()));
        EXPECT_GE(p.seconds, 0.0);
    };
    const ex::ExplorerReport r = ex::runSuccessiveHalving(setup.cands, setup.opps, runner, setup.cfg);
    ASSERT_EQ(r.stages.size(), 3u);
    EXPECT_FALSE(r.head_to_head);
    // Stages 1 and 2 play only generated candidates; stage 2 still keeps 2.
    EXPECT_FALSE(hasCandidate(r.stages[0], "mine"));
    EXPECT_EQ(r.stages[0].leaderboard.size(), 8u);
    EXPECT_FALSE(hasCandidate(r.stages[1], "mine"));
    EXPECT_EQ(r.stages[1].advanced.size(), 2u);
    // The final stage: the two survivors, the anchor and the file, with telemetry.
    const auto& fin = r.stages[2].leaderboard;
    ASSERT_TRUE(hasCandidate(r.stages[2], "mine"));
    EXPECT_TRUE(hasCandidate(r.stages[2], "anchor"));
    for (const std::string& a : r.stages[1].advanced) EXPECT_TRUE(hasCandidate(r.stages[2], a));
    const bool anchor_survived =
        std::count(r.stages[1].advanced.begin(), r.stages[1].advanced.end(), "anchor") > 0;
    EXPECT_EQ(fin.size(), anchor_survived ? 3u : 4u);
    for (const auto& c : fin) {
        EXPECT_TRUE(c.has_telemetry) << c.candidate;
        EXPECT_EQ(c.baseline, c.candidate == "mine") << c.candidate;
        EXPECT_EQ(c.source, c.candidate == "mine" ? ex::CandidateSource::File : ex::CandidateSource::Generated);
        EXPECT_EQ(c.scores.size(), 2u * 25 * 2);
    }
    // The file is the baseline: compared with, not judged, and recommended
    // while nothing beats it.
    EXPECT_EQ(r.baseline, "mine");
    EXPECT_EQ(r.verdicts.size(), fin.size() - 1);
    for (const auto& v : r.verdicts) EXPECT_NE(v.candidate, "mine");
    EXPECT_TRUE(std::any_of(r.verdicts.begin(), r.verdicts.end(), [](const auto& v) { return v.candidate == "anchor"; }));
    EXPECT_EQ(r.recommended, "mine");
    EXPECT_FALSE(r.failed);
    EXPECT_EQ(r.errors, 0);
    EXPECT_EQ(r.games, 2 * 2 * (10 * 8 + 15 * 4 + 25 * static_cast<int64_t>(fin.size())));
    // One progress call per matchup, in play order.
    ASSERT_EQ(seen.size(), 2u * (8 + 4 + fin.size()));
    EXPECT_EQ(seen.front(), "stage1|s1|anchor|o1");
    EXPECT_EQ(seen.back().substr(0, 9), "stage3|s3");
    // report.json carries the source, the baseline and per-pair scores.
    ex::ReportContext ctx;
    ctx.legend = kKaisa;
    ctx.candidates = setup.cands;
    const nlohmann::json j = nlohmann::json::parse(ex::reportJson(g_db, r, ctx));
    EXPECT_EQ(j["baseline"], "mine");
    EXPECT_EQ(j["failed"], false);
    bool found = false;
    for (const auto& c : j["candidates"]) {
        EXPECT_EQ(c["baseline"], c["name"] == "mine");
        EXPECT_EQ(c["source"], c["name"] == "mine" ? "file" : "generated");
        found = found || c["name"] == "mine";
    }
    EXPECT_TRUE(found);
    for (const auto& row : j["stages"][2]["leaderboard"]) {
        ASSERT_EQ(row["matchups"].size(), 2u);
        for (const auto& m : row["matchups"]) {
            ASSERT_EQ(m["scores"].size(), 25u);
            for (const auto& pair : m["scores"]) ASSERT_EQ(pair.size(), 2u);
            EXPECT_EQ(m["errors"], 0);
        }
        EXPECT_EQ(row["baseline"], row["candidate"] == "mine");
    }
}

TEST_F(DeckExplorerTest, BaselineSwitch) {
    PinnedSetup setup;
    {
        // --baseline anchor: the file is judged against the anchor.
        FakeRunner runner;
        setup.strengths(runner);
        setup.cfg.baseline = "anchor";
        const ex::ExplorerReport r = ex::runSuccessiveHalving(setup.cands, setup.opps, runner, setup.cfg);
        EXPECT_EQ(r.baseline, "anchor");
        for (const auto& v : r.verdicts) EXPECT_NE(v.candidate, "anchor");
        EXPECT_TRUE(std::any_of(r.verdicts.begin(), r.verdicts.end(), [](const auto& v) { return v.candidate == "mine"; }));
        for (const auto& c : r.stages.back().leaderboard) EXPECT_EQ(c.baseline, c.candidate == "anchor");
    }
    {
        // A baseline knocked out in stage 1 still plays the final stage.
        FakeRunner runner;
        setup.strengths(runner);
        setup.cfg.baseline = "legacy";
        const ex::ExplorerReport r = ex::runSuccessiveHalving(setup.cands, setup.opps, runner, setup.cfg);
        EXPECT_FALSE(std::count(r.stages[0].advanced.begin(), r.stages[0].advanced.end(), "legacy"));
        EXPECT_TRUE(hasCandidate(r.stages[2], "legacy"));
        EXPECT_EQ(r.baseline, "legacy");
    }
    {
        FakeRunner runner;
        setup.cfg.baseline = "nobody";
        EXPECT_NE(refusal([&] { ex::runSuccessiveHalving(setup.cands, setup.opps, runner, setup.cfg); })
                      .find("'nobody' names no candidate"),
                  std::string::npos);
        EXPECT_TRUE(runner.calls.empty()) << "refused before any game";
    }
    {
        // A name merged away as a duplicate is its keeper's.
        std::vector<ex::Candidate> cands = setup.cands;
        cands[2].aliases = {"ranked_b6_twin"};
        EXPECT_EQ(ex::resolveBaseline(cands, "ranked_b6_twin", false), cands[2].name);
        EXPECT_EQ(ex::resolveBaseline(cands, "", false), "mine");
        EXPECT_EQ(ex::resolveBaseline(cands, "", true), "mine") << "the caller refuses a file in head-to-head";
        // Head-to-head judges against the anchor, so no other baseline is taken.
        cands.pop_back();
        EXPECT_EQ(ex::resolveBaseline(cands, "", true), "anchor");
        EXPECT_EQ(ex::resolveBaseline(cands, "anchor", true), "anchor");
        EXPECT_NE(refusal([&] { ex::resolveBaseline(cands, "legacy", true); }).find("needs a gauntlet"),
                  std::string::npos);
        FakeRunner runner;
        ex::ExplorerConfig cfg = setup.cfg;
        cfg.baseline = "legacy";
        EXPECT_NE(refusal([&] { ex::runSuccessiveHalving(cands, {}, runner, cfg); }).find("needs a gauntlet"),
                  std::string::npos);
    }
    {
        // No file and no --baseline: the anchor, as before.
        FakeRunner runner;
        setup.strengths(runner);
        setup.cfg.baseline.clear();
        setup.cands.pop_back();
        const ex::ExplorerReport r = ex::runSuccessiveHalving(setup.cands, setup.opps, runner, setup.cfg);
        EXPECT_EQ(r.baseline, "anchor");
    }
}

TEST_F(DeckExplorerTest, SwapBuildsStartFromTheCandidate) {
    ExplorerScratch dir("start");
    const fs::path p = dir.path / "start.txt";
    writeText(p, kaisaLegacyListText());
    const auto files = ex::loadCandidateFiles(g_db, {p.string()}, kKaisa, 20261123);
    ASSERT_EQ(files.size(), 1u);
    const DeckSubmission& start = files[0].build.deck;

    // The builder: D_0 is the start list, so the build is within its budget of it.
    DeckBuildOptions o;
    o.mode = BuildMode::Ranked;
    o.swap_budget = 3;
    o.start_deck = start;
    o.start_name = p.string();
    const DeckBuild b = buildLegendDeck(g_db, kKaisa, o);
    EXPECT_LE(swapsBetween(b.deck, start), 3);
    EXPECT_EQ(static_cast<int>(b.swaps.size()), swapsBetween(b.deck, start));
    EXPECT_EQ(b.anchor_list, p.string());
    EXPECT_EQ(b.deck.battlefields, start.battlefields);
    for (const auto& sw : b.swaps) EXPECT_TRUE(fortyCards(start).count(sw.out_name)) << sw.out_name;
    o.swap_budget = 0;
    EXPECT_EQ(swapsBetween(buildLegendDeck(g_db, kKaisa, o).deck, start), 0);
    EXPECT_TRUE(b.anchor_replacements.empty());
    DeckBuildOptions other = o;
    other.start_deck = buildLegendDeck(g_db, kRivenExile).deck;
    EXPECT_NE(refusal([&] { buildLegendDeck(g_db, kKaisa, other); }).find("start list's legend"),
              std::string::npos);
    other.start_deck = start;
    other.start_deck->main_deck.pop_back();  // 38 cards
    EXPECT_NE(refusal([&] { buildLegendDeck(g_db, kKaisa, other); }).find("start list is not legal"),
              std::string::npos);

    // The candidates: the five swap builds start from the file; the anchor,
    // legacy and alt_archetype do not; the file is kept.
    const auto cands = ex::generateCandidates(g_db, kKaisa, DeckBuildOptions{}, {}, files);
    const std::set<std::string> swap_builds = {"ranked_b3", "ranked_b6", "sleeper_b4", "sleeper_b6", "sleeper_agg"};
    bool have_file = false;
    std::size_t specs = 0;
    for (const auto& c : cands) {
        specs += 1 + c.aliases.size();
        if (c.source == ex::CandidateSource::File) {
            have_file = true;
            EXPECT_EQ(c.name, "start");
            continue;
        }
        EXPECT_EQ(c.spec.options.start_deck.has_value(), swap_builds.count(c.name) > 0) << c.name;
        if (swap_builds.count(c.name)) {
            EXPECT_LE(swapsBetween(c.build.deck, start), c.spec.options.swap_budget) << c.name;
            EXPECT_EQ(c.build.anchor_list, "start") << c.name;
        }
    }
    EXPECT_TRUE(have_file);
    EXPECT_EQ(specs, 9u) << "eight generated specs and the file";
    EXPECT_EQ(cands.front().name, "anchor");
}

/// FakeRunner whose games for which `fails` is true did not finish.
class FlakyRunner : public FakeRunner {
public:
    std::function<bool(const ex::Entrant&, const ex::Entrant&, uint64_t)> fails;
    void play(const ex::Entrant& p1, const ex::Entrant& p2, int games, uint64_t base_seed,
              const std::string& agent, AggregateResults& out, CardTelemetryCollector* t) override {
        FakeRunner::play(p1, p2, games, base_seed, agent, out, t);
        for (GameRecord& g : out.games)
            if (fails && fails(p1, p2, g.seed)) {
                g.done = false;
                g.winner = PlayerId::None;
                g.timeout = false;
            }
    }
};

TEST_F(DeckExplorerTest, UnfinishedGameIsCountedNotThrown) {
    {
        FlakyRunner runner;
        runner.fails = [](const ex::Entrant& p1, const ex::Entrant& p2, uint64_t seed) {
            return p1.name == "cand" && p2.name == "o2" && seed == 13;
        };
        ex::Entrant cand{"cand", {}, "", ""};
        std::vector<ex::Entrant> opps = {{"o1", {}, "", ""}, {"o2", {}, "", ""}};
        const ex::CandidateResult r = ex::evaluateEntrant(cand, opps, runner, "random", 5, 11, false);
        EXPECT_EQ(r.errors, 1);
        EXPECT_EQ(r.wins + r.losses + r.draws + r.timeouts + r.errors, 20);
        ASSERT_EQ(r.matchups.size(), 2u);
        EXPECT_EQ(r.matchups[0].errors, 0);
        EXPECT_EQ(r.matchups[1].errors, 1);
        ASSERT_EQ(r.matchups[1].scores.size(), 5u);
        EXPECT_EQ(r.matchups[1].scores[2][0], 0) << "pair 2 (seed 13), game A: an error scores 0";
        // The per-pair scores are the flat scores, matchup by matchup.
        std::vector<int> flat;
        for (const auto& m : r.matchups)
            for (const auto& pr : m.scores) {
                flat.push_back(pr[0]);
                flat.push_back(pr[1]);
            }
        EXPECT_EQ(flat, r.scores);
    }
    PinnedSetup setup;
    {
        // One error in 320 stage-1 games is under 1%: the run goes on.
        FlakyRunner runner;
        setup.strengths(runner);
        runner.fails = [](const ex::Entrant& p1, const ex::Entrant& p2, uint64_t seed) {
            return p1.name == "legacy" && p2.name == "o1" && seed == 1;
        };
        const ex::ExplorerReport r = ex::runSuccessiveHalving(setup.cands, setup.opps, runner, setup.cfg);
        EXPECT_FALSE(r.failed);
        EXPECT_EQ(r.stages.size(), 3u);
        EXPECT_EQ(r.errors, 1);
        for (const auto& c : r.stages[0].leaderboard) EXPECT_EQ(c.errors, c.candidate == "legacy" ? 1 : 0);
    }
    {
        // Errors in the final stage: no-results for the gate, as draws and timeouts are.
        FlakyRunner runner;
        setup.strengths(runner);
        runner.fails = [](const ex::Entrant& p1, const ex::Entrant&, uint64_t seed) {
            return p1.name == "anchor" && seed == 20;  // seed 20 is played in stage 3 only
        };
        const ex::ExplorerReport r = ex::runSuccessiveHalving(setup.cands, setup.opps, runner, setup.cfg);
        ASSERT_FALSE(r.failed);
        EXPECT_EQ(r.errors, 2);
        const ex::CandidateResult* anchor = nullptr;
        for (const auto& c : r.stages.back().leaderboard)
            if (c.candidate == "anchor") anchor = &c;
        ASSERT_NE(anchor, nullptr);
        EXPECT_EQ(anchor->errors, 2);
        const auto v = std::find_if(r.verdicts.begin(), r.verdicts.end(),
                                    [](const auto& x) { return x.candidate == "anchor"; });
        ASSERT_NE(v, r.verdicts.end());
        const int64_t games = anchor->wins + anchor->losses + anchor->draws + anchor->timeouts + anchor->errors;
        EXPECT_EQ(games, 100);
        EXPECT_NEAR(v->gate.timeout_rate,
                    static_cast<double>(anchor->draws + anchor->timeouts + anchor->errors) / static_cast<double>(games),
                    1e-12);
    }
    {
        // Every game A of legacy fails: 20 of 320 (6.25%) stops the run after stage 1.
        FlakyRunner runner;
        setup.strengths(runner);
        runner.fails = [](const ex::Entrant& p1, const ex::Entrant&, uint64_t) { return p1.name == "legacy"; };
        const ex::ExplorerReport r = ex::runSuccessiveHalving(setup.cands, setup.opps, runner, setup.cfg);
        EXPECT_TRUE(r.failed);
        EXPECT_EQ(r.stages.size(), 1u);
        EXPECT_EQ(r.errors, 20);
        EXPECT_EQ(r.games, 320);
        EXPECT_TRUE(r.verdicts.empty());
        EXPECT_EQ(r.recommended, "mine");
        EXPECT_NE(r.failure.find("20 of 320 games"), std::string::npos) << r.failure;
        ex::ReportContext ctx;
        ctx.legend = kKaisa;
        ctx.candidates = setup.cands;
        EXPECT_NE(ex::formatReport(g_db, r, ctx).find("Run failed: "), std::string::npos);
        EXPECT_EQ(nlohmann::json::parse(ex::reportJson(g_db, r, ctx))["failed"], true);
    }
}

TEST_F(DeckExplorerTest, BatchRecordsAThrownGameWhenAsked) {
    GameConfig cfg;
    cfg.base_seed = 5;
    cfg.quiet = true;
    cfg.agent1_spec = cfg.agent2_spec = "no-such-agent";  // every game throws while seating
    for (int threads : {1, 2}) {
        AggregateResults agg;
        agg.record_games = true;
        agg.record_failures = true;
        BatchRunner(g_db, g_registry, threads).runBatch(kaisaAnchor(), kaisaLegacy(), 3, cfg, agg);
        ASSERT_EQ(agg.games.size(), 3u);
        for (std::size_t i = 0; i < 3; ++i) {
            EXPECT_FALSE(agg.games[i].done);
            EXPECT_EQ(agg.games[i].seed, 5u + i);
            EXPECT_NE(agg.games[i].reason.find("no-such-agent"), std::string::npos);
        }
        EXPECT_EQ(agg.games_completed.load(), 0);
    }
    AggregateResults strict;
    strict.record_games = true;
    EXPECT_THROW(BatchRunner(g_db, g_registry, 1).runBatch(kaisaAnchor(), kaisaLegacy(), 3, cfg, strict),
                 std::runtime_error);
}

}  // namespace riftbound::test::deck_explorer_pr3
