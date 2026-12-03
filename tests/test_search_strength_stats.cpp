// tools/search_strength_stats.h: the --pairs layout (each agent plays both
// seats and both decks within a pair), per-pair statistics (a pair counts
// only when both games completed), Wilson, and the whole-number flag parser.

#include <gtest/gtest.h>

#include "tools/search_strength_stats.h"

#include <cmath>
#include <stdexcept>
#include <vector>

namespace riftbound::test::search_strength_stats {

using namespace riftbound::search_strength;

TEST(SearchStrengthPairs, BothGamesOfAPairShareTheSetupAndSwapTheAgents) {
    const GameLayout g0 = gameLayout(/*paired=*/true, 0, 3, 7);
    const GameLayout g1 = gameLayout(/*paired=*/true, 1, 3, 7);
    EXPECT_TRUE(g0.a_in_seat1);
    EXPECT_FALSE(g1.a_in_seat1);
    // Same engine setup: seat 1 plays deck i, seat 2 deck j, both games.
    EXPECT_EQ(g0.seat1_deck, 3u);
    EXPECT_EQ(g0.seat2_deck, 7u);
    EXPECT_EQ(g1.seat1_deck, 3u);
    EXPECT_EQ(g1.seat2_deck, 7u);
    // So A plays deck 3 in game 0 and deck 7 in game 1 (both seats, both decks).
    const auto a_deck = [](const GameLayout& l) { return l.a_in_seat1 ? l.seat1_deck : l.seat2_deck; };
    EXPECT_EQ(a_deck(g0), 3u);
    EXPECT_EQ(a_deck(g1), 7u);
}

TEST(SearchStrengthPairs, UnpairedGamesKeepTheirOldLayout) {
    const GameLayout g0 = gameLayout(false, 0, 3, 7);
    const GameLayout g1 = gameLayout(false, 1, 3, 7);
    EXPECT_EQ(g0.seat1_deck, 3u);
    EXPECT_EQ(g0.seat2_deck, 7u);
    EXPECT_EQ(g1.seat1_deck, 7u);
    EXPECT_EQ(g1.seat2_deck, 3u);
}

TEST(SearchStrengthPairs, APairCountsOnlyWhenBothGamesCompleted) {
    const std::vector<GameScore> games = {
        {true, 1.0}, {true, 1.0},   // won pair
        {true, 1.0}, {true, 0.0},   // tied pair
        {true, 0.5}, {true, 0.0},   // lost pair (score 0.25)
        {true, 1.0}, {false, 0.0},  // half pair: dropped
    };
    const PairSummary s = summarizePairs(games);
    EXPECT_EQ(s.complete, 3);
    EXPECT_EQ(s.incomplete, 1);
    EXPECT_EQ(s.won, 1);
    EXPECT_EQ(s.tied, 1);
    EXPECT_EQ(s.lost, 1);
    EXPECT_NEAR(s.mean, (1.0 + 0.5 + 0.25) / 3.0, 1e-12);
    EXPECT_LE(s.ci.lo, s.mean);
    EXPECT_GE(s.ci.hi, s.mean);
    const Interval w = wilson(1.5, 3);
    EXPECT_DOUBLE_EQ(s.wilson.lo, w.lo);
    EXPECT_DOUBLE_EQ(s.wilson.hi, w.hi);
    EXPECT_THROW(summarizePairs({{true, 1.0}}), std::invalid_argument);
}

TEST(SearchStrengthPairs, NoCompletePairIsAnEmptySummary) {
    const PairSummary s = summarizePairs({{false, 0}, {true, 1}});
    EXPECT_EQ(s.complete, 0);
    EXPECT_EQ(s.incomplete, 1);
    EXPECT_DOUBLE_EQ(s.ci.lo, 0.0);
    EXPECT_DOUBLE_EQ(s.ci.hi, 1.0);
}

TEST(SearchStrengthPairs, PairedCiIsTheNormalIntervalOverPairs) {
    // Pair scores 1, ½, ½, ½: mean 0.625, sd 0.25, half-width 1.96*0.25/2.
    const PairSummary s =
        summarizePairs({{true, 1}, {true, 1}, {true, 1}, {true, 0},
                        {true, 0}, {true, 1}, {true, 0.5}, {true, 0.5}});
    EXPECT_EQ(s.complete, 4);
    EXPECT_NEAR(s.mean, 0.625, 1e-12);
    const double h = 1.96 * 0.25 / 2.0;
    EXPECT_NEAR(s.ci.lo, 0.625 - h, 1e-12);
    EXPECT_NEAR(s.ci.hi, 0.625 + h, 1e-12);
}

TEST(SearchStrengthPairs, WilsonMatchesHandValues) {
    const Interval a = wilson(5, 6);
    EXPECT_NEAR(a.lo, 0.436, 1e-3);
    EXPECT_NEAR(a.hi, 0.970, 1e-3);
    const Interval z = wilson(0, 0);
    EXPECT_EQ(z.lo, 0.0);
    EXPECT_EQ(z.hi, 1.0);
}

TEST(SearchStrengthFlags, WholeNumbersOnly) {
    EXPECT_EQ(parseWholeNumber("--pairs", "400"), 400);
    try {
        parseWholeNumber("--pairs", "abc");
        ADD_FAILURE() << "abc accepted";
    } catch (const std::invalid_argument& e) {
        EXPECT_STREQ(e.what(), "--pairs needs a whole number, got 'abc'");
    }
    EXPECT_THROW(parseWholeNumber("--pairs", "12x"), std::invalid_argument);
    EXPECT_THROW(parseWholeNumber("--games", ""), std::invalid_argument);
}

TEST(SearchStrengthFlags, RejectsSpaceAndPlusAndOutOfRange) {
    // stoll alone accepts all of these.
    for (const char* bad : {" 5", "\t5", "+5", "5 ", "- 5", "-", "+", "--5", "0x10", "1e3", "5.0"})
        EXPECT_THROW(parseWholeNumber("--pairs", bad), std::invalid_argument) << "'" << bad << "'";
    EXPECT_EQ(parseWholeNumber("--seed", "-3"), -3);
    EXPECT_EQ(parseWholeNumber("--seed", "0"), 0);

    // Range: [lo, hi] inclusive; a number too big for long long is a range error too.
    EXPECT_EQ(parseWholeNumber("--pairs", "2147483647", 0, 2147483647), 2147483647);
    EXPECT_EQ(parseWholeNumber("--pairs", "0", 0, 2147483647), 0);
    EXPECT_THROW(parseWholeNumber("--pairs", "2147483648", 0, 2147483647), std::invalid_argument);
    EXPECT_THROW(parseWholeNumber("--pairs", "-1", 0, 2147483647), std::invalid_argument);
    EXPECT_THROW(parseWholeNumber("--pairs", "99999999999999999999"), std::invalid_argument);
    try {
        parseWholeNumber("--pairs", "99999999999", 0, 2147483647);
        ADD_FAILURE() << "accepted";
    } catch (const std::invalid_argument& e) {
        EXPECT_STREQ(e.what(),
                     "--pairs must be between 0 and 2147483647, got '99999999999'");
    }
    try {
        parseWholeNumber("--pairs", " 5");
        ADD_FAILURE() << "accepted";
    } catch (const std::invalid_argument& e) {
        EXPECT_STREQ(e.what(), "--pairs needs a whole number, got ' 5'");
    }
}

}  // namespace riftbound::test::search_strength_stats
