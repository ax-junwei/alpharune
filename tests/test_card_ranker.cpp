// Card features, the card value-efficiency ranker, and the explicit-date
// legality hooks deckbuilding search uses (DeckValidator::validateOn,
// DeckModel::isLegalSwap).

#include <gtest/gtest.h>

#include "cards/card_registry.h"
#include "core/card_db.h"
#include "rules/card_features.h"
#include "rules/card_ranker.h"
#include "rules/deck_builder.h"
#include "rules/deck_model.h"
#include "rules/deck_validator.h"
#include "rules/random_deck.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <string>
#include <thread>
#include <vector>

namespace riftbound::test::card_ranker {

CardRegistry g_registry;
CardDB g_db;

constexpr int kRadiance = 20261123;
constexpr int kDayBefore = 20261122;

class CardRankerTest : public ::testing::Test {
public:
    static void SetUpTestSuite() {
        g_registry.loadAll();
        g_db.buildFromClasses(g_registry);
    }
};

/// A card that exists only in this test: the text decides its profile.
CardDef synthetic(CardType type, int energy, const std::string& text, int might = 0,
                  int power = 0) {
    CardDef d;
    d.id = CardDefId::fromRaw(900000);
    d.def_id = "test-001-001";
    d.name = "Synthetic";
    d.card_type = type;
    d.energy_cost = energy;
    d.power_cost = power;
    d.might = might;
    d.ability_text = text;
    return d;
}

const CardDef& named(const char* name) {
    const CardDef* d = g_db.findByName(name);
    if (!d) throw std::runtime_error(std::string("missing card ") + name);
    return *d;
}

std::string repoFile(const std::string& rel) {
    std::vector<std::filesystem::path> bases;
    if (const char* root = std::getenv("RIFTBOUND_ROOT")) bases.emplace_back(root);
    for (const char* prefix : {".", "..", "../.."}) bases.emplace_back(prefix);
    for (const auto& base : bases) {
        const auto p = base / rel;
        if (std::filesystem::exists(p)) return p.string();
    }
    return {};
}

// ─── Text helpers and profile extraction ────────────────────────────────────

TEST_F(CardRankerTest, StripParentheticalsRemovesNestedReminderText) {
    EXPECT_EQ(card_text::stripParentheticals("[Shield] (+2 [M] (while defending).) Draw 1."),
              "[Shield]  Draw 1.");
    // An unmatched ")" is kept (deck_breakdown has always read it so); an
    // unclosed "(" drops the rest.
    EXPECT_EQ(card_text::stripParentheticals("a) b (c"), "a) b ");
}

TEST_F(CardRankerTest, ReminderTextNeverTriggersAFeature) {
    const std::string gloss =
        "(When you play me, draw 2, kill an enemy unit, stun it, and play a unit from your "
        "trash, ignoring its cost. Your spells cost [2] less. Play three 1 [M] Recruit unit tokens.)";
    const CardEffectProfile reminder = extractCardEffectProfile(
        synthetic(CardType::Unit, 3, "[Tank] " + gloss, 3));
    EXPECT_FALSE(reminder.draw);
    EXPECT_EQ(reminder.cards_drawn, 0);
    EXPECT_FALSE(reminder.removal);
    EXPECT_FALSE(reminder.stun);
    EXPECT_FALSE(reminder.free_play);
    EXPECT_FALSE(reminder.recursion);
    EXPECT_EQ(reminder.cost_discount, 0.0);
    EXPECT_EQ(reminder.tokens, 0);

    // The same words outside parentheses are read.
    std::string printed = gloss.substr(1, gloss.size() - 2);
    const CardEffectProfile real = extractCardEffectProfile(synthetic(CardType::Unit, 3, printed, 3));
    EXPECT_TRUE(real.draw);
    EXPECT_EQ(real.cards_drawn, 2);
    EXPECT_TRUE(real.removal);
    EXPECT_TRUE(real.stun);
    EXPECT_TRUE(real.free_play);
    EXPECT_TRUE(real.cheat_from_trash);
    EXPECT_TRUE(real.recursion);
    EXPECT_DOUBLE_EQ(real.cost_discount, 2.0);
    EXPECT_EQ(real.tokens, 3);
}

TEST_F(CardRankerTest, DrawTriggerIsNotADraw) {
    const std::string text = "When you draw your second card each turn, give a friendly unit +2 [M] this turn.";
    EXPECT_EQ(card_text::scanDraws(card_text::lowerCopy(text), false).blind, 1)
        << "deck_breakdown keeps its older reading";
    EXPECT_EQ(card_text::scanDraws(card_text::lowerCopy(text), true).blind, 0);
    const CardEffectProfile p = extractCardEffectProfile(synthetic(CardType::Unit, 2, text, 2));
    EXPECT_FALSE(p.draw);
    EXPECT_TRUE(p.changes_might);
}

TEST_F(CardRankerTest, RepeatableDrawIsToldFromOneShotDraw) {
    const auto start = extractCardEffectProfile(
        synthetic(CardType::Unit, 3, "At the start of your Beginning Phase, draw 1.", 2));
    EXPECT_TRUE(start.draw);
    EXPECT_TRUE(start.repeatable_draw);

    const auto tap = extractCardEffectProfile(
        synthetic(CardType::Gear, 2, "[1], [E]: Draw 1."));
    EXPECT_TRUE(tap.repeatable_draw);

    const auto etb = extractCardEffectProfile(
        synthetic(CardType::Unit, 3, "When you play me, draw 1.", 2));
    EXPECT_TRUE(etb.draw);
    EXPECT_FALSE(etb.repeatable_draw);

    const auto spell = extractCardEffectProfile(synthetic(CardType::Spell, 2, "Draw 2."));
    EXPECT_EQ(spell.cards_drawn, 2);
    EXPECT_FALSE(spell.repeatable_draw);

    // Alternatives are one draw, the larger.
    const auto either = extractCardEffectProfile(synthetic(
        CardType::Spell, 2, "If you do, draw 2. Otherwise, draw 1."));
    EXPECT_EQ(either.cards_drawn, 2);
}

TEST_F(CardRankerTest, CostDiscountsAreReadAndCostLimitsAreNot) {
    const auto self = extractCardEffectProfile(
        synthetic(CardType::Unit, 5, "I cost [2] less if an opponent controls a stunned unit.", 5));
    EXPECT_DOUBLE_EQ(self.self_discount, 2.0);
    EXPECT_DOUBLE_EQ(self.cost_discount, 0.0);

    const auto next = extractCardEffectProfile(synthetic(
        CardType::Unit, 3, "When you play me, the next spell you play this turn costs [5] less.", 2));
    EXPECT_DOUBLE_EQ(next.cost_discount, 5.0);
    EXPECT_FALSE(next.repeatable_discount);

    const auto aura = extractCardEffectProfile(
        synthetic(CardType::Unit, 4, "Your Dragons' Energy costs are reduced by [2], to a minimum of [1].", 3));
    EXPECT_DOUBLE_EQ(aura.cost_discount, 2.0);
    EXPECT_TRUE(aura.repeatable_discount);

    const auto power = extractCardEffectProfile(synthetic(
        CardType::Unit, 3, "When you play your first card each turn, the next card you play this turn costs [2][A][A] less.", 2));
    EXPECT_DOUBLE_EQ(power.cost_discount, 2.0 + 2 * 1.6);

    const auto limit = extractCardEffectProfile(synthetic(
        CardType::Unit, 4, "When you play me, you may kill a gear with Energy cost [4] or less.", 4));
    EXPECT_DOUBLE_EQ(limit.cost_discount, 0.0);
    EXPECT_DOUBLE_EQ(limit.self_discount, 0.0);
    EXPECT_TRUE(limit.removal);

    // [Level] alternatives: the larger self-discount, not the sum.
    const auto level = extractCardEffectProfile(synthetic(
        CardType::Spell, 5, "Draw 2.\n[Level 6][>] This costs [2] less.\n[Level 11][>] This costs [4] less instead."));
    EXPECT_DOUBLE_EQ(level.self_discount, 4.0);

    // A tribal "if you choose a ..." self-discount is too conditional to count.
    const auto tribal = extractCardEffectProfile(synthetic(
        CardType::Spell, 2,
        "This costs [2] less if you choose a Bird, Cat, Dog, or Poro.\nDraw 1."));
    EXPECT_DOUBLE_EQ(tribal.self_discount, 0.0);
    EXPECT_DOUBLE_EQ(tribal.cost_discount, 0.0);
    // Board-state conditions are still a self-discount (realization haircuts them).
    const auto board = extractCardEffectProfile(synthetic(
        CardType::Spell, 3, "This costs [2] less if you control a gear.\nDraw 1."));
    EXPECT_DOUBLE_EQ(board.self_discount, 2.0);
}

TEST_F(CardRankerTest, SacrificeIsNotRemovalAndRecycleCostIsNotRecursion) {
    const auto sac = extractCardEffectProfile(synthetic(
        CardType::Spell, 1, "As an additional cost to play this, kill a friendly unit.\nDraw 2."));
    EXPECT_FALSE(sac.removal);
    EXPECT_TRUE(sac.additional_cost);
    const auto rig = extractCardEffectProfile(synthetic(
        CardType::Gear, 4, "[1][R], Recycle a unit from your trash, [E]: Play a 3 [M] Mech unit token to your base."));
    EXPECT_FALSE(rig.recursion);
    EXPECT_EQ(rig.tokens, 1);
}

TEST_F(CardRankerTest, ProfilesAreDeterministic) {
    for (const auto& [id, def] : g_db.all()) {
        const auto a = profileToJson(extractCardEffectProfile(def));
        const auto b = profileToJson(extractCardEffectProfile(def));
        ASSERT_EQ(a, b) << def.name;
    }
}

TEST_F(CardRankerTest, OverrideByNameOrDefIdSetsFields) {
    CardValueWeights w = defaultCardValueWeights();
    const CardDef& card = named("Hextech Ray");
    w.overrides[card_text::lowerCopy(card.name)] = {{"repeatable_draw", true}, {"cards_drawn", 3},
                                                    {"bogus", 1}, {"draw", "wrong type"}};
    const CardRanker ranker(g_db, w);
    const CardEffectProfile p = ranker.profile(card);
    EXPECT_TRUE(p.overridden);
    EXPECT_TRUE(p.repeatable_draw);
    EXPECT_EQ(p.cards_drawn, 3);
    EXPECT_GT(ranker.scoreCard(card).draw_value, CardRanker(g_db).scoreCard(card).draw_value);

    CardValueWeights by_id = defaultCardValueWeights();
    by_id.overrides[card_text::lowerCopy(card.def_id)] = {{"counter", true}};
    EXPECT_TRUE(CardRanker(g_db, by_id).profile(card).counter);
}

// ─── Scores ─────────────────────────────────────────────────────────────────

TEST_F(CardRankerTest, EffectiveCostFollowsTheFormula) {
    const CardRanker ranker(g_db);
    const auto plain = ranker.scoreCard(synthetic(CardType::Unit, 3, "", 3, 1));
    EXPECT_DOUBLE_EQ(plain.effective_cost, 3.0 + 1.6);
    const auto zero = ranker.scoreCard(synthetic(CardType::Spell, 0, "Draw 1."));
    EXPECT_DOUBLE_EQ(zero.effective_cost, 0.5);
    const auto extra = ranker.scoreCard(
        synthetic(CardType::Spell, 2, "As an additional cost to play this, discard 1.\nDraw 2."));
    EXPECT_DOUBLE_EQ(extra.tempo_penalty, 1.5);
    EXPECT_DOUBLE_EQ(extra.effective_cost, 3.5);
    const auto cheap = ranker.scoreCard(
        synthetic(CardType::Unit, 5, "I cost [2] less if you control a facedown card.", 5));
    EXPECT_DOUBLE_EQ(cheap.self_discount, 1.2);  // realized at 0.6
    EXPECT_DOUBLE_EQ(cheap.effective_cost, 3.8);
}

TEST_F(CardRankerTest, DrawFreePlayAndDiscountStaplesBeatVanillaOfTheSameBand) {
    const CardRanker ranker(g_db);
    const auto vanilla = ranker.scoreCard(synthetic(CardType::Unit, 3, "", 3));
    const auto draw = ranker.scoreCard(
        synthetic(CardType::Unit, 3, "At the start of your Beginning Phase, draw 1.", 3));
    const auto cheat = ranker.scoreCard(synthetic(
        CardType::Unit, 3, "When you play me, you may play a unit from your trash, ignoring its Energy cost.", 3));
    const auto discount = ranker.scoreCard(
        synthetic(CardType::Unit, 3, "Your spells cost [1] less.", 3));
    EXPECT_GT(draw.raw_efficiency, vanilla.raw_efficiency);
    EXPECT_GT(cheat.raw_efficiency, vanilla.raw_efficiency);
    EXPECT_GT(discount.raw_efficiency, vanilla.raw_efficiency);
    // Repeatable draw is worth 1.7x the same one-shot draw.
    const auto once = ranker.scoreCard(synthetic(CardType::Unit, 3, "When you play me, draw 1.", 3));
    EXPECT_NEAR(draw.draw_value, 1.7 * once.draw_value, 1e-9);
    EXPECT_NEAR(once.draw_value, 1.8 * 1.0, 1e-9);  // the card drawn, not also a card "seen"

    // Over the real pool: in each (type, band) with both, cards carrying draw,
    // free plays or discounts average a higher E than cards with no feature.
    const auto ranked = ranker.rank(kInvalidId, Playrates{});
    std::map<std::pair<int, int>, std::pair<double, int>> engine, filler;
    for (const auto& s : ranked) {
        const auto& p = s.profile;
        const bool is_engine = p.draw || p.free_play || p.cost_discount > 0 || p.tokens > 0;
        const bool is_filler = s.profile.featureNames().empty();
        auto key = std::make_pair(static_cast<int>(s.card_type), s.energy_band);
        if (is_engine) { engine[key].first += s.efficiency; ++engine[key].second; }
        if (is_filler) { filler[key].first += s.efficiency; ++filler[key].second; }
    }
    int compared = 0;
    for (const auto& [key, e] : engine) {
        auto f = filler.find(key);
        if (f == filler.end()) continue;
        ++compared;
        EXPECT_GT(e.first / e.second, f->second.first / f->second.second)
            << "type " << key.first << " band " << key.second;
    }
    EXPECT_GT(compared, 3);
}

TEST_F(CardRankerTest, RankingIsDeterministicAndSorted) {
    const auto a = CardRanker(g_db).rank(kInvalidId, Playrates{});
    const auto b = CardRanker(g_db).rank(kInvalidId, Playrates{});
    ASSERT_EQ(a.size(), b.size());
    ASSERT_FALSE(a.empty());
    for (size_t i = 0; i < a.size(); ++i) {
        ASSERT_EQ(a[i].id, b[i].id) << i;
        ASSERT_EQ(a[i].rank, static_cast<int>(i) + 1);
        ASSERT_DOUBLE_EQ(a[i].efficiency, b[i].efficiency);
        if (i > 0) {
            ASSERT_GE(a[i - 1].efficiency, a[i].efficiency);
        }
    }
    EXPECT_EQ(cardRankingToJson(a, 0, {}).dump(), cardRankingToJson(b, 0, {}).dump());
    // E is relative to its band: each (type, band) averages 1.
    std::map<std::pair<int, int>, std::pair<double, int>> bands;
    for (const auto& s : a) {
        auto& m = bands[{static_cast<int>(s.card_type), s.energy_band}];
        m.first += s.efficiency;
        ++m.second;
    }
    for (const auto& [key, m] : bands) EXPECT_NEAR(m.first / m.second, 1.0, 1e-9);
}

// ─── Pool: bans, tokens, legend ─────────────────────────────────────────────

TEST_F(CardRankerTest, PoolExcludesCardsBannedOn20261123AndTokens) {
    const CardRanker ranker(g_db);
    ASSERT_EQ(ranker.weights().legality_date, kRadiance);
    const auto pool = ranker.candidatePool(kInvalidId);
    const std::set<CardDefId> in(pool.begin(), pool.end());
    for (CardDefId id : pool) {
        const CardDef& d = g_db.get(id);
        EXPECT_FALSE(d.bannedOn(kRadiance)) << d.name;
        EXPECT_FALSE(d.isTokenCard()) << d.name;
        EXPECT_TRUE(isMainDeckType(d)) << d.name;
    }
    const CardDef& brynhir = named("Brynhir Thundersong");  // banned from 20261123
    const CardDef& ekko = named("Ekko, Recurrent");         // banned on every date
    EXPECT_FALSE(in.count(brynhir.id));
    EXPECT_FALSE(in.count(ekko.id));
    int tokens = 0;
    for (const auto& [id, d] : g_db.all()) {
        if (d.isTokenCard() && isMainDeckType(d)) {
            ++tokens;
            EXPECT_FALSE(in.count(id)) << d.name;
        }
    }
    EXPECT_GT(tokens, 0) << "the registry has token unit/gear cards to exclude";

    // The date is the weights', not the process clock: the day before, the
    // scheduled ban has not started and the global date is untouched.
    const int global_before = legalityDate();
    CardValueWeights early = defaultCardValueWeights();
    early.legality_date = kDayBefore;
    const auto early_pool = CardRanker(g_db, early).candidatePool(kInvalidId);
    EXPECT_NE(std::find(early_pool.begin(), early_pool.end(), brynhir.id), early_pool.end());
    EXPECT_EQ(std::find(early_pool.begin(), early_pool.end(), ekko.id), early_pool.end());
    EXPECT_EQ(legalityDate(), global_before);
}

TEST_F(CardRankerTest, LegendPoolStaysInsideTheLegendsIdentity) {
    const CardDef& legend = named("Deceiver");
    const CardRanker ranker(g_db);
    const auto pool = ranker.candidatePool(legend.id);
    ASSERT_FALSE(pool.empty());
    EXPECT_LT(pool.size(), ranker.candidatePool(kInvalidId).size());
    for (CardDefId id : pool) {
        const CardDef& d = g_db.get(id);
        EXPECT_TRUE(isLegendPoolCard(d, legend, kRadiance)) << d.name;
    }
    EXPECT_THROW(ranker.candidatePool(named("Hextech Ray").id), std::invalid_argument);
}

TEST_F(CardRankerTest, PlayratesAndSleepersComeFromSavedLists) {
    const auto dir = std::filesystem::temp_directory_path() / "riftbound-card-ranker-lists";
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    auto write = [&](const char* file, const char* extra) {
        std::ofstream out(dir / file);
        out << "# a comment line\nLegend:\n1 Deceiver\n\nChampion:\n1 LeBlanc, Fragmented\n\n"
               "MainDeck:\n3 Soaring Scout\n"
            << extra << "\n";
    };
    write("a.txt", "3 Unsung Hero");
    write("b.txt", "");
    {
        std::ofstream out(dir / "other.txt");  // another legend's list
        out << "Legend:\n1 Kai'Sa, Daughter of the Void\n\nMainDeck:\n3 Unsung Hero\n";
    }
    const CardDef& legend = named("Deceiver");
    const Playrates rates = computePlayrates(g_db, legend.id, {dir.string()});
    EXPECT_EQ(rates.lists, 2);
    EXPECT_DOUBLE_EQ(rates.of("Soaring Scout"), 1.0);
    EXPECT_DOUBLE_EQ(rates.of("unsung hero"), 0.5);
    EXPECT_DOUBLE_EQ(rates.of("Not A Card"), 0.0);
    const Playrates all = computePlayrates(g_db, kInvalidId, {dir.string()});
    EXPECT_EQ(all.lists, 3);
    EXPECT_NEAR(all.of("Unsung Hero"), 2.0 / 3.0, 1e-12);

    const auto ranked = CardRanker(g_db).rank(legend.id, rates);
    bool saw_staple = false, saw_unplayed = false;
    for (const auto& s : ranked) {
        EXPECT_TRUE(s.playrate_known);
        if (s.name == "Soaring Scout") {
            saw_staple = true;
            EXPECT_FALSE(s.sleeper_eligible);
            EXPECT_EQ(s.sleeper, 0.0);
        } else if (s.playrate == 0.0) {
            saw_unplayed = true;
            EXPECT_TRUE(s.sleeper_eligible);
            EXPECT_DOUBLE_EQ(s.sleeper, s.efficiency);
        }
    }
    EXPECT_TRUE(saw_staple);
    EXPECT_TRUE(saw_unplayed);

    // No lists: playrate unknown, every card a sleeper candidate.
    const auto none = CardRanker(g_db).rank(legend.id, computePlayrates(g_db, legend.id, {}));
    for (const auto& s : none) {
        EXPECT_FALSE(s.playrate_known);
        EXPECT_TRUE(s.sleeper_eligible);
    }
    std::filesystem::remove_all(dir);
}

// ─── Weights file ───────────────────────────────────────────────────────────

TEST_F(CardRankerTest, ShippedWeightsFileMatchesCompiledDefaults) {
    const std::string path = repoFile("configs/card_value_weights.json");
    if (path.empty()) {
        GTEST_SKIP() << "configs/card_value_weights.json not found (set RIFTBOUND_ROOT)";
    }
    const CardValueWeights file = loadCardValueWeights(path);
    nlohmann::json a = cardValueWeightsToJson(file);
    nlohmann::json b = cardValueWeightsToJson(defaultCardValueWeights());
    EXPECT_EQ(a, b) << "edit both configs/card_value_weights.json and CardValueWeights";
    const auto d = defaultCardValueWeights();
    EXPECT_DOUBLE_EQ(d.w_draw, 1.8);
    EXPECT_DOUBLE_EQ(d.predict, 0.15);
    EXPECT_DOUBLE_EQ(d.dig_per_card, 0.15);
    EXPECT_DOUBLE_EQ(d.repeatable_draw_multiplier, 1.7);
    EXPECT_DOUBLE_EQ(d.w_free, 2.0);
    EXPECT_DOUBLE_EQ(d.w_discount, 2.2);
    EXPECT_DOUBLE_EQ(d.w_baseline, 1.0);
    EXPECT_DOUBLE_EQ(d.might_per_point, 0.45);
    EXPECT_DOUBLE_EQ(d.removal, 1.8);
    EXPECT_DOUBLE_EQ(d.damage, 1.25);
    EXPECT_DOUBLE_EQ(d.tempo_penalty_temporary, 1.2);
    EXPECT_DOUBLE_EQ(d.tempo_penalty_additional_cost, 1.5);
    EXPECT_DOUBLE_EQ(d.self_discount_realization, 0.6);
    EXPECT_DOUBLE_EQ(d.power_coeff, 1.6);
    EXPECT_DOUBLE_EQ(d.min_cost, 0.5);
    EXPECT_DOUBLE_EQ(d.sleeper_playrate_threshold, 0.15);
    EXPECT_DOUBLE_EQ(d.sleeper_exponent, 0.75);
    ASSERT_TRUE(d.overrides.count("undying loyalty"));
    EXPECT_EQ(d.overrides.at("undying loyalty"),
              (nlohmann::json{{"free_play", false}, {"self_discount", 0}}));
}

TEST_F(CardRankerTest, WeightsJsonRoundTripsAndRejectsWrongTypes) {
    CardValueWeights w = defaultCardValueWeights();
    w.w_draw = 3.0;
    w.energy_band_edges = {2, 4};
    w.overrides["hextech ray"] = {{"counter", true}};
    const CardValueWeights back = cardValueWeightsFromJson(cardValueWeightsToJson(w));
    EXPECT_EQ(cardValueWeightsToJson(back), cardValueWeightsToJson(w));
    EXPECT_THROW(cardValueWeightsFromJson({{"card_draw", {{"weight", "high"}}}}), std::runtime_error);
    EXPECT_THROW(cardValueWeightsFromJson(nlohmann::json::array()), std::runtime_error);
    // A partial file keeps the other defaults.
    const CardValueWeights partial = cardValueWeightsFromJson({{"free_cards", {{"weight", 9.0}}}});
    EXPECT_DOUBLE_EQ(partial.w_free, 9.0);
    EXPECT_DOUBLE_EQ(partial.w_draw, 1.8);
}

// PR #53 follow-up: a partial custom JSON starts from the compiled-in
// defaults, so it does not drop the Undying Loyalty override; its own
// overrides are merged over the default ones.
TEST_F(CardRankerTest, PartialWeightsJsonKeepsUndyingLoyaltyOverride) {
    const nlohmann::json undying = {{"free_play", false}, {"self_discount", 0}};
    const CardValueWeights partial = cardValueWeightsFromJson({{"card_draw", {{"weight", 2.0}}}});
    ASSERT_TRUE(partial.overrides.count("undying loyalty"));
    EXPECT_EQ(partial.overrides.at("undying loyalty"), undying);
    EXPECT_DOUBLE_EQ(partial.w_draw, 2.0);

    const CardValueWeights more =
        cardValueWeightsFromJson({{"overrides", {{"Hextech Ray", {{"counter", true}}}}}});
    ASSERT_TRUE(more.overrides.count("undying loyalty"));
    EXPECT_EQ(more.overrides.at("undying loyalty"), undying);
    ASSERT_TRUE(more.overrides.count("hextech ray"));
    EXPECT_EQ(more.overrides.at("hextech ray"), (nlohmann::json{{"counter", true}}));

    // A file that patches Undying Loyalty itself wins.
    const CardValueWeights patched =
        cardValueWeightsFromJson({{"overrides", {{"Undying Loyalty", {{"free_play", true}}}}}});
    EXPECT_EQ(patched.overrides.at("undying loyalty"), (nlohmann::json{{"free_play", true}}));
}

// ─── DeckValidator::validateOn ──────────────────────────────────────────────

/// A deck legal on both dates whose legend can hold `card`, with `card` added
/// to the sideboard.
DeckSubmission deckHolding(const CardDef& card) {
    const RandomDeckBuilder builder(g_db, kDayBefore);
    for (uint64_t seed = 1; seed < 4000; ++seed) {
        DeckSubmission deck = builder.build(seed);
        const CardDef& legend = g_db.get(deck.legend);
        if (!isLegendPoolCard(card, legend, kDayBefore)) continue;
        bool clean = true;
        for (CardDefId id : deck.main_deck) clean = clean && !g_db.get(id).bannedOn(kRadiance);
        for (CardDefId id : deck.battlefields) clean = clean && !g_db.get(id).bannedOn(kRadiance);
        for (CardDefId id : deck.rune_deck) clean = clean && !g_db.get(id).bannedOn(kRadiance);
        clean = clean && !legend.bannedOn(kRadiance) &&
                !g_db.get(deck.chosen_champion).bannedOn(kRadiance);
        if (!clean) continue;
        deck.sideboard.push_back(card.id);
        return deck;
    }
    return {};
}

bool namesBan(const ValidationResult& r, const std::string& name) {
    for (const auto& e : r.errors)
        if (e.find("Banned") != std::string::npos && e.find(name) != std::string::npos) return true;
    return false;
}

TEST_F(CardRankerTest, ValidateOnJudgesAnExplicitDateWithoutTheGlobalClock) {
    const CardDef& hook = named("Baited Hook");  // banned from 20261123
    const DeckSubmission deck = deckHolding(hook);
    ASSERT_NE(deck.legend, kInvalidId) << "no seed deck can hold Baited Hook";

    setLegalityDate(0);
    const int global = legalityDate();
    const DeckValidator validator(g_db);
    const ValidationResult early = validator.validateOn(deck, kDayBefore);
    EXPECT_TRUE(early.is_legal) << (early.errors.empty() ? "" : early.errors.front());
    const ValidationResult late = validator.validateOn(deck, kRadiance);
    EXPECT_FALSE(late.is_legal);
    EXPECT_TRUE(namesBan(late, "Baited Hook"));
    EXPECT_EQ(legalityDate(), global) << "validateOn does not move the process clock";
    EXPECT_TRUE(validator.isBannedOn(hook.id, kRadiance));
    EXPECT_FALSE(validator.isBannedOn(hook.id, kDayBefore));

    // validate() is validateOn(today).
    setLegalityDate(kDayBefore);
    EXPECT_EQ(validator.validate(deck).is_legal, validator.validateOn(deck, kDayBefore).is_legal);
    setLegalityDate(kRadiance);
    EXPECT_EQ(validator.validate(deck).errors, validator.validateOn(deck, kRadiance).errors);
    setLegalityDate(0);

    // Many threads, two dates, one validator: each sees its own date.
    std::atomic<int> wrong{0};
    std::vector<std::thread> threads;
    for (int t = 0; t < 8; ++t) {
        threads.emplace_back([&, t] {
            const int date = t % 2 ? kRadiance : kDayBefore;
            for (int i = 0; i < 25; ++i)
                if (validator.validateOn(deck, date).is_legal != (date == kDayBefore)) ++wrong;
        });
    }
    for (auto& th : threads) th.join();
    EXPECT_EQ(wrong.load(), 0);

    DeckValidator wild(g_db);
    wild.setWild(true);
    EXPECT_TRUE(wild.validateOn(deck, kRadiance).is_legal);
}

// ─── DeckModel::isLegalSwap ─────────────────────────────────────────────────

CopyCounts countsOf(const DeckSubmission& deck) {
    CopyCounts counts;
    for (CardDefId id : deck.main_deck) counts.add(g_db.get(id));
    if (deck.chosen_champion != kInvalidId) counts.add(g_db.get(deck.chosen_champion));
    for (CardDefId id : deck.sideboard) counts.add(g_db.get(id));
    return counts;
}

TEST_F(CardRankerTest, IsLegalSwapAgreesWithTheValidator) {
    const DeckModel model(g_db, kRadiance);
    const DeckValidator validator(g_db);
    std::vector<CardDefId> all_ids;
    for (const auto& [id, d] : g_db.all()) all_ids.push_back(id);
    std::sort(all_ids.begin(), all_ids.end());

    int checked = 0, legal = 0;
    for (int date : {kDayBefore, kRadiance}) {
        const RandomDeckBuilder builder(g_db, date);
        for (uint64_t seed = 1; seed <= 6; ++seed) {
            const DeckSubmission deck = builder.build(seed);
            ASSERT_TRUE(validator.validateOn(deck, date).is_legal);
            const CopyCounts counts = countsOf(deck);
            // Candidates: the legend's pool on that date, plus every 7th card of
            // the registry (other identities, tokens, runes, banned cards).
            std::vector<CardDefId> adds = DeckModel(g_db, date).poolFor(deck.legend).cards;
            for (size_t i = seed; i < all_ids.size(); i += 7) adds.push_back(all_ids[i]);
            for (size_t r = 0; r < deck.main_deck.size(); r += 5) {
                const CardDefId out = deck.main_deck[r];
                for (size_t a = r % 3; a < adds.size(); a += 3) {
                    const CardDefId in = adds[a];
                    DeckSubmission swapped = deck;
                    swapped.main_deck[r] = in;
                    const bool expect = validator.validateOn(swapped, date).is_legal;
                    const bool got = model.isLegalSwap(deck, counts, deck.legend, out, in, date);
                    ASSERT_EQ(got, expect) << "seed " << seed << " date " << date << ": "
                                           << g_db.get(out).name << " -> " << g_db.get(in).name;
                    ++checked;
                    legal += got;
                }
            }
        }
    }
    EXPECT_GT(checked, 1000);
    EXPECT_GT(legal, 100);
    EXPECT_LT(legal, checked);
}

TEST_F(CardRankerTest, IsLegalSwapRejectsBannedTokenAndOverLimitCards) {
    const DeckModel model(g_db, kRadiance);
    const CardDef& hook = named("Baited Hook");
    DeckSubmission deck = deckHolding(hook);
    ASSERT_NE(deck.legend, kInvalidId);
    deck.sideboard.clear();
    const CopyCounts counts = countsOf(deck);
    const CardDefId out = deck.main_deck.front();

    EXPECT_TRUE(model.isLegalSwap(deck, counts, deck.legend, out, out, kRadiance));
    const bool hook_room = counts.remaining(hook) != 0;
    EXPECT_EQ(model.isLegalSwap(deck, counts, deck.legend, out, hook.id, kDayBefore), hook_room);
    EXPECT_FALSE(model.isLegalSwap(deck, counts, deck.legend, out, hook.id, kRadiance));

    for (const auto& [id, d] : g_db.all()) {
        if (d.isTokenCard() && isMainDeckType(d)) {
            EXPECT_FALSE(model.isLegalSwap(deck, counts, deck.legend, out, id, kRadiance)) << d.name;
            break;
        }
    }
    // A fourth copy of a name the deck already holds three of.
    std::map<std::string, int> names;
    for (CardDefId id : deck.main_deck) ++names[g_db.get(id).name];
    for (CardDefId id : deck.main_deck) {
        const CardDef& d = g_db.get(id);
        if (names[d.name] < 3 || d.unlimited_copies) continue;
        CardDefId other = kInvalidId;
        for (CardDefId o : deck.main_deck)
            if (g_db.get(o).name != d.name) { other = o; break; }
        ASSERT_NE(other, kInvalidId);
        EXPECT_FALSE(model.isLegalSwap(deck, counts, deck.legend, other, id, kRadiance)) << d.name;
        EXPECT_TRUE(model.isLegalSwap(deck, counts, deck.legend, id, id, kRadiance));
        break;
    }
    // The card leaving must be in the deck.
    CardDefId absent = kInvalidId;
    for (CardDefId id : model.poolFor(deck.legend).cards)
        if (counts.by_name.find(g_db.get(id).name) == counts.by_name.end() &&
            !g_db.get(id).unlimited_copies) { absent = id; break; }
    ASSERT_NE(absent, kInvalidId);
    EXPECT_FALSE(model.isLegalSwap(deck, counts, deck.legend, absent, out, kRadiance));
}


// ─── Review fixes (PR #49) ──────────────────────────────────────────────────

TEST_F(CardRankerTest, DigCountsOnlyCardsSeenBeyondTheDraw) {
    const CardEffectProfile progress = CardRanker(g_db).profile(named("Progress Day"));  // "Draw 4."
    EXPECT_EQ(progress.cards_drawn, 4);
    EXPECT_EQ(progress.dig, 0);
    const auto s = CardRanker(g_db).scoreCard(named("Progress Day"));
    EXPECT_NEAR(s.draw_value, 1.8 * 4.0, 1e-9) << "draw_per_card only, no dig_per_card on top";

    // A look keeps the cards it shows beyond the one drawn.
    const auto look = extractCardEffectProfile(synthetic(
        CardType::Spell, 2, "Look at the top 3 cards of your Main Deck. Draw one of them. Recycle the rest."));
    EXPECT_EQ(look.cards_drawn_from_look, 1);
    EXPECT_EQ(look.dig, 2);
    // Predict 2, then draw 1: two cards seen besides the draw.
    const auto bloom = extractCardEffectProfile(named("Scryer's Bloom"));
    EXPECT_EQ(bloom.cards_drawn, 1);
    EXPECT_EQ(bloom.dig, 2);
}

TEST_F(CardRankerTest, SelfSacrificeDrawIsNotRepeatable) {
    const CardEffectProfile bloom = extractCardEffectProfile(named("Scryer's Bloom"));  // "Kill this, [1], [E]: ..."
    EXPECT_TRUE(bloom.draw);
    EXPECT_FALSE(bloom.repeatable_draw);
    for (const char* cost : {"Kill this", "Kill me", "Banish this", "Banish me", "Recycle this", "Recycle me"}) {
        const auto p = extractCardEffectProfile(
            synthetic(CardType::Gear, 1, std::string(cost) + ", [E]: Draw 1."));
        EXPECT_TRUE(p.draw) << cost;
        EXPECT_FALSE(p.repeatable_draw) << cost;
    }
    EXPECT_TRUE(extractCardEffectProfile(synthetic(CardType::Gear, 1, "[1], [E]: Draw 1.")).repeatable_draw);
    const auto ranked = CardRanker(g_db).rank(kInvalidId, Playrates{});
    ASSERT_FALSE(ranked.empty());
    EXPECT_NE(ranked.front().name, "Scryer's Bloom");
}

TEST_F(CardRankerTest, SelfDiscountIsNotRamp) {
    const CardEffectProfile concentrate = extractCardEffectProfile(named("Concentrate"));
    EXPECT_DOUBLE_EQ(concentrate.self_discount, 4.0);
    EXPECT_FALSE(concentrate.ramp);
    EXPECT_EQ(CardRanker(g_db).scoreCard(named("Concentrate")).discount_value, 0.0);
    // Find Your Center also channels a rune: that line is ramp, its discount is not.
    const CardEffectProfile center = extractCardEffectProfile(named("Find Your Center"));
    EXPECT_DOUBLE_EQ(center.self_discount, 2.0);
    EXPECT_TRUE(center.ramp);
    const auto plain = extractCardEffectProfile(
        synthetic(CardType::Spell, 3, "This costs [2] less if you control a gear.\nDraw 1."));
    EXPECT_FALSE(plain.ramp);
    // A discount on other cards is still ramp.
    EXPECT_TRUE(extractCardEffectProfile(synthetic(CardType::Unit, 3, "Your spells cost [1] less.", 2)).ramp);
}

TEST_F(CardRankerTest, OpponentAndSymmetricDrawsAreNotOwnDraws) {
    const CardEffectProfile detonate = extractCardEffectProfile(named("Detonate"));  // "Its controller draws 2."
    EXPECT_EQ(detonate.cards_drawn, 0);
    EXPECT_EQ(detonate.cards_drawn_opponent, 2);
    EXPECT_FALSE(detonate.draw);
    EXPECT_TRUE(detonate.removal);

    const CardEffectProfile invert = extractCardEffectProfile(named("Invert Timelines"));  // "Each player ..., then draws 4."
    EXPECT_EQ(invert.cards_drawn, 0);
    EXPECT_EQ(invert.cards_drawn_symmetric, 4);
    EXPECT_FALSE(invert.draw);

    const CardEffectProfile otterpus = extractCardEffectProfile(named("Otterpus"));  // "If a player ..., they draw 1 instead."
    EXPECT_EQ(otterpus.cards_drawn, 0);
    EXPECT_EQ(otterpus.cards_drawn_symmetric, 1);
    EXPECT_FALSE(otterpus.repeatable_draw);

    // Imperatives stay the player's own, even after an opponent's trigger.
    const auto own = extractCardEffectProfile(
        synthetic(CardType::Unit, 3, "When an opponent plays a spell, draw 1.", 2));
    EXPECT_EQ(own.cards_drawn, 1);
    EXPECT_EQ(own.cards_drawn_opponent, 0);
    const auto opp = extractCardEffectProfile(synthetic(CardType::Spell, 1, "An opponent draws 1."));
    EXPECT_EQ(opp.cards_drawn, 0);
    EXPECT_EQ(opp.cards_drawn_opponent, 1);

    // Scored: Detonate's draw costs, Invert Timelines' wheel is worth little.
    const CardRanker ranker(g_db);
    EXPECT_LT(ranker.scoreCard(named("Detonate")).draw_value, 0.0);
    EXPECT_NEAR(ranker.scoreCard(named("Invert Timelines")).draw_value, 1.8 * 0.2 * 4, 1e-9);
    // deck_breakdown's reading still counts every printed draw.
    EXPECT_EQ(card_text::scanDraws("kill a gear. its controller draws 2.", false).blind, 2);
}

TEST_F(CardRankerTest, RiftboundRootDotDoesNotDoubleCountLists) {
    namespace fs = std::filesystem;
    const fs::path tmp = fs::temp_directory_path() / "riftbound-card-ranker-root";
    fs::remove_all(tmp);
    fs::create_directories(tmp / "internal" / "tournament-data" / "event");
    for (const char* file : {"one.txt", "two.txt"}) {
        std::ofstream out(tmp / "internal" / "tournament-data" / "event" / file);
        out << "Legend:\n1 Deceiver\n\nChampion:\n1 LeBlanc, Fragmented\n\nMainDeck:\n3 Soaring Scout\n";
    }
    const fs::path saved_cwd = fs::current_path();
    const char* saved_root_c = std::getenv("RIFTBOUND_ROOT");
    const std::string saved_root = saved_root_c ? saved_root_c : "";
    fs::current_path(tmp);
    setenv("RIFTBOUND_ROOT", ".", 1);
    const std::vector<std::string> roots = discoverDeckListRoots();
    std::set<std::string> canon;
    for (const auto& r : roots) canon.insert(fs::weakly_canonical(r).string());
    EXPECT_EQ(canon.size(), roots.size()) << "each directory once";
    const Playrates rates = computePlayrates(g_db, kInvalidId, roots);
    EXPECT_EQ(rates.lists, 2);
    // The same root named twice, relatively and absolutely, and a root inside
    // another: still two lists.
    const std::string abs_root = (tmp / "internal" / "tournament-data").string();
    const Playrates twice = computePlayrates(
        g_db, kInvalidId, {"internal/tournament-data", "./internal/tournament-data", abs_root,
                           (tmp / "internal" / "tournament-data" / "event").string()});
    EXPECT_EQ(twice.lists, 2);
    EXPECT_DOUBLE_EQ(twice.of("Soaring Scout"), 1.0);
    fs::current_path(saved_cwd);
    if (saved_root_c) setenv("RIFTBOUND_ROOT", saved_root.c_str(), 1);
    else unsetenv("RIFTBOUND_ROOT");
    fs::remove_all(tmp);
}

TEST_F(CardRankerTest, UndyingLoyaltyIsOverriddenAndNotATopSleeper) {
    // Raw extraction still sees the trash cheat ("ignoring its cost") but the
    // tribal "if you choose a ..." line is not a reliable self-discount.
    const CardEffectProfile raw = extractCardEffectProfile(named("Undying Loyalty"));
    EXPECT_TRUE(raw.free_play);
    EXPECT_TRUE(raw.cheat_from_trash);
    EXPECT_DOUBLE_EQ(raw.self_discount, 0.0);

    // Default compiled weights (and the shipped JSON) cap free_play and
    // self_discount so the restricted reanimation spell is not a top sleeper.
    const CardRanker ranker(g_db);
    const CardEffectProfile p = ranker.profile(named("Undying Loyalty"));
    EXPECT_TRUE(p.overridden);
    EXPECT_FALSE(p.free_play);
    EXPECT_DOUBLE_EQ(p.self_discount, 0.0);
    EXPECT_DOUBLE_EQ(ranker.scoreCard(named("Undying Loyalty")).self_discount, 0.0);
    EXPECT_DOUBLE_EQ(ranker.scoreCard(named("Undying Loyalty")).free_value, 0.0);

    const std::string path = repoFile("configs/card_value_weights.json");
    ASSERT_FALSE(path.empty());
    const CardEffectProfile from_file =
        CardRanker(g_db, loadCardValueWeights(path)).profile(named("Undying Loyalty"));
    EXPECT_TRUE(from_file.overridden);
    EXPECT_FALSE(from_file.free_play);
    EXPECT_DOUBLE_EQ(from_file.self_discount, 0.0);

    const Playrates rates = computePlayrates(g_db, kInvalidId, discoverDeckListRoots());
    ASSERT_GT(rates.lists, 0);
    const auto ranked = ranker.rank(kInvalidId, rates);
    const CardScoreBreakdown* loyalty = nullptr;
    std::vector<const CardScoreBreakdown*> sleepers;
    for (const auto& s : ranked) {
        if (s.name == "Undying Loyalty") loyalty = &s;
        if (s.sleeper_eligible) sleepers.push_back(&s);
    }
    ASSERT_NE(loyalty, nullptr);
    std::stable_sort(sleepers.begin(), sleepers.end(),
                     [](const CardScoreBreakdown* a, const CardScoreBreakdown* b) {
                         if (a->sleeper != b->sleeper) return a->sleeper > b->sleeper;
                         return a->rank < b->rank;
                     });
    const size_t top_n = 10;
    for (size_t i = 0; i < sleepers.size() && i < top_n; ++i) {
        EXPECT_NE(sleepers[i]->name, "Undying Loyalty")
            << "Undying Loyalty is sleeper #" << (i + 1) << " of " << sleepers.size()
            << " (sleeper " << sleepers[i]->sleeper << ", E " << sleepers[i]->efficiency
            << ", playrate " << sleepers[i]->playrate << ")";
    }
}

}  // namespace riftbound::test::card_ranker
