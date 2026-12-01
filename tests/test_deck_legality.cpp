// Every repository deck list (decks/*.txt) is legal on 20261123, the day the
// Radiance bans took effect, and on every date training is pinned to: the
// training.legality_date default and each configs/*.json's legality_date
// (whose deck pools are checked on it as well).
//
// Built as its own binary, riftbound_deck_legality_tests: riftbound_tests
// does not compile at present (testing::Message << StrongId ambiguity in
// tests/cards/card_test_fixture.h), and a check that every training and test
// fixture deck is legal should run regardless.
//
//   RIFTBOUND_ROOT=. ./build/riftbound_deck_legality_tests

#include <gtest/gtest.h>

#include "cards/card_registry.h"
#include "config/config.h"
#include "core/card_db.h"
#include "rules/deck_validator.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <fstream>
#include <set>
#include <map>
#include <string>
#include <vector>

namespace riftbound::test::deck_legality {

namespace fs = std::filesystem;

constexpr int kLegalityDate = CardDef::kRadianceBanListDate;

/// The calendar day before `yyyymmdd` (20261201 -> 20261130, 20270101 ->
/// 20261231), not YYYYMMDD minus one.
int previousDay(int yyyymmdd) {
    using namespace std::chrono;
    const year_month_day ymd{year{yyyymmdd / 10000},
                             month{static_cast<unsigned>(yyyymmdd / 100 % 100)},
                             day{static_cast<unsigned>(yyyymmdd % 100)}};
    const year_month_day before{sys_days{ymd} - days{1}};
    return static_cast<int>(before.year()) * 10000 +
           static_cast<int>(static_cast<unsigned>(before.month())) * 100 +
           static_cast<int>(static_cast<unsigned>(before.day()));
}

/// The day before the bans: the allowlisted lists are legal on it.
const int kDayBeforeBans = previousDay(kLegalityDate);

/// Decks allowed to fail on kLegalityDate, with the only errors they may
/// have. yasuo_546.txt is the testing-phase C1 coverage list for the
/// Yasuo, Windrider #546 printing (Batch8Test): its Stellacorn Herder
/// ("When I move, draw 1") is part of what it covers, so it stays as
/// written and is checked on 20261122, the day before the bans
/// (Batch8Test.C1_TheCoverageListsAreLegal; also checked below).
const std::map<std::string, std::vector<std::string>>& allowlist() {
    static const std::map<std::string, std::vector<std::string>> kAllow = {
        {"yasuo_546.txt", {"Banned card in main deck: Stellacorn Herder"}},
    };
    return kAllow;
}

fs::path decksDir() {
    const char* root = std::getenv("RIFTBOUND_ROOT");
    return fs::path(root && *root ? root : ".") / "decks";
}

class DeckLegalityTest : public ::testing::Test {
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
        db_ = nullptr;
        registry_ = nullptr;
    }
    static std::vector<fs::path> deckLists() {
        std::vector<fs::path> out;
        for (const auto& e : fs::directory_iterator(decksDir()))
            if (e.is_regular_file() && e.path().extension() == ".txt") out.push_back(e.path());
        std::sort(out.begin(), out.end());
        return out;
    }

    static ValidationResult validateOn(const fs::path& path, int date) {
        const DeckSubmission deck = DeckValidator::loadFromDeckList(path.string(), *db_);
        return DeckValidator(*db_).validateOn(deck, date);   // no global clock
    }

    static CardRegistry* registry_;
    static CardDB* db_;
};

CardRegistry* DeckLegalityTest::registry_ = nullptr;
CardDB* DeckLegalityTest::db_ = nullptr;

/// Every decks/*.txt is legal on `date`, apart from the allowlist (whose
/// decks may fail only on their listed errors).
void expectEveryDeckLegalOn(int date, const std::vector<fs::path>& decks,
                            const std::function<ValidationResult(const fs::path&, int)>& validate) {
    int legal = 0, allowed = 0;
    for (const auto& path : decks) {
        const std::string name = path.filename().string();
        ValidationResult r;
        try {
            r = validate(path, date);
        } catch (const std::exception& e) {
            ADD_FAILURE() << name << " does not load: " << e.what();
            continue;
        }
        const auto allow = allowlist().find(name);
        if (allow == allowlist().end()) {
            std::string errors;
            for (const auto& e : r.errors) errors += "\n  " + e;
            EXPECT_TRUE(r.is_legal) << name << " is illegal on " << date << errors;
            legal += r.is_legal ? 1 : 0;
            continue;
        }
        // An allowlisted deck may fail only for its listed reasons.
        for (const auto& e : r.errors) {
            EXPECT_NE(std::find(allow->second.begin(), allow->second.end(), e),
                      allow->second.end())
                << name << ": an error the allowlist does not cover: " << e;
        }
        ++allowed;
    }
    std::cout << "[ deck legality on " << date << ": " << decks.size() << " lists, "
              << legal << " legal, " << allowed << " allowlisted ]\n";
}

TEST(DeckLegalityDateTest, PreviousDayCrossesMonthAndYearEnds) {
    EXPECT_EQ(previousDay(20261123), 20261122);
    EXPECT_EQ(previousDay(20261201), 20261130);
    EXPECT_EQ(previousDay(20270101), 20261231);
    EXPECT_EQ(previousDay(20280301), 20280229);   // leap year
    EXPECT_EQ(previousDay(20270301), 20270228);
    EXPECT_EQ(kDayBeforeBans, 20261122);
}

TEST_F(DeckLegalityTest, EveryRepositoryDeckIsLegalOn20261123) {
    const auto decks = deckLists();
    ASSERT_GT(decks.size(), 20u) << "no deck lists under " << decksDir();
    expectEveryDeckLegalOn(kLegalityDate, decks, validateOn);
}

// Training validates its pools on training.legality_date (config.h): the
// default, and every date a config pins, must keep every repository deck
// legal, and each config's own pools legal on its date. A later scheduled
// ban (banned_from) that a pinned date reaches fails here, not mid-run.
TEST_F(DeckLegalityTest, EveryDeckIsLegalOnEachPinnedTrainingDate) {
    const fs::path root = decksDir().parent_path();
    std::set<int> dates = {config::kDefaultTrainingLegalityDate};
    int configs = 0;
    for (const auto& e : fs::directory_iterator(root / "configs")) {
        if (e.path().extension() != ".json") continue;
        std::ifstream in(e.path());
        const auto j = nlohmann::json::parse(in);
        if (!j.contains("training")) continue;
        ++configs;
        const auto& t = j["training"];
        const int date = t.value("legality_date", config::kDefaultTrainingLegalityDate);
        ASSERT_NE(date, 0) << e.path().filename()
                           << ": pin training.legality_date (0 follows the clock)";
        ASSERT_TRUE(config::isValidLegalityDate(date)) << e.path().filename() << ": " << date;
        dates.insert(date);
        // The config's own pools, on its date (paths relative to the root).
        for (const char* pool : {"self", "opponent"}) {
            if (!t.contains("deck_pools") || !t["deck_pools"].contains(pool)) continue;
            for (const auto& p : t["deck_pools"][pool]) {
                const fs::path path = root / p.get<std::string>();
                const ValidationResult r = validateOn(path, date);
                std::string text;
                for (const auto& err : r.errors) text += "\n  " + err;
                EXPECT_TRUE(r.is_legal) << e.path().filename() << " " << pool << " pool "
                                        << path.filename() << " on " << date << text;
            }
        }
    }
    EXPECT_GE(configs, 2) << "no training configs under " << (root / "configs");
    const auto decks = deckLists();
    for (const int date : dates) expectEveryDeckLegalOn(date, decks, validateOn);
}

TEST_F(DeckLegalityTest, AllowlistedDecksExistAndAreLegalTheDayBefore) {
    for (const auto& [name, errors] : allowlist()) {
        const fs::path path = decksDir() / name;
        ASSERT_TRUE(fs::is_regular_file(path)) << "stale allowlist entry: " << name;
        const ValidationResult before = validateOn(path, kDayBeforeBans);
        std::string text;
        for (const auto& e : before.errors) text += "\n  " + e;
        EXPECT_TRUE(before.is_legal) << name << " on " << kDayBeforeBans << text;
        // Still needed: once it is legal on the ban date, drop the entry.
        EXPECT_FALSE(validateOn(path, kLegalityDate).is_legal)
            << name << " is legal on " << kLegalityDate << "; remove it from the allowlist";
    }
}

}  // namespace riftbound::test::deck_legality
