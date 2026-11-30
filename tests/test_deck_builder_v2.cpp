// PR 2: --build-mode legacy|ranked|sleeper, --region, archetype clustering,
// the meta-search objective, and QA & Rules' PR 1 edge cases (date 0,
// DeckModel::isLegalSwap).

#include <gtest/gtest.h>

#include "cards/card_registry.h"
#include "core/card_db.h"
#include "rules/archetype_cluster.h"
#include "rules/card_ranker.h"
#include "rules/deck_builder.h"
#include "rules/deck_model.h"
#include "rules/deck_validator.h"
#include "rules/meta_deck_search.h"
#include "rules/random_deck.h"
#include "rules/region_filter.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace riftbound::test::deck_builder_v2 {

CardRegistry g_registry;
CardDB g_db;

constexpr int kRadiance = 20261123;
constexpr int kDayBefore = 20261122;
constexpr char kKaisa[] = "Kai'Sa, Daughter of the Void";

class DeckBuilderV2Test : public ::testing::Test {
public:
    static void SetUpTestSuite() {
        g_registry.loadAll();
        g_db.buildFromClasses(g_registry);
    }
};

namespace fs = std::filesystem;

/// A fresh scratch directory under the system temp dir, removed at scope end.
struct ScratchDir {
    fs::path path;
    explicit ScratchDir(const std::string& tag) {
        static int counter = 0;
        const auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
        path = fs::temp_directory_path() /
               ("rb_pr2_" + std::string(info ? info->name() : "suite") + "_" + tag + "_" +
                std::to_string(++counter));
        fs::remove_all(path);
        fs::create_directories(path);
    }
    ~ScratchDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

void writeFile(const fs::path& p, const std::string& text) {
    fs::create_directories(p.parent_path());
    std::ofstream out(p);
    out << text;
}

std::string readFile(const fs::path& p) {
    std::ifstream in(p);
    std::stringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

/// The text of `path` without any `# region:` line.
std::string withoutRegion(const fs::path& p) {
    std::istringstream in(readFile(p));
    std::string line, out;
    while (std::getline(in, line)) {
        std::string t = line;
        std::transform(t.begin(), t.end(), t.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        if (t.rfind("# region", 0) == 0) continue;
        out += line + "\n";
    }
    return out;
}

/// Saved Kai'Sa lists from the repo corpus, by path (empty when not found).
std::vector<fs::path> kaisaLists() {
    std::vector<fs::path> out;
    for (const std::string& root : discoverDeckListRoots()) {
        for (const auto& e : fs::recursive_directory_iterator(root)) {
            if (!e.is_regular_file() || e.path().extension() != ".txt") continue;
            const std::string text = readFile(e.path());
            if (text.find("Legend:\n1 Kai'Sa, Daughter of the Void") == std::string::npos) continue;
            try {
                const DeckSubmission d = DeckValidator::loadFromDeckList(e.path().string(), g_db);
                if (d.main_deck.size() == 39) out.push_back(e.path());
            } catch (const std::exception&) {
            }
        }
    }
    std::sort(out.begin(), out.end());
    return out;
}

CopyCounts countsFor(const DeckSubmission& deck) {
    CopyCounts counts;
    for (CardDefId id : deck.main_deck) counts.add(g_db.get(id));
    if (deck.chosen_champion != kInvalidId) counts.add(g_db.get(deck.chosen_champion));
    for (CardDefId id : deck.sideboard) counts.add(g_db.get(id));
    return counts;
}

const CardDef& named(const char* name) {
    const CardDef* d = g_db.findByName(name);
    if (!d) throw std::runtime_error(std::string("no card ") + name);
    return *d;
}

/// A legal RandomDeckBuilder deck on `date` whose legend's pool holds `card`
/// (by id), or a deck with legend kInvalidId.
DeckSubmission deckWhosePoolHolds(CardDefId card, int date) {
    const RandomDeckBuilder builder(g_db, date);
    const DeckModel model(g_db, date);
    for (uint64_t seed = 1; seed <= 600; ++seed) {
        DeckSubmission deck = builder.build(seed);
        const auto& pool = model.poolFor(deck.legend).cards;
        if (std::find(pool.begin(), pool.end(), card) != pool.end()) return deck;
    }
    return {};
}

/// A copy of `deck` with every copy of `name` in the Main Deck replaced by
/// `filler` (a pool card of another name with room).
DeckSubmission without(const DeckSubmission& deck, const std::string& name) {
    DeckSubmission out = deck;
    CopyCounts counts = countsFor(deck);
    const DeckModel model(g_db, kRadiance);
    for (CardDefId& id : out.main_deck) {
        if (g_db.get(id).name != name) continue;
        for (CardDefId f : model.poolFor(deck.legend).cards) {
            const CardDef& fd = g_db.get(f);
            if (fd.name == name || fd.super_type == SuperType::Signature || fd.unlimited_copies) continue;
            if (fd.name == "Neeko, Blending In") continue;
            if (counts.remaining(fd) <= 0) continue;
            id = f;
            counts.add(fd);
            break;
        }
    }
    return out;
}

// ─── A. QA & Rules edge cases ───────────────────────────────────────────────

TEST_F(DeckBuilderV2Test, DateZeroResolvesToUtcToday) {
    const int today = utcCalendarDate();
    EXPECT_EQ(resolveLegalityDate(0), today);
    EXPECT_EQ(resolveLegalityDate(kDayBefore), kDayBefore);
    EXPECT_GT(today, 20240101);

    const CardDef& brynhir = named("Brynhir Thundersong");
    ASSERT_NE(brynhir.banned_from, 0);
    const DeckValidator validator(g_db);
    EXPECT_EQ(validator.isBannedOn(brynhir.id, 0), validator.isBannedOn(brynhir.id, today));
    EXPECT_EQ(validator.isBannedOn(brynhir.id, 0), brynhir.bannedOn(today));
    EXPECT_FALSE(validator.isBannedOn(brynhir.id, kDayBefore));

    // validateOn(deck, 0) is validateOn(deck, today), also for a deck with a
    // card whose ban begins on 20261123.
    DeckSubmission deck = deckWhosePoolHolds(brynhir.id, kDayBefore);
    ASSERT_NE(deck.legend, kInvalidId);
    deck = without(deck, brynhir.name);
    deck.main_deck.front() = brynhir.id;
    const ValidationResult zero = validator.validateOn(deck, 0);
    const ValidationResult now = validator.validateOn(deck, today);
    EXPECT_EQ(zero.is_legal, now.is_legal);
    EXPECT_EQ(zero.errors, now.errors);
    EXPECT_EQ(zero.is_legal, !brynhir.bannedOn(today));

    // Dated constructors: 0 builds the same pools as today's date.
    const RandomDeckBuilder r0(g_db, 0), rt(g_db, today);
    for (uint64_t seed = 1; seed <= 5; ++seed) EXPECT_EQ(r0.toDeckList(r0.build(seed)), rt.toDeckList(rt.build(seed)));
    const DeckModel m0(g_db, 0), mt(g_db, today);
    EXPECT_EQ(m0.poolFor(deck.legend).cards, mt.poolFor(deck.legend).cards);
    EXPECT_EQ(m0.any().cards, mt.any().cards);
    CardValueWeights w = defaultCardValueWeights();
    w.legality_date = 0;
    const CardRanker ranker(g_db, w);
    EXPECT_EQ(ranker.weights().legality_date, today);

    // isLegalSwap(..., 0) answers as on today's date.
    const CopyCounts counts = countsFor(deck);
    const CardDefId out = deck.main_deck[1];
    EXPECT_EQ(m0.isLegalSwap(deck, counts, deck.legend, out, brynhir.id, 0),
              m0.isLegalSwap(deck, counts, deck.legend, out, brynhir.id, today));
}

TEST_F(DeckBuilderV2Test, IsLegalSwapUniqueCards) {
    const DeckModel model(g_db, kRadiance);
    // A [Unique] card some legend can play (today every one is a Signature
    // card, so the deck's other Signature cards are taken out first and the
    // Signature limit is not what rejects a second copy).
    for (const auto& [id, d] : g_db.all()) {
        if (!d.keywords.has(Keyword::Unique) || !isMainDeckType(d) || d.bannedOn(kRadiance) || d.isTokenCard())
            continue;
        DeckSubmission deck = deckWhosePoolHolds(id, kRadiance);
        if (deck.legend == kInvalidId) continue;
        deck = without(deck, d.name);
        std::set<std::string> signatures;
        for (CardDefId m : deck.main_deck)
            if (g_db.get(m).super_type == SuperType::Signature) signatures.insert(g_db.get(m).name);
        for (const std::string& name : signatures) deck = without(deck, name);
        ASSERT_EQ(countsFor(deck).signatures, 0) << d.name;
        const CopyCounts none = countsFor(deck);
        ASSERT_EQ(none.by_name.count(d.name), 0u);
        EXPECT_TRUE(model.isLegalSwap(deck, none, deck.legend, deck.main_deck[0], id, kRadiance)) << d.name;

        deck.main_deck[0] = id;  // one copy held
        const CopyCounts one = countsFor(deck);
        EXPECT_FALSE(model.isLegalSwap(deck, one, deck.legend, deck.main_deck[1], id, kRadiance)) << d.name;
        EXPECT_TRUE(model.isLegalSwap(deck, one, deck.legend, id, id, kRadiance)) << d.name;
        return;
    }
    GTEST_SKIP() << "no [Unique] card in any legend pool";
}

TEST_F(DeckBuilderV2Test, IsLegalSwapRejectsForeignSignatureAndDomainMiss) {
    const DeckModel model(g_db, kRadiance);
    const RandomDeckBuilder builder(g_db, kRadiance);
    const DeckSubmission deck = builder.build(7);
    const CardDef& legend = g_db.get(deck.legend);
    const CopyCounts counts = countsFor(deck);
    const CardDefId out = deck.main_deck[0];
    int foreign = 0, domain = 0;
    for (const auto& [id, d] : g_db.all()) {
        if (!isMainDeckType(d) || d.isTokenCard() || d.bannedOn(kRadiance)) continue;
        bool inside = true;
        for (Domain dom : d.domains) inside = inside && legend.hasDomain(dom);
        if (d.super_type == SuperType::Signature && inside && !d.hasTag(legend.legendChampionTag()) && foreign < 3) {
            EXPECT_FALSE(model.isLegalSwap(deck, counts, deck.legend, out, id, kRadiance)) << d.name;
            ++foreign;
        }
        if (!inside && domain < 5) {
            EXPECT_FALSE(model.isLegalSwap(deck, counts, deck.legend, out, id, kRadiance)) << d.name;
            ++domain;
        }
    }
    EXPECT_GT(domain, 0);
    EXPECT_GT(foreign, 0) << "no foreign-legend Signature card inside " << legend.name << "'s identity";
}

TEST_F(DeckBuilderV2Test, IsLegalSwapNeekoInAndOut) {
    const CardDef& neeko = named("Neeko, Blending In");
    const DeckModel model(g_db, kRadiance);
    DeckSubmission deck = deckWhosePoolHolds(neeko.id, kRadiance);
    ASSERT_NE(deck.legend, kInvalidId) << "no legend pool holds Neeko";
    deck = without(deck, neeko.name);
    deck.neeko_legends.clear();
    std::vector<CardDefId> legends;
    for (const auto& [id, d] : g_db.all())
        if (d.card_type == CardType::Legend && id != deck.legend && legends.size() < 3) legends.push_back(id);
    ASSERT_EQ(legends.size(), 3u);

    // In: needs exactly three chosen legends.
    CopyCounts counts = countsFor(deck);
    EXPECT_FALSE(model.isLegalSwap(deck, counts, deck.legend, deck.main_deck[0], neeko.id, kRadiance));
    deck.neeko_legends = legends;
    EXPECT_TRUE(model.isLegalSwap(deck, counts, deck.legend, deck.main_deck[0], neeko.id, kRadiance));

    // Out: the last Neeko may not leave while legends are chosen; one of two may.
    deck.main_deck[0] = neeko.id;
    counts = countsFor(deck);
    ASSERT_NE(deck.chosen_champion, neeko.id);
    EXPECT_FALSE(model.isLegalSwap(deck, counts, deck.legend, neeko.id, deck.main_deck[5], kRadiance));
    deck.main_deck[1] = neeko.id;
    counts = countsFor(deck);
    EXPECT_TRUE(model.isLegalSwap(deck, counts, deck.legend, neeko.id, deck.main_deck[5], kRadiance));
    // With no legends chosen the last Neeko may leave.
    deck.main_deck[1] = deck.main_deck[2];
    deck.neeko_legends.clear();
    counts = countsFor(deck);
    EXPECT_TRUE(model.isLegalSwap(deck, counts, deck.legend, neeko.id, deck.main_deck[5], kRadiance));
}

TEST_F(DeckBuilderV2Test, IsLegalSwapUnlimitedCopiesNeedsRemoveIdInTheMainDeck) {
    const DeckModel model(g_db, kRadiance);
    for (const auto& [id, d] : g_db.all()) {
        if (!d.unlimited_copies || !isMainDeckType(d) || d.isTokenCard() || d.bannedOn(kRadiance)) continue;
        DeckSubmission deck = deckWhosePoolHolds(id, kRadiance);
        if (deck.legend == kInvalidId) continue;
        deck = without(deck, d.name);
        CopyCounts counts = countsFor(deck);
        const CardDefId in = deck.main_deck[3];
        // Not in the Main Deck: it cannot be the card that leaves.
        EXPECT_FALSE(model.isLegalSwap(deck, counts, deck.legend, id, in, kRadiance)) << d.name;
        EXPECT_FALSE(model.isLegalSwap(deck, counts, deck.legend, id, id, kRadiance)) << d.name;
        deck.main_deck[0] = id;
        counts = countsFor(deck);
        EXPECT_TRUE(model.isLegalSwap(deck, counts, deck.legend, id, in, kRadiance)) << d.name;
        // Any number of copies may come in.
        deck.main_deck[1] = id;
        deck.main_deck[2] = id;
        deck.main_deck[3] = id;
        counts = countsFor(deck);
        EXPECT_TRUE(model.isLegalSwap(deck, counts, deck.legend, deck.main_deck[4], id, kRadiance)) << d.name;
        return;
    }
    GTEST_SKIP() << "no unlimited_copies card in any legend pool";
}

TEST_F(DeckBuilderV2Test, IsLegalSwapHonorsCsvBansAndWild) {
    const DeckModel model(g_db, kRadiance);
    const RandomDeckBuilder builder(g_db, kRadiance);
    const DeckSubmission deck = builder.build(11);
    const CopyCounts counts = countsFor(deck);
    const CardDefId out = deck.main_deck[0];
    // A pool card the deck does not hold yet.
    CardDefId target = kInvalidId;
    for (CardDefId id : model.poolFor(deck.legend).cards) {
        const CardDef& d = g_db.get(id);
        if (counts.by_name.count(d.name) || d.super_type == SuperType::Signature || d.name == "Neeko, Blending In")
            continue;
        if (g_db.findByName(d.name) != &d) continue;  // the CSV names the first printing
        target = id;
        break;
    }
    ASSERT_NE(target, kInvalidId);
    ScratchDir dir("csv");
    const fs::path csv = dir.path / "bans.csv";
    writeFile(csv, "OGN,001,'" + g_db.get(target).name + "'\n");
    DeckValidator validator(g_db);
    validator.loadBanList(csv.string());
    ASSERT_TRUE(validator.isBannedOn(target, kRadiance));

    EXPECT_TRUE(model.isLegalSwap(deck, counts, deck.legend, out, target, kRadiance));
    EXPECT_FALSE(model.isLegalSwap(deck, counts, deck.legend, out, target, kRadiance, &validator));
    validator.setWild(true);
    EXPECT_TRUE(model.isLegalSwap(deck, counts, deck.legend, out, target, kRadiance, &validator));

    // --wild also allows a card banned by date.
    const CardDef& brynhir = named("Brynhir Thundersong");
    DeckSubmission old = deckWhosePoolHolds(brynhir.id, kDayBefore);
    ASSERT_NE(old.legend, kInvalidId);
    old = without(old, brynhir.name);
    const CopyCounts old_counts = countsFor(old);
    EXPECT_FALSE(model.isLegalSwap(old, old_counts, old.legend, old.main_deck[0], brynhir.id, kRadiance));
    DeckValidator strict(g_db);
    EXPECT_FALSE(model.isLegalSwap(old, old_counts, old.legend, old.main_deck[0], brynhir.id, kRadiance, &strict));
    EXPECT_TRUE(model.isLegalSwap(old, old_counts, old.legend, old.main_deck[0], brynhir.id, kRadiance, &validator));
}

// ─── B. Regions ─────────────────────────────────────────────────────────────

TEST_F(DeckBuilderV2Test, RegionCodesAndHeaderParsing) {
    EXPECT_EQ(canonicalRegionCodes(), (std::vector<std::string>{"NA", "EU", "APAC", "AU", "ONLINE", "UNKNOWN"}));
    EXPECT_EQ(canonicalRegion(" apac "), "APAC");
    EXPECT_EQ(canonicalRegion("Online"), "ONLINE");
    EXPECT_FALSE(canonicalRegion("LATAM").has_value());
    EXPECT_EQ(parseRegionHeader("EU | APAC"), (std::vector<std::string>{"EU", "APAC"}));
    EXPECT_EQ(parseRegionHeader("na"), (std::vector<std::string>{"NA"}));
    EXPECT_EQ(parseRegionHeader("mars"), (std::vector<std::string>{"UNKNOWN"}));

    ScratchDir dir("hdr");
    const auto lists = kaisaLists();
    ASSERT_FALSE(lists.empty());
    const std::string body = withoutRegion(lists.front());
    writeFile(dir.path / "a.txt", "# region: NA\n" + body);
    writeFile(dir.path / "b.txt", "# Region: eu\n" + body);
    writeFile(dir.path / "c.txt", body);
    writeFile(dir.path / "ev" / "d.txt", body);
    writeFile(dir.path / "ev" / "event.json", R"({"name": "x", "region": "au"})");
    writeFile(dir.path / "ev" / "e.txt", "# region: online\n" + body);  // header wins over event.json

    EXPECT_EQ(readListRegions(dir.path / "a.txt"), (std::vector<std::string>{"NA"}));
    EXPECT_EQ(DeckValidator::loadFromDeckList((dir.path / "a.txt").string(), g_db).region, "NA");
    EXPECT_EQ(DeckValidator::loadFromDeckList((dir.path / "b.txt").string(), g_db).region, "EU");
    EXPECT_EQ(DeckValidator::loadFromDeckList((dir.path / "c.txt").string(), g_db).region, "UNKNOWN");
    EXPECT_EQ(DeckValidator::loadFromDeckList((dir.path / "ev" / "d.txt").string(), g_db).region, "AU");
    EXPECT_EQ(DeckValidator::loadFromDeckList((dir.path / "ev" / "e.txt").string(), g_db).region, "ONLINE");
    EXPECT_EQ(DeckSubmission{}.region, "UNKNOWN");
}

TEST_F(DeckBuilderV2Test, RegionFilterSemantics) {
    const RegionFilter all;
    EXPECT_TRUE(all.all());
    EXPECT_EQ(all.describe(), "ALL");
    for (const char* r : {"NA", "EU", "APAC", "AU", "ONLINE", "UNKNOWN"}) EXPECT_TRUE(all.includes(r));
    EXPECT_TRUE(RegionFilter::parse("all").all());
    EXPECT_TRUE(RegionFilter::fromCodes({}).all());

    const RegionFilter na_eu = RegionFilter::parse(" eu, na ");
    EXPECT_FALSE(na_eu.all());
    EXPECT_EQ(na_eu.describe(), "NA,EU");
    EXPECT_TRUE(na_eu.includes("NA"));
    EXPECT_TRUE(na_eu.includes("EU"));
    EXPECT_FALSE(na_eu.includes("APAC"));
    EXPECT_FALSE(na_eu.includes("ONLINE"));   // only when named
    EXPECT_FALSE(na_eu.includes("UNKNOWN"));  // only when named
    EXPECT_TRUE(na_eu.includes(std::vector<std::string>{"APAC", "EU"}));

    const RegionFilter online = RegionFilter::parse("Online,unknown");
    EXPECT_TRUE(online.includes("ONLINE"));
    EXPECT_TRUE(online.includes("UNKNOWN"));
    EXPECT_FALSE(online.includes("NA"));
    EXPECT_EQ(RegionFilter::fromCodes({"apac", "au"}).describe(), "APAC,AU");

    EXPECT_THROW(RegionFilter::parse("NA,LATAM"), std::invalid_argument);
    EXPECT_THROW(RegionFilter::parse(""), std::invalid_argument);
    EXPECT_THROW(RegionFilter::parse("NA,,EU"), std::invalid_argument);
    try {
        RegionFilter::parse("xx");
        FAIL();
    } catch (const std::invalid_argument& e) {
        EXPECT_NE(std::string(e.what()).find("unknown region 'xx'"), std::string::npos);
    }
}

/// Seven Kai'Sa lists: 3 NA, 2 EU, 1 ONLINE, 1 with no header (UNKNOWN).
struct RegionCorpus {
    ScratchDir dir{"corpus"};
    RegionCorpus() {
        const auto lists = kaisaLists();
        if (lists.size() < 7) return;
        const char* headers[7] = {"NA", "NA", "na", "EU", "Eu", "ONLINE", nullptr};
        for (int i = 0; i < 7; ++i) {
            std::string text = withoutRegion(lists[static_cast<std::size_t>(i)]);
            if (headers[i]) text = std::string("# region: ") + headers[i] + "\n" + text;
            writeFile(dir.path / "internal" / "tournament-data" / "ev" / ("list" + std::to_string(i) + ".txt"), text);
        }
    }
    std::vector<std::string> roots() const { return {(dir.path / "internal" / "tournament-data").string()}; }
};

TEST_F(DeckBuilderV2Test, RegionFiltersRankCardsPlayrates) {
    RegionCorpus corpus;
    if (kaisaLists().size() < 7) GTEST_SKIP() << "fewer than 7 Kai'Sa lists";
    const CardDefId legend = named(kKaisa).id;
    auto lists = [&](const char* spec) {
        const RegionFilter f = spec ? RegionFilter::parse(spec) : RegionFilter{};
        return computePlayrates(g_db, legend, corpus.roots(), f).lists;
    };
    EXPECT_EQ(lists(nullptr), 7);
    EXPECT_EQ(computePlayrates(g_db, legend, corpus.roots()).lists, 7);
    EXPECT_EQ(lists("NA"), 3);
    EXPECT_EQ(lists("EU"), 2);
    EXPECT_EQ(lists("na,eu"), 5);
    EXPECT_EQ(lists("ONLINE"), 1);
    EXPECT_EQ(lists("UNKNOWN"), 1);
    EXPECT_EQ(lists("APAC,AU"), 0);
    EXPECT_EQ(lists("ALL"), 7);
}

TEST_F(DeckBuilderV2Test, RegionFiltersBuildDeckCorpus) {
    RegionCorpus corpus;
    if (kaisaLists().size() < 7) GTEST_SKIP() << "fewer than 7 Kai'Sa lists";
    const DeckValidator validator(g_db);
    for (const auto& [codes, expect] : std::vector<std::pair<std::vector<std::string>, int>>{
             {{}, 7}, {{"NA"}, 3}, {{"na", "eu"}, 5}, {{"UNKNOWN"}, 1}, {{"ONLINE"}, 1}}) {
        for (BuildMode mode : {BuildMode::Legacy, BuildMode::Ranked}) {
            DeckBuildOptions options;
            options.mode = mode;
            options.regions = codes;
            const DeckBuild built = buildLegendDeck(g_db, kKaisa, corpus.roots(), options);
            EXPECT_EQ(built.region_lists, expect) << toString(mode) << " " << built.region_filter;
            if (mode == BuildMode::Legacy) {
                EXPECT_EQ(static_cast<int>(built.split_sources.size()), expect);
            }
            EXPECT_TRUE(validator.validateOn(built.deck, kRadiance).is_legal);
        }
    }
    DeckBuildOptions bad;
    bad.regions = {"LATAM"};
    EXPECT_THROW(buildLegendDeck(g_db, kKaisa, corpus.roots(), bad), std::invalid_argument);
    // ALL with the legacy mode is the legacy build.
    EXPECT_EQ(buildLegendDeck(g_db, kKaisa, corpus.roots(), DeckBuildOptions{}).list,
              buildLegendDeck(g_db, kKaisa, corpus.roots()).list);
}

// ─── C. Archetype clustering ────────────────────────────────────────────────

TEST_F(DeckBuilderV2Test, WeightedJaccardDistance) {
    EXPECT_DOUBLE_EQ(weightedJaccardDistance({{"a", 2}, {"b", 1}}, {{"a", 1}, {"c", 1}}), 0.75);
    EXPECT_DOUBLE_EQ(weightedJaccardDistance({{"a", 3}}, {{"a", 3}}), 0.0);
    EXPECT_DOUBLE_EQ(weightedJaccardDistance({{"a", 3}}, {{"b", 3}}), 1.0);
    EXPECT_DOUBLE_EQ(weightedJaccardDistance({}, {}), 0.0);
    const CardMultiset x{{"a", 3}, {"b", 3}, {"c", 2}, {"d", 1}};
    const CardMultiset y{{"a", 3}, {"b", 2}, {"c", 3}, {"e", 1}};
    EXPECT_DOUBLE_EQ(weightedJaccardDistance(x, y), weightedJaccardDistance(y, x));
    EXPECT_DOUBLE_EQ(weightedJaccardDistance(x, y), 1.0 - 7.0 / 11.0);
}

TEST_F(DeckBuilderV2Test, UpgmaClustersAndMedoidsAreExact) {
    // Shell A: d(A0,A1) = d(A0,A2) = 0.2, d(A1,A2) = 4/11.
    // Shell B: d(B0,B1) = 0.1, d(B0,B2) = 0.5, d(B1,B2) = 5/12. A-B = 1.
    const std::vector<CardMultiset> lists = {
        {{"a", 3}, {"b", 3}, {"c", 3}},
        {{"a", 3}, {"b", 3}, {"c", 2}, {"d", 1}},
        {{"a", 3}, {"b", 2}, {"c", 3}, {"e", 1}},
        {{"p", 3}, {"q", 3}, {"r", 3}},
        {{"p", 3}, {"q", 3}, {"r", 3}, {"s", 1}},
        {{"p", 3}, {"q", 3}, {"s", 3}},
    };
    const std::vector<std::string> displays = {"a0", "a1", "a2", "b0", "b1", "b2"};
    const auto clusters = clusterArchetypes(lists, displays);
    ASSERT_EQ(clusters.size(), 2u);
    EXPECT_EQ(clusters[0].members, (std::vector<int>{0, 1, 2}));
    EXPECT_EQ(clusters[1].members, (std::vector<int>{3, 4, 5}));
    EXPECT_EQ(clusters[0].medoid, 0);  // sums 0.4 < 0.5636
    EXPECT_EQ(clusters[1].medoid, 4);  // sums 0.5167 < 0.6 < 0.9167
    EXPECT_NEAR(clusters[0].mean_distance, (0.2 + 0.2 + 4.0 / 11.0) / 3.0, 1e-12);
    EXPECT_NEAR(clusters[1].mean_distance, (0.1 + 0.5 + 5.0 / 12.0) / 3.0, 1e-12);
    // Same input, same answer.
    const auto again = clusterArchetypes(lists, displays);
    ASSERT_EQ(again.size(), clusters.size());
    for (std::size_t i = 0; i < again.size(); ++i) {
        EXPECT_EQ(again[i].members, clusters[i].members);
        EXPECT_EQ(again[i].medoid, clusters[i].medoid);
    }
}

TEST_F(DeckBuilderV2Test, UpgmaTieBreakAndThresholdAreExact) {
    // X-Y = Y-Z = 0.5 exactly (a tie, at tau), X-Z = 0.8, W far from all.
    // The tie merges the smaller (min index) pair, X+Y; then {X,Y}-Z
    // averages 0.65 > 0.5 and stops.
    const std::vector<CardMultiset> lists = {
        {{"p", 10}, {"q", 10}, {"a", 10}},  // X
        {{"p", 10}, {"q", 10}, {"r", 10}},  // Y
        {{"q", 10}, {"r", 10}, {"b", 10}},  // Z
        {{"w", 30}},                        // W
    };
    ASSERT_DOUBLE_EQ(weightedJaccardDistance(lists[0], lists[1]), 0.5);
    ASSERT_DOUBLE_EQ(weightedJaccardDistance(lists[1], lists[2]), 0.5);
    ASSERT_DOUBLE_EQ(weightedJaccardDistance(lists[0], lists[2]), 0.8);
    const auto clusters = clusterArchetypes(lists, {"x", "y", "z", "w"});
    ASSERT_EQ(clusters.size(), 3u);
    EXPECT_EQ(clusters[0].members, (std::vector<int>{0, 1}));
    EXPECT_EQ(clusters[0].medoid, 0);  // tie on summed distance: display "x" < "y"
    // Singletons: equal size and mean, then medoid display ascending.
    EXPECT_EQ(clusters[1].members, (std::vector<int>{3}));  // "w"
    EXPECT_EQ(clusters[2].members, (std::vector<int>{2}));  // "z"

    // Fewer than 4 lists: one cluster, even when they are far apart.
    const auto small = clusterArchetypes({lists[0], lists[2], lists[3]}, {"x", "z", "w"});
    ASSERT_EQ(small.size(), 1u);
    EXPECT_EQ(small[0].members, (std::vector<int>{0, 1, 2}));
    EXPECT_TRUE(clusterArchetypes({}, {}).empty());
    EXPECT_THROW(clusterArchetypes({lists[0]}, {}), std::invalid_argument);
}

/// Shell A: four real Kai'Sa lists. Shell B: three copies of the legacy
/// no-saved-list Kai'Sa build (a pool-built list far from the meta).
struct TwoShellCorpus {
    ScratchDir dir{"shells"};
    std::vector<std::string> a_displays, b_displays;
    bool ok = false;
    TwoShellCorpus() {
        const auto lists = kaisaLists();
        if (lists.size() < 4) return;
        const fs::path root = dir.path / "internal" / "tournament-data";
        for (int i = 0; i < 4; ++i) {
            const fs::path p = root / "a" / ("a" + std::to_string(i) + ".txt");
            writeFile(p, withoutRegion(lists[static_cast<std::size_t>(i)]));
            a_displays.push_back("internal/tournament-data/a/a" + std::to_string(i) + ".txt");
        }
        const DeckBuild shell_b = buildLegendDeck(g_db, kKaisa, std::vector<std::string>{});
        for (int i = 0; i < 3; ++i) {
            writeFile(root / "b" / ("b" + std::to_string(i) + ".txt"), shell_b.list);
            b_displays.push_back("internal/tournament-data/b/b" + std::to_string(i) + ".txt");
        }
        ok = true;
    }
    std::vector<std::string> roots() const { return {(dir.path / "internal" / "tournament-data").string()}; }
};

CardMultiset multisetOf(const DeckSubmission& deck) {
    CardMultiset v;
    for (CardDefId id : deck.main_deck) ++v[g_db.get(id).name];
    ++v[g_db.get(deck.chosen_champion).name];
    return v;
}

TEST_F(DeckBuilderV2Test, IncompatibleShellsStayInSeparateClusters) {
    TwoShellCorpus corpus;
    if (!corpus.ok) GTEST_SKIP() << "fewer than 4 Kai'Sa lists";
    const DeckValidator validator(g_db);
    for (BuildMode mode : {BuildMode::Ranked, BuildMode::Sleeper}) {
        DeckBuildOptions options;
        options.mode = mode;
        options.archetype_index = 0;
        const DeckBuild a = buildLegendDeck(g_db, kKaisa, corpus.roots(), options);
        options.archetype_index = 1;
        const DeckBuild b = buildLegendDeck(g_db, kKaisa, corpus.roots(), options);
        options.archetype_index = 9;  // clamped to the last cluster
        const DeckBuild clamped = buildLegendDeck(g_db, kKaisa, corpus.roots(), options);

        ASSERT_EQ(a.cluster_count, 2) << toString(mode);
        EXPECT_EQ(a.cluster_size, 4);
        EXPECT_EQ(b.cluster_size, 3);
        EXPECT_EQ(clamped.archetype_index, 1);
        EXPECT_EQ(clamped.list, b.list);
        EXPECT_EQ(std::set<std::string>(a.cluster_members.begin(), a.cluster_members.end()),
                  std::set<std::string>(corpus.a_displays.begin(), corpus.a_displays.end()));
        EXPECT_EQ(std::set<std::string>(b.cluster_members.begin(), b.cluster_members.end()),
                  std::set<std::string>(corpus.b_displays.begin(), corpus.b_displays.end()));
        EXPECT_NE(std::find(corpus.a_displays.begin(), corpus.a_displays.end(), a.anchor_list), corpus.a_displays.end());
        EXPECT_EQ(b.anchor_list, corpus.b_displays.front());  // identical lists: display tie-break
        EXPECT_EQ(a.split_sources.size(), 4u);
        EXPECT_EQ(b.split_sources.size(), 3u);

        // Not blended: each build stays near its own shell.
        const DeckSubmission a_medoid = DeckValidator::loadFromDeckList(
            (corpus.dir.path / a.anchor_list).string(), g_db);
        const DeckSubmission b_shell = DeckValidator::loadFromDeckList(
            (corpus.dir.path / corpus.b_displays.front()).string(), g_db);
        const double a_to_a = weightedJaccardDistance(multisetOf(a.deck), multisetOf(a_medoid));
        const double a_to_b = weightedJaccardDistance(multisetOf(a.deck), multisetOf(b_shell));
        const double b_to_b = weightedJaccardDistance(multisetOf(b.deck), multisetOf(b_shell));
        const double b_to_a = weightedJaccardDistance(multisetOf(b.deck), multisetOf(a_medoid));
        EXPECT_LT(a_to_a, a_to_b) << toString(mode);
        EXPECT_LT(b_to_b, b_to_a) << toString(mode);
        EXPECT_LE(a.swaps.size(), 6u);
        EXPECT_TRUE(validator.validateOn(a.deck, kRadiance).is_legal);
        EXPECT_TRUE(validator.validateOn(b.deck, kRadiance).is_legal);
    }
}

// ─── D. Utility, objective, local search ────────────────────────────────────

TEST_F(DeckBuilderV2Test, BuildModeParsing) {
    EXPECT_EQ(parseBuildMode("Ranked"), BuildMode::Ranked);
    EXPECT_EQ(parseBuildMode(" sleeper "), BuildMode::Sleeper);
    EXPECT_EQ(parseBuildMode("LEGACY"), BuildMode::Legacy);
    EXPECT_FALSE(parseBuildMode("best").has_value());
    EXPECT_STREQ(toString(BuildMode::Sleeper), "sleeper");
    EXPECT_EQ(DeckBuildOptions{}.mode, BuildMode::Legacy);
    EXPECT_EQ(DeckBuildOptions{}.legality_date, kRadiance);
    EXPECT_EQ(DeckBuildOptions{}.swap_budget, 6);
    EXPECT_EQ(DeckBuildOptions{}.max_sleeper_copies, 6);
    EXPECT_DOUBLE_EQ(DeckBuildOptions{}.sleeper_bonus, 0.35);
}

TEST_F(DeckBuilderV2Test, UtilityBlendAndDiminishingCopies) {
    EXPECT_DOUBLE_EQ(copyGamma(2, 1), 1.00);
    EXPECT_DOUBLE_EQ(copyGamma(2, 2), 0.94);
    EXPECT_DOUBLE_EQ(copyGamma(4, 3), 0.86);
    EXPECT_DOUBLE_EQ(copyGamma(5, 2), 0.85);
    EXPECT_DOUBLE_EQ(copyGamma(7, 3), 0.70);
    EXPECT_DOUBLE_EQ(copyGamma(7, 9), 0.70);

    EXPECT_NEAR(baseUtility(BuildMode::Ranked, 1.5, 0.0, 0.4, true, 0.35), 0.55 * 0.5 + 0.45 * 0.4, 1e-12);
    EXPECT_NEAR(baseUtility(BuildMode::Ranked, 1.5, 1.5, 0.0, false, 0.35), 0.5, 1e-12);
    EXPECT_NEAR(baseUtility(BuildMode::Ranked, 9.0, 0.0, 1.0, true, 0.35), 1.0, 1e-12);  // E clamps at 3
    EXPECT_NEAR(baseUtility(BuildMode::Sleeper, 1.5, 1.5, 0.10, true, 0.35),
                0.45 * 0.5 + 0.20 * 0.10 + 0.35 * 0.5, 1e-12);
    // Sl_norm is 0 at or above 15% playrate.
    EXPECT_NEAR(baseUtility(BuildMode::Sleeper, 1.5, 1.5, 0.15, true, 0.35), 0.45 * 0.5 + 0.20 * 0.15, 1e-12);
    EXPECT_NEAR(baseUtility(BuildMode::Sleeper, 1.5, 6.0, 0.0, true, 0.5), 0.45 * 0.5 + 0.5, 1e-12);
}

TEST_F(DeckBuilderV2Test, ObjectiveTermsArePinned) {
    SearchTable table;
    table[1] = {"cheap", CardType::Unit, 2, 0, 2, 1.0, 1.0, 0.5, false};
    table[2] = {"big", CardType::Spell, 6, 2, 5, 1.0, 1.0, 0.5, false};
    table[3] = {"gear", CardType::Gear, 1, 1, 0, 0.5, 1.0, 0.0, true};
    const auto id = [](uint32_t r) { return CardDefId::fromRaw(r); };
    const std::vector<CardDefId> main = {id(1), id(1), id(1), id(2), id(2), id(2), id(3)};
    ObjectiveTargets targets;
    targets.bands = {1, 0, 3, 0, 0, 3};
    targets.units = 3;
    targets.spells = 3;
    targets.gear = 1;
    targets.anchor_power = 1;
    ObjectiveTerms t = evaluateObjective(main, table, targets);
    EXPECT_NEAR(t.utility, (1.0 + 0.94 + 0.86) + (1.0 + 0.85 + 0.70) + 0.5, 1e-12);
    EXPECT_NEAR(t.curve_dev, 0.0, 1e-12);
    EXPECT_NEAR(t.type_dev, 0.0, 1e-12);
    // power 2*3 + 1 = 7; 7 - 1 - 2 = 4.
    EXPECT_NEAR(t.power_excess, 4.0, 1e-12);
    EXPECT_NEAR(t.total, t.utility - 0.08 * 4.0, 1e-12);

    targets.anchor_power = 7;
    targets.bands = {0, 0, 4, 0, 0, 3};  // |1-0| + |3-4| = 2 -> 1.0
    targets.units = 4;                   // |3-4| + |1-0| for gear -> 1.0
    targets.gear = 0;
    t = evaluateObjective(main, table, targets);
    EXPECT_NEAR(t.power_excess, 0.0, 1e-12);  // within the +2 slack
    EXPECT_NEAR(t.curve_dev, 1.0, 1e-12);
    EXPECT_NEAR(t.type_dev, 1.0, 1e-12);
    EXPECT_NEAR(t.total, t.utility - 0.12 - 0.18, 1e-12);
    EXPECT_EQ(sleeperCopies(main, table), 1);
}

/// A search table over `ids` from the card DB with every utility `u`.
SearchTable tableFor(const std::vector<CardDefId>& ids, double u, double p_meta) {
    SearchTable table;
    for (CardDefId id : ids) {
        const CardDef& d = g_db.get(id);
        std::string name = d.name;
        std::transform(name.begin(), name.end(), name.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        SearchCard c;
        c.name = name;
        c.type = d.card_type;
        c.energy_cost = d.energy_cost;
        c.power_cost = d.power_cost;
        c.band = std::clamp(d.energy_cost - 1, 0, 5);
        c.utility = u;
        c.p_meta = p_meta;
        c.sleeper_eligible = p_meta < kSleeperPlayrate;
        table[id.raw()] = c;
    }
    return table;
}

ObjectiveTargets targetsOf(const std::vector<CardDefId>& main, const SearchTable& table) {
    ObjectiveTargets t;
    for (CardDefId id : main) {
        const SearchCard& c = table.at(id.raw());
        ++t.bands[static_cast<std::size_t>(c.band)];
        if (c.type == CardType::Unit) ++t.units;
        else if (c.type == CardType::Spell) ++t.spells;
        else ++t.gear;
        t.anchor_power += c.power_cost;
    }
    return t;
}

TEST_F(DeckBuilderV2Test, HillClimbHonorsCoreStapleLock) {
    const RandomDeckBuilder builder(g_db, kRadiance);
    const DeckModel model(g_db, kRadiance);
    DeckSubmission deck = builder.build(3);
    const std::vector<CardDefId> original = deck.main_deck;
    // Every deck card is a core staple (p_meta 0.9) worth nothing; the rest
    // of the pool is worth a lot. Only a second or third copy may leave.
    SearchTable table = tableFor(deck.main_deck, 0.0, 0.9);
    std::vector<CardDefId> candidates;
    for (CardDefId id : model.poolFor(deck.legend).cards) {
        if (table.count(id.raw())) continue;
        const SearchTable one = tableFor({id}, 5.0, 0.5);
        table.insert(one.begin(), one.end());
        candidates.push_back(id);
    }
    const ObjectiveTargets targets = targetsOf(deck.main_deck, table);
    LocalSearchConfig config;
    config.swap_budget = 39;
    const auto swaps = hillClimb(deck, deck.legend, candidates, table, targets, model, nullptr, config, g_db);
    EXPECT_FALSE(swaps.empty());
    std::set<std::string> before, after;
    for (CardDefId id : original) before.insert(g_db.get(id).name);
    for (CardDefId id : deck.main_deck) after.insert(g_db.get(id).name);
    for (const std::string& name : before) EXPECT_TRUE(after.count(name)) << name << " lost its last copy";
    for (const SearchSwap& s : swaps) EXPECT_GT(s.delta, kMinDelta);
    EXPECT_TRUE(DeckValidator(g_db).validateOn(deck, kRadiance).is_legal);

    // Without the lock (p_meta 0.5) the same search drops whole names.
    DeckSubmission free_deck = builder.build(3);
    SearchTable free_table = tableFor(free_deck.main_deck, 0.0, 0.5);
    for (CardDefId id : candidates) free_table[id.raw()] = table.at(id.raw());
    hillClimb(free_deck, free_deck.legend, candidates, free_table, targets, model, nullptr, config, g_db);
    std::set<std::string> free_after;
    for (CardDefId id : free_deck.main_deck) free_after.insert(g_db.get(id).name);
    int dropped = 0;
    for (const std::string& name : before) dropped += free_after.count(name) == 0;
    EXPECT_GT(dropped, 0);
}

TEST_F(DeckBuilderV2Test, HillClimbHonorsSleeperCapAndBudget) {
    const RandomDeckBuilder builder(g_db, kRadiance);
    const DeckModel model(g_db, kRadiance);
    for (int cap : {0, 2, 4}) {
        DeckSubmission deck = builder.build(5);
        SearchTable table = tableFor(deck.main_deck, 0.0, 0.5);  // not sleepers
        std::vector<CardDefId> candidates;
        for (CardDefId id : model.poolFor(deck.legend).cards) {
            if (table.count(id.raw())) continue;
            const SearchTable one = tableFor({id}, 3.0, 0.0);  // sleepers
            table.insert(one.begin(), one.end());
            candidates.push_back(id);
        }
        const ObjectiveTargets targets = targetsOf(deck.main_deck, table);
        LocalSearchConfig config;
        config.mode = BuildMode::Sleeper;
        config.max_sleeper_copies = cap;
        config.swap_budget = 6;
        const auto swaps = hillClimb(deck, deck.legend, candidates, table, targets, model, nullptr, config, g_db);
        EXPECT_EQ(sleeperCopies(deck.main_deck, table), cap) << "cap " << cap;
        EXPECT_EQ(static_cast<int>(swaps.size()), cap);
        // Ranked mode has no cap: the budget is the limit.
        DeckSubmission ranked = builder.build(5);
        config.mode = BuildMode::Ranked;
        const auto r = hillClimb(ranked, ranked.legend, candidates, table, targets, model, nullptr, config, g_db);
        EXPECT_EQ(r.size(), 6u);
        config.swap_budget = 0;
        DeckSubmission none = builder.build(5);
        EXPECT_TRUE(hillClimb(none, none.legend, candidates, table, targets, model, nullptr, config, g_db).empty());
        EXPECT_EQ(none.main_deck, builder.build(5).main_deck);
    }
}

TEST_F(DeckBuilderV2Test, HillClimbPowerExcessDiscouragesPowerHeavySwaps) {
    const RandomDeckBuilder builder(g_db, kRadiance);
    const DeckModel model(g_db, kRadiance);
    DeckSubmission deck = builder.build(9);
    SearchTable table = tableFor(deck.main_deck, 0.5, 0.5);
    // One candidate barely better in utility but costing power: the swap pays
    // the power penalty once the +2 slack is used up.
    CardDefId power_card = kInvalidId;
    for (CardDefId id : model.poolFor(deck.legend).cards) {
        const CardDef& d = g_db.get(id);
        if (!table.count(id.raw()) && d.power_cost >= 1 && d.super_type != SuperType::Signature) {
            power_card = id;
            break;
        }
    }
    if (power_card == kInvalidId) GTEST_SKIP() << "no power-cost card in the pool";
    const SearchTable one = tableFor({power_card}, 0.51, 0.5);
    table.insert(one.begin(), one.end());
    ObjectiveTargets targets = targetsOf(deck.main_deck, table);
    targets.anchor_power -= 10;  // the deck is already far above D_0's power
    LocalSearchConfig config;
    const auto swaps = hillClimb(deck, deck.legend, {power_card}, table, targets, model, nullptr, config, g_db);
    for (const SearchSwap& s : swaps) EXPECT_GT(g_db.get(s.out).power_cost, 0) << "a power-free card left for a power card";
}

// ─── D. Build modes end to end ──────────────────────────────────────────────

void expectLegalShape(const DeckBuild& built) {
    const DeckValidator validator(g_db);
    const ValidationResult r = validator.validateOn(built.deck, built.legality_date);
    EXPECT_TRUE(r.is_legal) << built.build_mode;
    EXPECT_EQ(built.deck.main_deck.size() + 1, 40u);
    EXPECT_EQ(built.deck.rune_deck.size(), 12u);
    EXPECT_EQ(built.deck.battlefields.size(), 3u);
    EXPECT_EQ(built.units + built.spells + built.gear, 39);
    // The list text reads back as the same deck.
    ScratchDir dir("readback");
    writeFile(dir.path / "d.txt", built.list);
    const DeckSubmission back = DeckValidator::loadFromDeckList((dir.path / "d.txt").string(), g_db);
    EXPECT_EQ(back.main_deck, built.deck.main_deck);
    EXPECT_EQ(back.chosen_champion, built.deck.chosen_champion);
}

TEST_F(DeckBuilderV2Test, LegacyModeIsTheLegacyBuild) {
    const auto roots = discoverDeckListRoots();
    for (const char* legend : {kKaisa, "Jinx, Loose Cannon", "Viktor, Herald of the Arcane"}) {
        if (!g_db.findByName(legend)) continue;
        const DeckBuild old = buildLegendDeck(g_db, legend, roots);
        const DeckBuild opt = buildLegendDeck(g_db, legend, roots, DeckBuildOptions{});
        DeckBuildOptions with_roots;
        with_roots.list_roots = roots;
        const DeckBuild opt2 = buildLegendDeck(g_db, legend, with_roots);
        EXPECT_EQ(old.list, opt.list) << legend;
        EXPECT_EQ(old.list, opt2.list) << legend;
        EXPECT_EQ(old.notes, opt.notes) << legend;
        EXPECT_EQ(old.split_sources, opt.split_sources) << legend;
        EXPECT_EQ(opt.build_mode, "legacy");
        EXPECT_EQ(opt.region_filter, "ALL");
        EXPECT_TRUE(opt.swaps.empty());
        EXPECT_EQ(buildLegendDeck(g_db, legend).list, old.list) << legend;
    }
}

TEST_F(DeckBuilderV2Test, RankedAndSleeperAreDeterministicAndLegal) {
    const auto roots = discoverDeckListRoots();
    for (BuildMode mode : {BuildMode::Ranked, BuildMode::Sleeper}) {
        DeckBuildOptions options;
        options.mode = mode;
        const DeckBuild one = buildLegendDeck(g_db, kKaisa, roots, options);
        const DeckBuild two = buildLegendDeck(g_db, kKaisa, roots, options);
        EXPECT_EQ(one.list, two.list) << toString(mode);
        EXPECT_EQ(one.notes, two.notes) << toString(mode);
        EXPECT_EQ(one.build_mode, toString(mode));
        expectLegalShape(one);
        EXPECT_LE(one.swaps.size(), 6u);
        EXPECT_GE(one.objective_final, one.objective_anchor - 1e-9);
        if (one.region_lists > 0) {
            EXPECT_GE(one.cluster_count, 1);
            EXPECT_FALSE(one.anchor_list.empty());
            EXPECT_GE(one.cluster_size, 1);
        }
        bool logged = false;
        for (const std::string& n : one.notes) logged = logged || n.rfind("Build mode: ", 0) == 0;
        EXPECT_TRUE(logged);
        for (const auto& s : one.swaps) {
            bool found = false;
            for (const std::string& n : one.notes)
                found = found || n.find("-1 " + s.out_name + " / +1 " + s.in_name) != std::string::npos;
            EXPECT_TRUE(found) << s.out_name << " -> " << s.in_name;
        }
    }
    // swap_budget 0: the (legalized) anchor as is.
    DeckBuildOptions zero;
    zero.mode = BuildMode::Ranked;
    zero.swap_budget = 0;
    const DeckBuild anchor = buildLegendDeck(g_db, kKaisa, roots, zero);
    EXPECT_TRUE(anchor.swaps.empty());
    EXPECT_DOUBLE_EQ(anchor.objective_final, anchor.objective_anchor);
    expectLegalShape(anchor);
}

TEST_F(DeckBuilderV2Test, SleeperSurfacesLegalLowPlayrateSwapsUnderTheCap) {
    const auto roots = discoverDeckListRoots();
    DeckBuildOptions options;
    options.mode = BuildMode::Sleeper;
    const DeckBuild built = buildLegendDeck(g_db, kKaisa, roots, options);
    expectLegalShape(built);
    if (built.region_lists == 0) GTEST_SKIP() << "no saved Kai'Sa lists";
    EXPECT_FALSE(built.sleeper_picks.empty());
    int sleeper_swaps = 0;
    for (const auto& s : built.swaps) {
        if (!s.sleeper) continue;
        ++sleeper_swaps;
        EXPECT_LT(s.playrate, 0.15) << s.in_name;
        EXPECT_GT(s.efficiency, 1.0) << s.in_name;
        // Same card type keeps the curve coherent? Not required, but the
        // copy must be legal: the final deck is validated above.
    }
    EXPECT_GT(sleeper_swaps, 0);
    EXPECT_LE(built.sleeper_copies, std::max(options.max_sleeper_copies, built.anchor_sleeper_copies));
    EXPECT_LE(built.sleeper_copies, options.max_sleeper_copies);

    for (int cap : {0, 1, 2}) {
        DeckBuildOptions capped = options;
        capped.max_sleeper_copies = cap;
        const DeckBuild c = buildLegendDeck(g_db, kKaisa, roots, capped);
        expectLegalShape(c);
        EXPECT_LE(c.sleeper_copies, std::max(cap, c.anchor_sleeper_copies)) << "cap " << cap;
    }
    // Ranked keeps fewer sleepers than sleeper mode.
    DeckBuildOptions ranked = options;
    ranked.mode = BuildMode::Ranked;
    EXPECT_LE(buildLegendDeck(g_db, kKaisa, roots, ranked).sleeper_copies, built.sleeper_copies);
}

TEST_F(DeckBuilderV2Test, NoSavedListAnchorsOnTheLegacyShell) {
    for (BuildMode mode : {BuildMode::Ranked, BuildMode::Sleeper}) {
        DeckBuildOptions options;
        options.mode = mode;
        const DeckBuild built = buildLegendDeck(g_db, kKaisa, std::vector<std::string>{}, options);
        expectLegalShape(built);
        EXPECT_EQ(built.region_lists, 0);
        EXPECT_EQ(built.cluster_count, 0);
        EXPECT_TRUE(built.anchor_list.empty());
        EXPECT_TRUE(built.sleeper_picks.empty());  // no playrates, no sleeper claim
        for (const auto& s : built.swaps) EXPECT_FALSE(s.sleeper);
        options.swap_budget = 0;
        const DeckBuild shell = buildLegendDeck(g_db, kKaisa, std::vector<std::string>{}, options);
        DeckSubmission legacy = buildLegendDeck(g_db, kKaisa, std::vector<std::string>{}).deck;
        EXPECT_EQ(shell.deck.main_deck, legacy.main_deck);
    }
}

TEST_F(DeckBuilderV2Test, ExplicitLegalityDateZeroBuildsForToday) {
    DeckBuildOptions options;
    options.mode = BuildMode::Ranked;
    options.legality_date = 0;
    const DeckBuild built = buildLegendDeck(g_db, kKaisa, discoverDeckListRoots(), options);
    EXPECT_EQ(built.legality_date, utcCalendarDate());
    EXPECT_TRUE(DeckValidator(g_db).validateOn(built.deck, 0).is_legal);
}

}  // namespace riftbound::test::deck_builder_v2
