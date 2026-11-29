/// @file test_piltover_archive_import.cpp
/// Validates all imported decklists from Piltover Archive.
///
/// This test loads every deck list in decks/piltover-archive/ and validates
/// them against the November 23, 2026 Radiance banlist and Alpharune's
/// deck construction rules.

#include "rules/deck_validator.h"
#include "cards/card_registry.h"
#include "core/card_db.h"

#include <gtest/gtest.h>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace riftbound::test {

class PiltoverArchiveImportTest : public ::testing::Test {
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

    static std::string deckDir() {
        const char* root = std::getenv("RIFTBOUND_ROOT");
        return std::string(root ? root : ".") + "/decks/piltover-archive";
    }

    static CardRegistry* registry_;
    static CardDB* db_;
};

CardRegistry* PiltoverArchiveImportTest::registry_ = nullptr;
CardDB* PiltoverArchiveImportTest::db_ = nullptr;

TEST_F(PiltoverArchiveImportTest, AllImportedDecksAreValidUnderRadianceBanlist) {
    namespace fs = std::filesystem;
    
    const std::string base_dir = deckDir();
    if (!fs::exists(base_dir)) {
        GTEST_SKIP() << "decks/piltover-archive directory not found";
    }
    
    // Set legality date to November 23, 2026 (Radiance banlist)
    setLegalityDate(20261123);
    DeckValidator validator(*db_);
    
    int total_decks = 0;
    int valid_decks = 0;
    int invalid_decks = 0;
    std::vector<std::string> invalid_files;
    std::vector<std::string> parse_errors;
    
    for (const auto& legend_entry : fs::directory_iterator(base_dir)) {
        if (!legend_entry.is_directory()) continue;
        
        for (const auto& deck_entry : fs::directory_iterator(legend_entry.path())) {
            if (!deck_entry.is_regular_file()) continue;
            if (deck_entry.path().extension() != ".txt") continue;
            
            const std::string path = deck_entry.path().string();
            total_decks++;
            
            try {
                auto deck = DeckValidator::loadFromDeckList(path, *db_);
                auto result = validator.validate(deck);
                
                if (result.is_legal) {
                    valid_decks++;
                } else {
                    invalid_decks++;
                    std::string errors;
                    for (const auto& e : result.errors) {
                        if (!errors.empty()) errors += "; ";
                        errors += e;
                    }
                    invalid_files.push_back(deck_entry.path().filename().string() + ": " + errors);
                }
            } catch (const std::exception& e) {
                parse_errors.push_back(deck_entry.path().filename().string() + ": " + e.what());
            }
        }
    }
    
    // Reset legality date
    setLegalityDate(0);
    
    // Report results
    std::cout << "\n========================================" << std::endl;
    std::cout << "Piltover Archive Import Validation Results" << std::endl;
    std::cout << "========================================" << std::endl;
    std::cout << "Total decks:   " << total_decks << std::endl;
    std::cout << "Valid decks:   " << valid_decks << std::endl;
    std::cout << "Invalid decks: " << invalid_decks << std::endl;
    std::cout << "Parse errors:  " << parse_errors.size() << std::endl;
    
    if (!invalid_files.empty()) {
        std::cout << "\nInvalid decks:" << std::endl;
        for (const auto& f : invalid_files) {
            std::cout << "  - " << f << std::endl;
        }
    }
    
    if (!parse_errors.empty()) {
        std::cout << "\nParse errors:" << std::endl;
        for (const auto& e : parse_errors) {
            std::cout << "  - " << e << std::endl;
        }
    }
    
    // The test passes only if all decks are valid and no parse errors
    EXPECT_EQ(invalid_decks, 0) << "Some decks failed validation";
    EXPECT_EQ(parse_errors.size(), 0) << "Some decks failed to parse";
}

TEST_F(PiltoverArchiveImportTest, ImportReportExists) {
    namespace fs = std::filesystem;
    
    const std::string report_path = deckDir() + "/import_report.json";
    ASSERT_TRUE(fs::exists(report_path)) << "import_report.json not found";
    
    std::ifstream f(report_path);
    ASSERT_TRUE(f.is_open()) << "Cannot open import_report.json";
    
    std::string content((std::istreambuf_iterator<char>(f)),
                        std::istreambuf_iterator<char>());
    
    // Basic JSON structure check
    EXPECT_TRUE(content.find("\"total_legends\"") != std::string::npos);
    EXPECT_TRUE(content.find("\"total_imported\"") != std::string::npos);
    EXPECT_TRUE(content.find("\"total_skipped\"") != std::string::npos);
}

} // namespace riftbound::test
