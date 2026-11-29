/// @file validate_tournament_decks.cpp
/// Validate one or more .txt deck lists with DeckValidator on a pinned
/// legality date (default 20261123 — the Radiance banlist).
///
///   validate_tournament_decks [--date YYYYMMDD] PATH [PATH ...]
///   validate_tournament_decks [--date YYYYMMDD] --dir DIR
///
/// Prints one JSON object per deck to stdout and a summary line on stderr.
/// Exit 0 always unless a path cannot be opened or the arguments are bad.

#include "cards/card_registry.h"
#include "core/card_db.h"
#include "rules/deck_validator.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

using namespace riftbound;
namespace fs = std::filesystem;

int main(int argc, char** argv) {
    int date = 20261123;
    std::vector<std::string> paths;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--date" && i + 1 < argc) {
            date = std::stoi(argv[++i]);
        } else if (a == "--dir" && i + 1 < argc) {
            for (const auto& e : fs::directory_iterator(argv[++i])) {
                if (e.path().extension() == ".txt") paths.push_back(e.path().string());
            }
        } else if (a == "--help" || a == "-h") {
            std::cerr << "usage: validate_tournament_decks [--date YYYYMMDD] "
                         "PATH ... | --dir DIR\n";
            return 0;
        } else {
            paths.push_back(a);
        }
    }
    if (paths.empty()) {
        std::cerr << "no decks given\n";
        return 2;
    }
    std::sort(paths.begin(), paths.end());

    CardRegistry registry;
    registry.loadAll();
    CardDB db;
    db.buildFromClasses(registry);
    setLegalityDate(date);
    DeckValidator validator(db);

    int legal = 0, illegal = 0, load_fail = 0;
    for (const auto& path : paths) {
        nlohmann::json out;
        out["path"] = path;
        out["legality_date"] = date;
        try {
            const DeckSubmission deck = DeckValidator::loadFromDeckList(path, db);
            const ValidationResult r = validator.validate(deck);
            out["ok"] = r.is_legal;
            out["errors"] = r.errors;
            if (r.is_legal) ++legal;
            else ++illegal;
        } catch (const std::exception& e) {
            out["ok"] = false;
            out["errors"] = nlohmann::json::array({std::string("load: ") + e.what()});
            ++load_fail;
        }
        std::cout << out.dump() << "\n";
    }
    std::cerr << "legality_date=" << date
              << " legal=" << legal
              << " illegal=" << illegal
              << " load_fail=" << load_fail
              << " total=" << paths.size() << "\n";
    return 0;
}
