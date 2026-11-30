#pragma once
/// @file deck_validator.h
/// Validates deck submissions against tournament rules.
///
/// Rules enforced (from tournament-rules.md and core-rules.md):
///   - Main deck exactly 40 cards (including chosen champion)
///   - Rune deck exactly 12 runes
///   - Exactly 3 battlefields with unique names
///   - Sideboard 0-10 cards (Tournament Rules 601.1.c.1)
///   - All main deck + sideboard cards match legend's domain identity
///   - All runes match legend's domain identity
///   - Max 3 copies of any named card across main deck + sideboard
///   - Main deck + sideboard hold only units, gear and spells; no token cards
///   - Max 3 total signature cards, all carrying the legend's champion tag
///   - Chosen champion must be a champion unit carrying the legend's champion tag
///   - No banned cards (CardDef::banned, CardDef::banned_from, or a CSV list)

#include "core/card_db.h"
#include "core/types.h"

#include <set>
#include <string>
#include <vector>

namespace riftbound {

/// Date Constructed legality is judged on, as YYYYMMDD.
///
/// The default, and setLegalityDate(0), is the UTC calendar date, so a
/// scheduled ban (CardDef::banned_from) starts rejecting decks on that date
/// with no further flag. A test pins the clock before it builds a deck or a
/// RandomDeckBuilder (that pool is taken once, at construction):
///
///     setLegalityDate(20261122);   // the day before the Radiance bans
///     setLegalityDate(20261123);   // the day they take effect
///     setLegalityDate(0);          // back to the UTC calendar date
void setLegalityDate(int yyyymmdd);
int legalityDate();

/// The UTC calendar date as YYYYMMDD (what `legalityDate()` returns when no
/// date is pinned).
int utcCalendarDate();

/// An explicit legality date as the dated APIs read it: 0 means the UTC
/// calendar date (the same rule as `setLegalityDate(0)`); any other value is
/// returned as is. `validateOn`, `isBannedOn`, `isLegalSwap` and the dated
/// constructors (`RandomDeckBuilder`, `DeckModel`, `CardRanker`) resolve
/// their date through this. Reads no global state.
inline int resolveLegalityDate(int yyyymmdd) {
    return yyyymmdd != 0 ? yyyymmdd : utcCalendarDate();
}

/// A deck submission to be validated before a game.
/// Constructed sideboard limit (Tournament Rules 601.1.c.1).
inline constexpr std::size_t kMaxSideboardSize = 10;

struct DeckSubmission {
    CardDefId legend = kInvalidId;           // kInvalidId = none named
    CardDefId chosen_champion = kInvalidId;
    std::vector<CardDefId> main_deck;     // 39 cards (champion is separate)
    std::vector<CardDefId> rune_deck;     // 12 runes
    std::vector<CardDefId> battlefields;  // 3 battlefields
    std::vector<CardDefId> sideboard;     // 0-10 cards
    // Neeko, Blending In: up to three legends chosen at deckbuilding, besides
    // the champion legend. Empty when the deck has no Neeko. Not part of the
    // 40-card main deck.
    std::vector<CardDefId> neeko_legends;
    // Where the list was played (`# region: <CODE>` header, else a
    // `region` key in an event.json beside the file, else UNKNOWN). One of
    // NA, EU, APAC, AU, ONLINE, UNKNOWN (rules/region_filter.h). `regions`
    // holds every code a header names ("EU | APAC"); `region` is the first.
    // Metadata only: DeckValidator does not judge it.
    std::string region = "UNKNOWN";
    std::vector<std::string> regions = {"UNKNOWN"};
};

struct ValidationResult {
    bool is_legal = true;
    std::vector<std::string> errors;

    void addError(const std::string& msg) {
        is_legal = false;
        errors.push_back(msg);
    }
};

class DeckValidator {
public:
    explicit DeckValidator(const CardDB& db) : db_(db) {}

    /// Load ban list from CSV file. Format: SET,ID,'DISPLAY NAME'
    /// Note: display names are single-quoted because some contain commas.
    void loadBanList(const std::string& csv_path);

    /// Wild format (--wild): allow banned cards in decks. When set, the ban
    /// check is skipped entirely regardless of the loaded list or CardDef::banned.
    void setWild(bool wild) { wild_ = wild; }
    bool isWild() const { return wild_; }

    /// Check if a card_def_id is banned. Honors the CSV-loaded ban list, the
    /// card's CardDef::banned flag (in effect on every date), and
    /// CardDef::banned_from (in effect on and after that date, read from
    /// legalityDate()).
    bool isBanned(CardDefId id) const { return isBannedOn(id, legalityDate()); }

    /// `isBanned` on an explicit date (YYYYMMDD; 0 = the UTC calendar date,
    /// `resolveLegalityDate`). Reads no global state, so it is safe to call
    /// from many threads with different dates.
    bool isBannedOn(CardDefId id, int legality_date) const {
        if (wild_) return false;  // wild format: nothing is banned
        return banned_ids_.count(id) > 0 ||
               db_.get(id).bannedOn(resolveLegalityDate(legality_date));
    }

    /// Judges `deck` on today's legality date (`legalityDate()`). Same as
    /// `validateOn(deck, legalityDate())`.
    ValidationResult validate(const DeckSubmission& deck) const;

    /// Judges `deck` on `legality_date` (YYYYMMDD; 0 = the UTC calendar
    /// date, `resolveLegalityDate`) without reading or changing
    /// the process-wide date (`setLegalityDate`). Thread-safe for a validator
    /// that is not being modified (`loadBanList` / `setWild`) at the same time:
    /// deck search workers can each judge candidates on their own date.
    ValidationResult validateOn(const DeckSubmission& deck, int legality_date) const;

    /// Load a deck submission directly from a `.txt` deck list (the
    /// human-authored format: `Legend:` / `Champion:` / `MainDeck:` /
    /// `Battlefields:` / `Runes:` / `Sideboard:` sections of `N CardName`
    /// lines). Resolves names via CardDB::findByName. THROWS
    /// std::runtime_error on any parse failure — unreadable file, malformed
    /// line, unknown card name, or unknown/missing section.
    static DeckSubmission loadFromDeckList(const std::string& path, const CardDB& db);

private:
    const CardDB& db_;

    void checkLegend(const DeckSubmission& deck, ValidationResult& result) const;
    void checkChampion(const DeckSubmission& deck, ValidationResult& result,
                       const CardDef& legend) const;
    void checkMainDeckSize(const DeckSubmission& deck, ValidationResult& result) const;
    void checkMainDeckCardTypes(const DeckSubmission& deck, ValidationResult& result) const;
    void checkRuneDeckSize(const DeckSubmission& deck, ValidationResult& result) const;
    void checkBattlefields(const DeckSubmission& deck, ValidationResult& result) const;
    void checkSideboardSize(const DeckSubmission& deck, ValidationResult& result) const;
    void checkDomainIdentity(const DeckSubmission& deck, ValidationResult& result,
                             const CardDef& legend) const;
    void checkCopyLimits(const DeckSubmission& deck, ValidationResult& result) const;
    void checkSignatureLimits(const DeckSubmission& deck, ValidationResult& result,
                              const CardDef& legend) const;
    void checkRuneDomains(const DeckSubmission& deck, ValidationResult& result,
                          const CardDef& legend) const;
    void checkBanList(const DeckSubmission& deck, ValidationResult& result,
                      int legality_date) const;
    void checkNeekoLegends(const DeckSubmission& deck, ValidationResult& result) const;

    std::set<CardDefId> banned_ids_;
    std::vector<std::string> banned_names_;  // for error messages
    bool wild_ = false;                      // --wild: allow banned cards
};

} // namespace riftbound
