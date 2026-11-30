#pragma once
/// @file card_features.h
/// What a card's printed text does, read once and kept as data.
///
/// Two layers:
///  - `card_text`: the text helpers `deck_breakdown.cpp` reads roles with
///    (reminder text stripped, word and stem matching, printed numbers, the
///    draw / Predict / recycle / tutor reading). Shared so a role in a deck
///    breakdown and a feature in a card score cannot drift apart.
///  - `CardEffectProfile`: one structured record per card for value scoring
///    (rules/card_ranker.h): card draw and selection, free plays and cost
///    cheats, cost discounts and ramp, tempo keywords, and interaction.
///
/// Everything is read off the `CardDef` the engine already has (CardDef stays
/// as it is: no card file is touched). A card whose text the reader gets
/// wrong is corrected with a manual override (`applyProfileOverride`), keyed
/// by card name or gallery `def_id` in configs/card_value_weights.json.
///
/// Reading is deterministic: the same CardDef always gives the same profile.

#include "core/card_db.h"

#include <nlohmann/json.hpp>

#include <string>
#include <vector>

namespace riftbound {

namespace card_text {

std::string lowerCopy(std::string s);

/// Reminder text in parentheses is the rules gloss, not an extra instruction.
/// Nested parentheses are removed whole; an unmatched ')' is kept and an
/// unclosed '(' removes the rest of the text.
std::string stripParentheticals(const std::string& s);

/// Ability text and effect text, joined by a newline, reminder text stripped,
/// lower case. Every matcher below reads this form.
std::string printedText(const CardDef& card);

/// Not a letter or digit.
bool boundary(char c);

/// `stem` as a word, or as the start of one ("rune" matches "runes").
bool hasStem(const std::string& text, const char* stem);

/// `word` as a whole word.
bool hasWord(const std::string& text, const char* word);

size_t skipSpace(const std::string& text, size_t i);

/// Digits after `phrase`, skipping a plural suffix and "up to". 0 when none.
int numberAfter(const std::string& text, const char* phrase);

/// The word after `i` (spaces skipped) is `word`.
bool nextWordIs(const std::string& text, size_t i, const char* word);

bool containsPhrase(const std::string& text, const char* phrase);

/// Printed "draw" verbs in `text`. `blind` counts cards taken off the top of
/// the deck unseen ("draw 2", "draw a card"); `from_look` counts "draw it" /
/// "draw one of them" (a card a look already showed). [Quick-Draw] is a
/// keyword, not the verb. With `skip_draw_triggers`, a draw that is the
/// trigger condition ("when you draw your second card", "if you drew") is not
/// counted. deck_breakdown keeps the older reading (false) so its roles and
/// chances do not move.
/// With `skip_draw_triggers` (the profile reading) a draw by someone else is
/// split off: `opponent` ("its controller draws 2", "an opponent draws 1") and
/// `symmetric` ("each player ... draws 4", "a player ... they draw 1");
/// `blind` / `from_look` are then the player's own. Without it every draw is
/// counted in `blind` / `from_look` as before.
struct DrawScan {
    int blind = 0;
    int from_look = 0;
    int opponent = 0;
    int symmetric = 0;
};

enum class DrawSubject { Self, Opponent, Symmetric };
/// Who takes the cards of the "draw" verb starting at `at` in `text`.
DrawSubject drawSubject(const std::string& text, size_t at);
DrawScan scanDraws(const std::string& text, bool skip_draw_triggers);

/// What a printed draw, Predict, recycle, or tutor contributes once it is seen.
struct Selection {
    int dig = 0;             // extra cards counted as seen
    bool finds_any = false;  // searches the deck for a card
    bool is_draw = false;
    bool is_predict = false;
    bool is_recycle = false;
    bool is_tutor = false;
    std::string summary;     // what this card was counted as
};
Selection readSelection(const CardDef& card);

bool dealsDamage(const std::string& text);
bool changesMight(const CardDef& card, const std::string& text);
bool readiesUnit(const std::string& text);
bool duringFight(const CardDef& card, const std::string& text);
bool isCombatTrick(const CardDef& card, const std::string& text);
bool isRamp(const std::string& text);

}  // namespace card_text

/// One card's effects as data. Counts are printed amounts (a card that says
/// "draw 2" has `cards_drawn == 2`); flags are yes / no. Every field can be
/// set by a manual override.
struct CardEffectProfile {
    CardDefId id = kInvalidId;
    std::string name;
    std::string def_id;
    CardType card_type = CardType::Unit;
    int energy_cost = 0;
    int power_cost = 0;
    int might = 0;

    // ── Card draw, dig, tutor, recursion ──────────────────────────────────
    int cards_drawn = 0;          // blind draws ("draw 2")
    int cards_drawn_from_look = 0;// "draw it" / "draw one of them"
    int cards_drawn_opponent = 0; // cards an opponent draws ("its controller draws 2")
    int cards_drawn_symmetric = 0;// cards every player draws ("each player ... draws 4")
    int dig = 0;                  // cards seen beyond those drawn (looks, Predict, recycle), capped at 40
    bool draw = false;            // the player itself draws
    bool repeatable_draw = false; // the draw is on a permanent and is not a one-shot play / death trigger
    bool tutor = false;           // searches or looks through the deck for a card
    bool predict = false;
    bool recycle = false;
    bool recursion = false;       // plays or returns a card from the trash

    // ── Free plays, cost cheats, tokens ───────────────────────────────────
    bool free_play = false;       // plays a card "ignoring its cost" / "without paying"
    bool cheat_from_deck = false; // the free play takes a card off the Main Deck
    bool cheat_from_trash = false;
    bool cheat_from_hand = false;
    int tokens = 0;               // tokens a single resolution makes (0 = none)

    // ── Cost discounts, ramp ──────────────────────────────────────────────
    double cost_discount = 0.0;   // other cards' cost reduced, energy + 1.6 * power
    bool repeatable_discount = false; // a static or every-turn reduction, not "the next card"
    double self_discount = 0.0;   // this card's own cost reduced, same units
    bool ramp = false;            // adds resources, channels runes, or reduces a cost
    int adds_resources = 0;       // printed [Add] symbols

    // ── Tempo and keywords ────────────────────────────────────────────────
    int tempo_keywords = 0;       // Accelerate, Ganking, Deflect, Tank, Assault, Shield, Hidden,
                                  // Ambush, Reaction, Action, Legion, Vision, Hunt, Weaponmaster,
                                  // Repeat, Quick-Draw, Deathknell, Backline, Deploy
    bool enters_ready = false;
    bool readies_unit = false;
    bool changes_might = false;
    bool temporary = false;       // [Temporary]: leaves on its own
    bool additional_cost = false; // a mandatory additional cost to play it

    // ── Interaction ───────────────────────────────────────────────────────
    bool removal = false;         // kills or banishes something not its own
    bool damage = false;
    bool stun = false;
    bool counter = false;
    bool bounce = false;          // returns a unit or gear to a hand
    bool move = false;
    bool recall = false;

    bool overridden = false;      // a manual override was applied
    std::string override_key;     // the name or def_id it was keyed by

    /// Feature names that are set, in a fixed order ("draw", "repeatable_draw",
    /// "free_play", ...). For printing and for tests.
    std::vector<std::string> featureNames() const;
};

/// The profile of `card`, from its printed cost, keywords and text only.
CardEffectProfile extractCardEffectProfile(const CardDef& card);

/// Sets each field `patch` names (same names as the struct; unknown keys are
/// ignored, and a key whose value has the wrong type is ignored). Marks the
/// profile overridden by `key`.
void applyProfileOverride(CardEffectProfile& profile, const nlohmann::json& patch,
                          const std::string& key);

/// The profile as JSON, every field.
nlohmann::json profileToJson(const CardEffectProfile& profile);

}  // namespace riftbound
