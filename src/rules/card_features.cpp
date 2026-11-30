/// @file card_features.cpp
/// Printed-text helpers shared with deck_breakdown.cpp, and the structured
/// effect profile the card ranker scores. See card_features.h.

#include "rules/card_features.h"

#include <algorithm>
#include <cctype>
#include <utility>

namespace riftbound {
namespace card_text {

std::string lowerCopy(std::string s) {
    for (char& c : s)
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

/// Reminder text in parentheses is the rules gloss, not an extra instruction.
std::string stripParentheticals(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    int depth = 0;
    for (char c : s) {
        if (c == '(') { ++depth; continue; }
        if (c == ')' && depth > 0) { --depth; continue; }
        if (depth == 0) out.push_back(c);
    }
    return out;
}

std::string printedText(const CardDef& card) {
    std::string raw = card.ability_text;
    if (!card.effect_text.empty()) {
        if (!raw.empty()) raw.push_back('\n');
        raw += card.effect_text;
    }
    return lowerCopy(stripParentheticals(raw));
}

bool boundary(char c) {
    return std::isalnum(static_cast<unsigned char>(c)) == 0;
}

/// `stem` as a word, or as the start of one ("rune" matches "runes").
bool hasStem(const std::string& text, const char* stem) {
    const size_t n = std::char_traits<char>::length(stem);
    for (size_t i = 0; i + n <= text.size(); ++i) {
        if (text.compare(i, n, stem) != 0) continue;
        if (i > 0 && !boundary(text[i - 1])) continue;
        return true;
    }
    return false;
}

bool hasWord(const std::string& text, const char* word) {
    const size_t n = std::char_traits<char>::length(word);
    for (size_t i = 0; i + n <= text.size(); ++i) {
        if (text.compare(i, n, word) != 0) continue;
        if (i > 0 && !boundary(text[i - 1])) continue;
        if (i + n < text.size() && !boundary(text[i + n])) continue;
        return true;
    }
    return false;
}

size_t skipSpace(const std::string& text, size_t i) {
    while (i < text.size() && std::isspace(static_cast<unsigned char>(text[i]))) ++i;
    return i;
}

/// Digits after `phrase`, skipping a plural suffix and "up to". 0 when none.
int numberAfter(const std::string& text, const char* phrase) {
    const size_t n = std::char_traits<char>::length(phrase);
    int best = 0;
    for (size_t i = 0; i + n <= text.size(); ++i) {
        if (text.compare(i, n, phrase) != 0) continue;
        if (i > 0 && !boundary(text[i - 1])) continue;
        size_t j = i + n;
        while (j < text.size() && std::isalpha(static_cast<unsigned char>(text[j]))) ++j;
        j = skipSpace(text, j);
        if (j + 5 <= text.size() && text.compare(j, 5, "up to") == 0 &&
            (j + 5 == text.size() || boundary(text[j + 5]))) {
            j = skipSpace(text, j + 5);
        }
        if (j >= text.size() || !std::isdigit(static_cast<unsigned char>(text[j]))) continue;
        int value = 0;
        while (j < text.size() && std::isdigit(static_cast<unsigned char>(text[j]))) {
            value = value * 10 + (text[j] - '0');
            ++j;
        }
        if (value > best) best = value;
    }
    return best;
}

bool nextWordIs(const std::string& text, size_t i, const char* word) {
    i = skipSpace(text, i);
    const size_t n = std::char_traits<char>::length(word);
    if (i + n > text.size() || text.compare(i, n, word) != 0) return false;
    return i + n == text.size() || boundary(text[i + n]);
}

bool containsPhrase(const std::string& text, const char* phrase) {
    return text.find(phrase) != std::string::npos;
}


/// The draw at `at` is the condition of a trigger ("when you draw your second
/// card", "whenever an opponent draws", "if you draw"): the clause it sits in
/// starts with when / whenever / if / after / each time and names who draws
/// right before the verb.
static bool drawIsTrigger(const std::string& text, size_t at) {
    size_t clause = at;
    while (clause > 0) {
        const char c = text[clause - 1];
        if (c == ',' || c == '.' || c == '\n' || c == ':' || c == ';') break;
        --clause;
    }
    const std::string before = text.substr(clause, at - clause);
    auto endsWith = [&](const char* suffix) {
        const size_t n = std::char_traits<char>::length(suffix);
        return before.size() >= n && before.compare(before.size() - n, n, suffix) == 0;
    };
    const bool subject = endsWith("you ") || endsWith("opponent ") || endsWith("player ") ||
                         endsWith("they ") || endsWith("each player ") || endsWith("opponents ");
    if (!subject) return false;
    return hasWord(before, "when") || hasWord(before, "whenever") || hasWord(before, "if") ||
           hasWord(before, "after") || hasWord(before, "time");
}

/// Who takes the cards of the draw verb at `at`. The words of its clause right
/// before the verb name the drawer ("its controller draws 2", "they draw 1");
/// a clause that only continues the sentence ("..., then draws 4") takes the
/// sentence's subject ("Each player discards their hand, then draws 4"). An
/// imperative ("draw 1", "When an opponent plays a spell, draw 1") is you.
DrawSubject drawSubject(const std::string& text, size_t at) {
    auto clauseStart = [&](size_t from) {
        while (from > 0) {
            const char c = text[from - 1];
            if (c == ',' || c == '.' || c == '\n' || c == ':' || c == ';') break;
            --from;
        }
        return from;
    };
    auto sentenceStart = [&](size_t from) {
        while (from > 0 && text[from - 1] != '.' && text[from - 1] != '\n') --from;
        return from;
    };
    auto trimmed = [](std::string s) {
        const size_t a = s.find_first_not_of(" \t");
        const size_t b = s.find_last_not_of(" \t");
        return a == std::string::npos ? std::string{} : s.substr(a, b - a + 1);
    };
    const size_t c = clauseStart(at);
    std::string clause = trimmed(text.substr(c, at - c));
    bool continuation = false;
    for (const char* lead : {"then", "and", "and then", "also"}) {
        if (clause == lead) {
            clause.clear();
            continuation = true;
        }
    }
    const size_t s0 = sentenceStart(at);
    const std::string sentence = text.substr(s0, at - s0);
    std::string subject = clause;
    if (clause.empty()) {
        if (!continuation) return DrawSubject::Self;
        const size_t first_end = sentence.find_first_of(",;:");
        subject = sentence.substr(0, first_end);
    }
    auto has = [&](const std::string& hay, const char* needle) {
        return hay.find(needle) != std::string::npos;
    };
    auto symmetric = [&](const std::string& hay) {
        return has(hay, "each player") || has(hay, "all players") || has(hay, "a player") ||
               has(hay, "every player") || has(hay, "players ");
    };
    auto opponent = [&](const std::string& hay) {
        return has(hay, "opponent") || has(hay, "its controller") ||
               has(hay, "their controller") || has(hay, "its owner") ||
               has(hay, "their owner") || has(hay, "that player");
    };
    if (symmetric(subject)) return DrawSubject::Symmetric;
    if (opponent(subject)) return DrawSubject::Opponent;
    // "they draw 1": whoever the sentence named.
    if (hasWord(subject, "they") || hasWord(subject, "each") || hasWord(subject, "them")) {
        if (symmetric(sentence)) return DrawSubject::Symmetric;
        if (opponent(sentence)) return DrawSubject::Opponent;
    }
    return DrawSubject::Self;
}

DrawScan scanDraws(const std::string& text, bool skip_draw_triggers) {
    DrawScan out;
    for (size_t i = 0; i + 4 <= text.size(); ++i) {
        if (text.compare(i, 4, "draw") != 0) continue;
        if (i > 0 && !boundary(text[i - 1])) continue;
        // [Quick-Draw] is a keyword. The hyphen is a boundary, so the four
        // letters are not the verb that takes a card.
        if (i >= 6 && text.compare(i - 6, 6, "quick-") == 0) continue;
        // "draws" is the same verb. "drawer" is not.
        size_t end = i + 4;
        if (end < text.size() && text[end] == 's') ++end;
        if (end < text.size() && !boundary(text[end])) continue;
        if (skip_draw_triggers && drawIsTrigger(text, i)) continue;
        const size_t after = end;
        int blind = 0;
        int look = 0;
        size_t digits = skipSpace(text, after);
        if (digits + 5 <= text.size() && text.compare(digits, 5, "up to") == 0 &&
            (digits + 5 == text.size() || boundary(text[digits + 5])))
            digits = skipSpace(text, digits + 5);
        if (digits < text.size() && std::isdigit(static_cast<unsigned char>(text[digits]))) {
            int value = 0;
            while (digits < text.size() && std::isdigit(static_cast<unsigned char>(text[digits]))) {
                value = value * 10 + (text[digits] - '0');
                ++digits;
            }
            blind = std::max(value, 1);
        } else if (nextWordIs(text, after, "it") || nextWordIs(text, after, "any") ||
                   nextWordIs(text, after, "them") || nextWordIs(text, after, "those")) {
            look = 1;
        } else if (nextWordIs(text, after, "a") || nextWordIs(text, after, "an") ||
                   nextWordIs(text, after, "one")) {
            // "draw a card" / "draw one" is one card. "draw one of them" takes from a look.
            size_t word = skipSpace(text, after);
            while (word < text.size() && !boundary(text[word])) ++word;
            if (nextWordIs(text, word, "of")) look = 1;
            else blind = 1;
        } else {
            blind = 1;
        }
        // deck_breakdown's reading (no skip) counts every draw as the
        // player's own; the profile reading splits off other drawers.
        const DrawSubject who = skip_draw_triggers ? drawSubject(text, i) : DrawSubject::Self;
        if (who == DrawSubject::Opponent) {
            out.opponent += blind + look;
        } else if (who == DrawSubject::Symmetric) {
            out.symmetric += blind + look;
        } else {
            out.blind += blind;
            out.from_look += look;
        }
    }
    return out;
}

static int capDig(int n) { return std::min(n, 40); }

Selection readSelection(const CardDef& card) {
    const std::string text = printedText(card);
    Selection s;

    int look = numberAfter(text, "look at the top");
    look = std::max(look, numberAfter(text, "reveal the top"));
    if (look == 0 && (containsPhrase(text, "look at the top card") ||
                      containsPhrase(text, "reveal the top card")))
        look = 1;
    if (containsPhrase(text, "top") && numberAfter(text, "the top") > look)
        look = numberAfter(text, "the top");

    int predict = 0;
    if (hasWord(text, "predict")) {
        predict = numberAfter(text, "predict");
        if (predict == 0) predict = 1;
        s.is_predict = true;
    }

    const DrawScan draws = scanDraws(text, /*skip_draw_triggers=*/false);
    const int blind_draw = draws.blind;
    const int from_look = draws.from_look;

    if (hasStem(text, "search") && hasStem(text, "deck")) {
        s.finds_any = true;
        s.is_tutor = true;
    }
    // "Reveal cards from the top ... until you reveal a unit" has no printed
    // count. It still looks at the deck, so it counts as one extra card.
    bool through_the_top = false;
    if (look == 0 && (containsPhrase(text, "from the top") || containsPhrase(text, "until you reveal"))) {
        look = 1;
        through_the_top = true;
        s.is_tutor = true;
    }
    if (look > 0) s.is_tutor = true;

    int recycle_n = 0;
    bool recycle_from_trash = false;
    if (hasStem(text, "recycle")) {
        s.is_recycle = true;
        const bool already_seen = containsPhrase(text, "recycle the rest") ||
                                  containsPhrase(text, "recycle them") ||
                                  containsPhrase(text, "then recycle");
        // "Recycle N from trashes" puts cards back. Those cards are not in
        // the main deck, so they are not an extra look at the pile.
        recycle_from_trash = containsPhrase(text, "trash");
        if (!already_seen && !recycle_from_trash) {
            recycle_n = numberAfter(text, "recycle");
            if (recycle_n == 0) recycle_n = 1;
        }
    }

    if (card.keywords.has(Keyword::Vision)) {
        s.is_recycle = true;
        s.is_tutor = true;
        if (look < 1) look = 1;
    }

    int dig = 0;
    if (look > 0) dig += look;
    if (predict > 0) dig += predict;
    dig += blind_draw;
    // "Draw it" takes one of the cards the look already counted.
    if (look == 0 && predict == 0) dig += from_look;
    if (look == 0 && predict == 0) dig += recycle_n;
    // A recycle from the deck that was not already part of a counted look
    // still changes the pile. A trash is a different zone.
    if (s.is_recycle && dig == 0 && !s.finds_any && !recycle_from_trash)
        dig += recycle_n > 0 ? recycle_n : 1;

    s.dig = capDig(dig);
    s.is_draw = blind_draw + from_look > 0;
    if (s.finds_any) s.is_tutor = true;

    std::vector<std::string> parts;
    if (blind_draw > 0) parts.push_back("draws " + std::to_string(blind_draw));
    if (from_look > 0 && look == 0 && predict == 0)
        parts.push_back("draws " + std::to_string(from_look) + " of the cards it sees");
    if (s.is_predict) parts.push_back("Predict " + std::to_string(predict));
    if (through_the_top) parts.push_back("looks through the top of the deck");
    else if (look > 0) parts.push_back("looks at " + std::to_string(look));
    if (s.finds_any) parts.push_back("searches the deck");
    if (s.is_recycle && recycle_n > 0) parts.push_back("recycles " + std::to_string(recycle_n));
    else if (s.is_recycle) parts.push_back("recycles");
    if (card.keywords.has(Keyword::Vision) && look <= 1 && predict == 0 && blind_draw == 0)
        parts.push_back("Vision");
    if (!parts.empty()) {
        std::string joined;
        for (size_t i = 0; i < parts.size(); ++i) {
            if (i) joined += ", ";
            joined += parts[i];
        }
        if (s.finds_any)
            joined += "; counted as finding one card still in the pile";
        else if (s.dig > 0)
            joined += "; counted as " + std::to_string(s.dig) + " extra card" + (s.dig == 1 ? "" : "s");
        s.summary = joined;
    }
    return s;
}

static bool negatedDeal(const std::string& text, size_t at) {
    const size_t begin = at > 12 ? at - 12 : 0;
    const std::string before = text.substr(begin, at - begin);
    return before.find("n't") != std::string::npos || before.find(" not ") != std::string::npos ||
           before.rfind("not", 0) == 0;
}

bool dealsDamage(const std::string& text) {
    const char* word = "deal";
    for (size_t i = 0; i + 4 <= text.size(); ++i) {
        if (text.compare(i, 4, word) != 0) continue;
        if (i > 0 && !boundary(text[i - 1])) continue;
        // "deals" is the same verb. "dealer" is not.
        size_t j = i + 4;
        if (j < text.size() && text[j] == 's') ++j;
        if (j < text.size() && !boundary(text[j])) continue;
        if (negatedDeal(text, i)) continue;
        return true;
    }
    return false;
}

/// [Shield 2] / [Assault] / [Disarm] stay after the parenthetical "+N [M]"
/// reminder is stripped. That reminder is not the only place the keyword lives.
static bool printedFightMight(const std::string& text) {
    return containsPhrase(text, "[shield") || containsPhrase(text, "[assault") ||
           containsPhrase(text, "[disarm");
}

bool changesMight(const CardDef& card, const std::string& text) {
    if (card.keywords.has(Keyword::Assault) || card.keywords.has(Keyword::Shield) ||
        card.keywords.has(Keyword::Disarm) || printedFightMight(text))
        return true;
    if (card.might_bonus != 0) return true;
    if (hasWord(text, "buff")) return true;
    // "+2 [M]" / "-4 [m]". A token's size ("1 [M] Recruit") is not a change.
    for (size_t i = 0; i + 3 < text.size(); ++i) {
        if (text[i] != '+' && text[i] != '-') continue;
        size_t j = i + 1;
        while (j < text.size() && std::isspace(static_cast<unsigned char>(text[j]))) ++j;
        if (j >= text.size() || !std::isdigit(static_cast<unsigned char>(text[j]))) continue;
        while (j < text.size() && std::isdigit(static_cast<unsigned char>(text[j]))) ++j;
        while (j < text.size() && std::isspace(static_cast<unsigned char>(text[j]))) ++j;
        if (j + 2 < text.size() && text[j] == '[' && text[j + 1] == 'm' && text[j + 2] == ']')
            return true;
    }
    return false;
}

bool readiesUnit(const std::string& text) {
    const char* word = "ready";
    for (size_t i = 0; i + 5 <= text.size(); ++i) {
        if (text.compare(i, 5, word) != 0) continue;
        if (i > 0 && !boundary(text[i - 1])) continue;
        if (i + 5 < text.size() && !boundary(text[i + 5])) continue;
        const std::string after = text.substr(i + 5, 48);
        const bool unit = containsPhrase(after, "unit") || containsPhrase(after, " me") ||
                          after.compare(0, 3, " me") == 0 || containsPhrase(after, "another") ||
                          containsPhrase(after, " it") || containsPhrase(after, "them") ||
                          containsPhrase(after, "friendly");
        const bool only_runes = containsPhrase(after, "rune") && !containsPhrase(after, "unit") &&
                                !containsPhrase(after, "another") && !containsPhrase(after, " me");
        if (unit && !only_runes) return true;
    }
    return false;
}

bool duringFight(const CardDef& card, const std::string& text) {
    if (card.keywords.has(Keyword::Action) || card.keywords.has(Keyword::Reaction) ||
        card.keywords.has(Keyword::Assault) || card.keywords.has(Keyword::Shield) ||
        card.keywords.has(Keyword::Disarm) || printedFightMight(text))
        return true;
    return hasStem(text, "attack") || hasStem(text, "defend") || hasStem(text, "combat") ||
           hasStem(text, "showdown") || hasStem(text, "conquer");
}

bool isCombatTrick(const CardDef& card, const std::string& text) {
    const bool spell_or_ability = card.card_type == CardType::Spell || !card.ability_text.empty() ||
                                  !card.effect_text.empty() || card.keywords.has(Keyword::Assault) ||
                                  card.keywords.has(Keyword::Shield) || card.keywords.has(Keyword::Disarm);
    if (!spell_or_ability || !duringFight(card, text)) return false;
    return changesMight(card, text) || dealsDamage(text) || readiesUnit(text);
}

bool isRamp(const std::string& text) {
    // [Add] is the printed energy or power symbol. The words "add resources"
    // live in the reminder, which is already stripped, so the brackets are
    // what the card still says.
    if (containsPhrase(text, "[add]")) return true;
    const bool cost = hasWord(text, "cost") || hasWord(text, "costs");
    if (cost && hasWord(text, "less")) return true;
    if (cost && containsPhrase(text, "reduc")) return true;
    if (cost && containsPhrase(text, "ignoring")) return true;
    if (containsPhrase(text, "without paying")) return true;
    if (hasWord(text, "channel") && hasStem(text, "rune")) return true;
    const bool adds = hasWord(text, "add") || hasWord(text, "adds") || hasWord(text, "gain") ||
                      hasWord(text, "gains") || hasWord(text, "extra");
    if (adds && hasWord(text, "energy")) return true;
    if (adds && hasWord(text, "power") && !containsPhrase(text, "power cost")) return true;
    if ((hasWord(text, "add") || hasWord(text, "adds") || containsPhrase(text, "additional rune") ||
         containsPhrase(text, "play a rune")) &&
        hasStem(text, "rune") && !hasWord(text, "channel"))
        return true;
    return false;
}


}  // namespace card_text

// ═══════════════════════════════════════════════════════════════════════════════
// CardEffectProfile
// ═══════════════════════════════════════════════════════════════════════════════

namespace {

using namespace card_text;

std::vector<std::string> splitLines(const std::string& text) {
    std::vector<std::string> lines;
    std::string cur;
    for (char c : text) {
        if (c == '\n') {
            if (!cur.empty()) lines.push_back(cur);
            cur.clear();
        } else {
            cur.push_back(c);
        }
    }
    if (!cur.empty()) lines.push_back(cur);
    return lines;
}

/// A draw on this line happens once: a spell, or a play / death trigger.
bool oneShotLine(const CardDef& card, const std::string& line) {
    if (card.card_type == CardType::Spell) return true;
    return containsPhrase(line, "when you play me") || containsPhrase(line, "when you play this") ||
           containsPhrase(line, "when this is played") || containsPhrase(line, "[deathknell]") ||
           containsPhrase(line, "when i die") || containsPhrase(line, "when this dies") ||
           containsPhrase(line, "as you play me") ||
           // A self-sacrifice cost ("Kill this, [1], [E]: ... draw 1") can be paid once.
           containsPhrase(line, "kill this") || containsPhrase(line, "kill me") ||
           containsPhrase(line, "banish this") || containsPhrase(line, "banish me") ||
           containsPhrase(line, "recycle this") || containsPhrase(line, "recycle me");
}

/// The cost printed in brackets from the first '[' at or after `from`, within
/// a few characters: "[2]" is 2 energy, "[a]" / a domain letter is 1 power.
/// Returns energy + power_weight * power; 0 when no bracket follows.
double bracketCost(const std::string& line, size_t from, double power_weight,
                   size_t* end_out = nullptr) {
    size_t i = line.find('[', from);
    if (i == std::string::npos || i > from + 24) return 0.0;
    int energy = 0;
    int power = 0;
    while (i < line.size() && line[i] == '[') {
        const size_t close = line.find(']', i);
        if (close == std::string::npos) break;
        const std::string inner = line.substr(i + 1, close - i - 1);
        if (!inner.empty() && std::all_of(inner.begin(), inner.end(),
                                          [](unsigned char ch) { return std::isdigit(ch) != 0; })) {
            energy += std::stoi(inner);
        } else if (inner.size() == 1 && std::string("argbopyc").find(inner[0]) != std::string::npos) {
            power += 1;
        } else {
            break;
        }
        i = close + 1;
    }
    if (end_out) *end_out = i;
    return static_cast<double>(energy) + power_weight * static_cast<double>(power);
}

int countWord(const std::string& word) {
    if (word == "a" || word == "an" || word == "one") return 1;
    if (word == "two") return 2;
    if (word == "three") return 3;
    if (word == "four") return 4;
    if (word == "five") return 5;
    if (!word.empty() && std::all_of(word.begin(), word.end(),
                                     [](unsigned char ch) { return std::isdigit(ch) != 0; }))
        return std::stoi(word);
    return 0;
}

/// Tokens one resolution of `line` makes: the count after "play" ("play
/// three 1 [M] Recruit unit tokens" is 3).
int tokensOnLine(const std::string& line) {
    if (!hasWord(line, "token") && !hasWord(line, "tokens")) return 0;
    int best = 0;
    for (size_t i = 0; i + 4 <= line.size(); ++i) {
        if (line.compare(i, 4, "play") != 0) continue;
        if (i > 0 && !boundary(line[i - 1])) continue;
        size_t j = i + 4;
        if (j < line.size() && line[j] == 's') ++j;
        if (j < line.size() && !boundary(line[j])) continue;
        // The token must be named before the sentence ends.
        const size_t stop = line.find('.', j);
        const std::string clause = line.substr(j, stop == std::string::npos ? std::string::npos : stop - j);
        if (!hasWord(clause, "token") && !hasWord(clause, "tokens")) continue;
        j = skipSpace(line, j);
        size_t k = j;
        while (k < line.size() && !boundary(line[k])) ++k;
        const int n = countWord(line.substr(j, k - j));
        best = std::max(best, n > 0 ? n : 1);
    }
    return best > 0 ? best : 1;
}

/// A kill or banish aimed at the card itself or a friendly object is a cost
/// or a sacrifice, not removal.
bool removesSomethingElse(const std::string& text) {
    for (const char* verb : {"kill", "banish"}) {
        const size_t n = std::char_traits<char>::length(verb);
        for (size_t i = 0; i + n <= text.size(); ++i) {
            if (text.compare(i, n, verb) != 0) continue;
            if (i > 0 && !boundary(text[i - 1])) continue;
            size_t j = i + n;
            while (j < text.size() && std::isalpha(static_cast<unsigned char>(text[j]))) ++j;
            const std::string verb_word = text.substr(i, j - i);
            if (verb_word != "kill" && verb_word != "kills" && verb_word != "banish" &&
                verb_word != "banishes")
                continue;
            const std::string after = text.substr(j, 24);
            if (containsPhrase(after, "friendly") || nextWordIs(text, j, "me") ||
                nextWordIs(text, j, "this") || nextWordIs(text, j, "itself") ||
                nextWordIs(text, j, "your") ||
                (verb_word.rfind("banish", 0) == 0 && nextWordIs(text, j, "it")))
                continue;
            // "When you kill ..." is a trigger condition.
            const size_t start = i >= 9 ? i - 9 : 0;
            const std::string before = text.substr(start, i - start);
            if (containsPhrase(before, "when you") || containsPhrase(before, "if you")) continue;
            return true;
        }
    }
    return false;
}

/// A card played or returned to hand from a trash. "Recycle a unit from your
/// trash" (a cost, or a refill of the deck) is not recursion.
bool recursionOnLine(const std::string& line) {
    for (const char* from : {"from your trash", "from a trash", "from trashes"}) {
        for (size_t at = line.find(from); at != std::string::npos; at = line.find(from, at + 1)) {
            size_t begin = at;
            while (begin > 0 && line[begin - 1] != ',' && line[begin - 1] != '.' &&
                   line[begin - 1] != ':' && line[begin - 1] != '\n')
                --begin;
            size_t end = line.find_first_of(",.:", at);
            if (end == std::string::npos) end = line.size();
            const std::string clause = line.substr(begin, end - begin);
            if (hasStem(clause, "recycle")) continue;
            if (hasWord(clause, "play") || hasStem(clause, "return") || containsPhrase(clause, "hand"))
                return true;
        }
    }
    return false;
}

constexpr double kPowerWeight = 1.6;  // matches C_eff's power coefficient

}  // namespace

CardEffectProfile extractCardEffectProfile(const CardDef& card) {
    CardEffectProfile p;
    p.id = card.id;
    p.name = card.name;
    p.def_id = card.def_id;
    p.card_type = card.card_type;
    p.energy_cost = card.energy_cost;
    p.power_cost = card.power_cost;
    p.might = card.might;

    const std::string text = printedText(card);
    const std::vector<std::string> lines = splitLines(text);

    // Draw, dig, tutor, recursion.
    const DrawScan legacy = scanDraws(text, /*skip_draw_triggers=*/false);
    const Selection sel = readSelection(card);
    // "If you do, draw 2. Otherwise, draw 1." is one draw of 2, not 3: on a
    // line with "otherwise" or "instead" the sentences are alternatives.
    for (const std::string& line : lines) {
        if (!containsPhrase(line, "otherwise") && !hasWord(line, "instead")) {
            const DrawScan here = scanDraws(line, true);
            p.cards_drawn += here.blind;
            p.cards_drawn_from_look += here.from_look;
            p.cards_drawn_opponent += here.opponent;
            p.cards_drawn_symmetric += here.symmetric;
            continue;
        }
        int best_blind = 0, best_look = 0, best_opp = 0, best_sym = 0;
        size_t begin = 0;
        while (begin < line.size()) {
            size_t stop = line.find('.', begin);
            if (stop == std::string::npos) stop = line.size();
            const DrawScan here = scanDraws(line.substr(begin, stop - begin), true);
            best_blind = std::max(best_blind, here.blind);
            best_look = std::max(best_look, here.from_look);
            best_opp = std::max(best_opp, here.opponent);
            best_sym = std::max(best_sym, here.symmetric);
            begin = stop + 1;
        }
        p.cards_drawn += best_blind;
        p.cards_drawn_from_look += best_look;
        p.cards_drawn_opponent += best_opp;
        p.cards_drawn_symmetric += best_sym;
    }
    p.draw = p.cards_drawn + p.cards_drawn_from_look > 0;
    // readSelection's dig counts every printed draw as a card seen. The
    // profile keeps only the cards seen beyond the ones drawn (a look, Predict,
    // a recycle), so a "Draw 4" is not paid for twice.
    p.dig = std::max(0, sel.dig - legacy.blind - legacy.from_look);
    p.tutor = sel.is_tutor;
    p.predict = sel.is_predict;
    p.recycle = sel.is_recycle;
    for (const std::string& line : lines) {
        const DrawScan here = scanDraws(line, true);
        if (here.blind + here.from_look > 0 && !oneShotLine(card, line)) p.repeatable_draw = true;
        if (recursionOnLine(line)) p.recursion = true;
    }

    // Free plays, cheats, tokens.
    for (const std::string& line : lines) {
        const bool free = containsPhrase(line, "ignoring its cost") ||
                          containsPhrase(line, "ignoring its energy cost") ||
                          containsPhrase(line, "ignoring their cost") ||
                          containsPhrase(line, "ignoring the cost") ||
                          containsPhrase(line, "without paying") || containsPhrase(line, "for free");
        if (free) {
            p.free_play = true;
            if (containsPhrase(line, "main deck") || containsPhrase(line, "the top"))
                p.cheat_from_deck = true;
            if (containsPhrase(line, "trash")) p.cheat_from_trash = true;
            if (containsPhrase(line, "from hand") || containsPhrase(line, "from your hand"))
                p.cheat_from_hand = true;
        }
        p.tokens = std::max(p.tokens, tokensOnLine(line));
    }

    // Cost discounts and ramp. "costs [2] less" / "reduce ... by [2]"; a cost
    // limit ("Energy cost [4] or less", "no more than [3]") is not a discount.
    // Self-discounts on different lines are alternatives ([Level 6] "[2]
    // less", [Level 11] "[4] less instead"), so the largest counts.
    std::vector<bool> self_discount_line(lines.size(), false);
    for (size_t li = 0; li < lines.size(); ++li) {
        const std::string& line = lines[li];
        if (containsPhrase(line, "this ability")) continue;  // an ability's own cost
        double amount = 0.0;
        for (size_t c = line.find("cost"); c != std::string::npos; c = line.find("cost", c + 4)) {
            size_t after = c + 4;
            if (after < line.size() && line[after] == 's') ++after;
            size_t end = after;
            const double v = bracketCost(line, after, kPowerWeight, &end);
            if (v > 0.0 && line.find('[', after) <= after + 2 && nextWordIs(line, end, "less")) {
                amount += v;
            }
        }
        for (size_t r = line.find("reduce"); r != std::string::npos; r = line.find("reduce", r + 6)) {
            const size_t by = line.find(" by ", r);
            if (by == std::string::npos || by > r + 40) continue;
            if (!hasStem(line.substr(r > 30 ? r - 30 : 0, by - (r > 30 ? r - 30 : 0)), "cost"))
                continue;
            amount += bracketCost(line, by, kPowerWeight);
        }
        if (amount <= 0.0) continue;
        const bool self = containsPhrase(line, "i cost") || containsPhrase(line, "my cost") ||
                          containsPhrase(line, "this costs") || containsPhrase(line, "this spell costs") ||
                          containsPhrase(line, "this card costs");
        if (self) {
            self_discount_line[li] = true;
            // A discount that only applies if a particular kind of card is
            // chosen (Undying Loyalty: "if you choose a Bird, Cat, Dog, or
            // Poro") is too narrow to treat as a reliable self-discount.
            // Board-state conditions ("if you control", "if an opponent")
            // still count, and self_discount_realization haircuts them.
            if (!containsPhrase(line, "if you choose a"))
                p.self_discount = std::max(p.self_discount, amount);
        } else {
            p.cost_discount += amount;
            if (!containsPhrase(line, "next")) p.repeatable_discount = true;
        }
    }
    // A card that only makes itself cheaper is not ramp: its discount is in
    // self_discount (and C_eff). Read ramp from the other lines.
    {
        std::string rest;
        for (size_t li = 0; li < lines.size(); ++li) {
            if (self_discount_line[li]) continue;
            if (!rest.empty()) rest.push_back('\n');
            rest += lines[li];
        }
        p.ramp = isRamp(rest);
    }
    for (size_t at = text.find("[add]"); at != std::string::npos; at = text.find("[add]", at + 1))
        ++p.adds_resources;

    // Tempo and keywords.
    for (Keyword k : {Keyword::Accelerate, Keyword::Ganking, Keyword::Deflect, Keyword::Tank,
                      Keyword::Assault, Keyword::Shield, Keyword::Hidden, Keyword::Ambush,
                      Keyword::Reaction, Keyword::Action, Keyword::Legion, Keyword::Vision,
                      Keyword::Hunt, Keyword::Weaponmaster, Keyword::Repeat, Keyword::QuickDraw,
                      Keyword::Deathknell, Keyword::Backline, Keyword::Deploy}) {
        if (card.keywords.has(k)) ++p.tempo_keywords;
    }
    p.enters_ready = containsPhrase(text, "enter ready") || containsPhrase(text, "enters ready");
    p.readies_unit = readiesUnit(text);
    p.changes_might = changesMight(card, text);
    p.temporary = card.keywords.has(Keyword::Temporary);
    for (const std::string& line : lines) {
        if (containsPhrase(line, "as an additional cost") && !hasWord(line, "may"))
            p.additional_cost = true;
    }

    // Interaction.
    p.removal = removesSomethingElse(text);
    p.damage = dealsDamage(text);
    p.stun = hasStem(text, "stun");
    p.counter = hasWord(text, "counter");
    p.bounce = hasStem(text, "return") && (containsPhrase(text, "owner's hand") ||
                                           containsPhrase(text, "owners' hands"));
    p.move = hasWord(text, "move") || hasWord(text, "moves");
    p.recall = hasStem(text, "recall");
    return p;
}

// One table of fields, so override, JSON and feature names cannot disagree.
#define RIFTBOUND_PROFILE_INT_FIELDS(X) \
    X(cards_drawn) X(cards_drawn_from_look) X(cards_drawn_opponent) \
    X(cards_drawn_symmetric) X(dig) X(tokens) X(adds_resources) X(tempo_keywords)
#define RIFTBOUND_PROFILE_DOUBLE_FIELDS(X) X(cost_discount) X(self_discount)
#define RIFTBOUND_PROFILE_BOOL_FIELDS(X)                                                        \
    X(draw) X(repeatable_draw) X(tutor) X(predict) X(recycle) X(recursion) X(free_play)        \
    X(cheat_from_deck) X(cheat_from_trash) X(cheat_from_hand) X(repeatable_discount) X(ramp)   \
    X(enters_ready) X(readies_unit) X(changes_might) X(temporary) X(additional_cost)           \
    X(removal) X(damage) X(stun) X(counter) X(bounce) X(move) X(recall)

std::vector<std::string> CardEffectProfile::featureNames() const {
    std::vector<std::string> out;
#define X(f) if (f) out.push_back(#f);
    RIFTBOUND_PROFILE_BOOL_FIELDS(X)
#undef X
#define X(f) if (f > 0) out.push_back(#f);
    RIFTBOUND_PROFILE_INT_FIELDS(X)
    RIFTBOUND_PROFILE_DOUBLE_FIELDS(X)
#undef X
    return out;
}

void applyProfileOverride(CardEffectProfile& profile, const nlohmann::json& patch,
                          const std::string& key) {
    if (!patch.is_object()) return;
#define X(f) \
    if (auto it = patch.find(#f); it != patch.end() && it->is_number_integer()) profile.f = it->get<int>();
    RIFTBOUND_PROFILE_INT_FIELDS(X)
#undef X
#define X(f) \
    if (auto it = patch.find(#f); it != patch.end() && it->is_number()) profile.f = it->get<double>();
    RIFTBOUND_PROFILE_DOUBLE_FIELDS(X)
#undef X
#define X(f) \
    if (auto it = patch.find(#f); it != patch.end() && it->is_boolean()) profile.f = it->get<bool>();
    RIFTBOUND_PROFILE_BOOL_FIELDS(X)
#undef X
    profile.overridden = true;
    profile.override_key = key;
}

nlohmann::json profileToJson(const CardEffectProfile& p) {
    nlohmann::json j;
    j["id"] = p.id.raw();
    j["name"] = p.name;
    j["def_id"] = p.def_id;
    j["card_type"] = toString(p.card_type);
    j["energy_cost"] = p.energy_cost;
    j["power_cost"] = p.power_cost;
    j["might"] = p.might;
#define X(f) j[#f] = p.f;
    RIFTBOUND_PROFILE_INT_FIELDS(X)
    RIFTBOUND_PROFILE_DOUBLE_FIELDS(X)
    RIFTBOUND_PROFILE_BOOL_FIELDS(X)
#undef X
    j["overridden"] = p.overridden;
    if (p.overridden) j["override_key"] = p.override_key;
    return j;
}

#undef RIFTBOUND_PROFILE_INT_FIELDS
#undef RIFTBOUND_PROFILE_DOUBLE_FIELDS
#undef RIFTBOUND_PROFILE_BOOL_FIELDS

}  // namespace riftbound
