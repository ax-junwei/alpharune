/// @file card_ranker.cpp
/// Card value efficiency and sleeper scores. See card_ranker.h.

#include "rules/card_ranker.h"

#include "rules/deck_model.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <set>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace riftbound {
namespace {

std::string lower(std::string s) { return card_text::lowerCopy(std::move(s)); }

/// Every double weight with its place in the JSON file. One table, so the
/// reader, the writer and the shipped file cannot disagree.
struct DoubleField {
    const char* section;
    const char* key;
    double CardValueWeights::* member;
};

const std::vector<DoubleField>& doubleFields() {
    static const std::vector<DoubleField> fields = {
        {"effective_cost", "energy", &CardValueWeights::energy_coeff},
        {"effective_cost", "power", &CardValueWeights::power_coeff},
        {"effective_cost", "min", &CardValueWeights::min_cost},
        {"effective_cost", "tempo_penalty_additional_cost", &CardValueWeights::tempo_penalty_additional_cost},
        {"effective_cost", "tempo_penalty_temporary", &CardValueWeights::tempo_penalty_temporary},
        {"effective_cost", "self_discount_realization", &CardValueWeights::self_discount_realization},

        {"card_draw", "weight", &CardValueWeights::w_draw},
        {"card_draw", "repeatable_multiplier", &CardValueWeights::repeatable_draw_multiplier},
        {"card_draw", "per_card", &CardValueWeights::draw_per_card},
        {"card_draw", "from_look", &CardValueWeights::draw_from_look},
        {"card_draw", "dig_per_card", &CardValueWeights::dig_per_card},
        {"card_draw", "tutor", &CardValueWeights::tutor},
        {"card_draw", "predict", &CardValueWeights::predict},
        {"card_draw", "recycle", &CardValueWeights::recycle},
        {"card_draw", "recursion", &CardValueWeights::recursion},
        {"card_draw", "symmetric_per_card", &CardValueWeights::symmetric_per_card},
        {"card_draw", "opponent_per_card", &CardValueWeights::opponent_per_card},

        {"free_cards", "weight", &CardValueWeights::w_free},
        {"free_cards", "free_play", &CardValueWeights::free_play},
        {"free_cards", "cheat_from_deck", &CardValueWeights::cheat_from_deck},
        {"free_cards", "per_token", &CardValueWeights::per_token},

        {"cost_discounts", "weight", &CardValueWeights::w_discount},
        {"cost_discounts", "per_point", &CardValueWeights::discount_per_point},
        {"cost_discounts", "repeatable_multiplier", &CardValueWeights::repeatable_discount_multiplier},
        {"cost_discounts", "ramp", &CardValueWeights::ramp},
        {"cost_discounts", "per_add", &CardValueWeights::per_add},

        {"baseline", "weight", &CardValueWeights::w_baseline},
        {"baseline", "might_per_point", &CardValueWeights::might_per_point},
        {"baseline", "per_tempo_keyword", &CardValueWeights::per_tempo_keyword},
        {"baseline", "enters_ready", &CardValueWeights::enters_ready},
        {"baseline", "readies_unit", &CardValueWeights::readies_unit},
        {"baseline", "changes_might", &CardValueWeights::changes_might},
        {"baseline", "removal", &CardValueWeights::removal},
        {"baseline", "damage", &CardValueWeights::damage},
        {"baseline", "stun", &CardValueWeights::stun},
        {"baseline", "counter", &CardValueWeights::counter},
        {"baseline", "bounce", &CardValueWeights::bounce},
        {"baseline", "move", &CardValueWeights::move},
        {"baseline", "recall", &CardValueWeights::recall},
        {"baseline", "min_value", &CardValueWeights::min_value},

        {"sleeper", "playrate_threshold", &CardValueWeights::sleeper_playrate_threshold},
        {"sleeper", "exponent", &CardValueWeights::sleeper_exponent},
    };
    return fields;
}

std::string trim(const std::string& s) {
    const size_t a = s.find_first_not_of(" \t\r\n");
    const size_t b = s.find_last_not_of(" \t\r\n");
    return a == std::string::npos ? std::string{} : s.substr(a, b - a + 1);
}

/// "Name #123" names printing 123; the ranker counts names, so the suffix goes.
std::string listName(const std::string& entry) {
    const size_t hash = entry.rfind(" #");
    if (hash != std::string::npos && hash + 2 < entry.size() &&
        std::all_of(entry.begin() + static_cast<std::ptrdiff_t>(hash) + 2, entry.end(),
                    [](unsigned char c) { return std::isdigit(c) != 0; }))
        return trim(entry.substr(0, hash));
    return trim(entry);
}

std::string fixed(double v, int precision) {
    std::ostringstream out;
    out.setf(std::ios::fixed);
    out.precision(precision);
    out << v;
    return out.str();
}

std::string bandLabel(const CardValueWeights& w, int band) {
    const auto& e = w.energy_band_edges;
    if (e.empty()) return "all";
    if (band >= static_cast<int>(e.size())) return std::to_string(e.back() + 1) + "+";
    const int lo = band == 0 ? 0 : e[band - 1] + 1;
    const int hi = e[band];
    return lo == hi ? std::to_string(hi) : std::to_string(lo) + "-" + std::to_string(hi);
}

}  // namespace

// ─── Weights ──────────────────────────────────────────────────────────────────

CardValueWeights defaultCardValueWeights() {
    CardValueWeights w;
    // Mirrors configs/card_value_weights.json: Undying Loyalty's trash cheat and
    // tribal "if you choose a Bird, Cat, Dog, or Poro" self-discount were
    // overvaluing a tightly restricted reanimation spell as a top sleeper.
    w.overrides["undying loyalty"] = nlohmann::json{{"free_play", false}, {"self_discount", 0}};
    return w;
}

CardValueWeights cardValueWeightsFromJson(const nlohmann::json& j) {
    CardValueWeights w = defaultCardValueWeights();
    if (!j.is_object()) throw std::runtime_error("card value weights: top level is not an object");
    if (auto it = j.find("legality_date"); it != j.end()) {
        if (!it->is_number_integer())
            throw std::runtime_error("card value weights: legality_date is not an integer");
        w.legality_date = it->get<int>();
    }
    for (const DoubleField& f : doubleFields()) {
        auto sec = j.find(f.section);
        if (sec == j.end()) continue;
        if (!sec->is_object())
            throw std::runtime_error(std::string("card value weights: ") + f.section + " is not an object");
        auto it = sec->find(f.key);
        if (it == sec->end()) continue;
        if (!it->is_number())
            throw std::runtime_error(std::string("card value weights: ") + f.section + "." + f.key +
                                     " is not a number");
        w.*f.member = it->get<double>();
    }
    if (auto n = j.find("normalization"); n != j.end() && n->is_object()) {
        if (auto e = n->find("energy_band_edges"); e != n->end()) {
            if (!e->is_array()) throw std::runtime_error("card value weights: energy_band_edges is not an array");
            w.energy_band_edges.clear();
            for (const auto& v : *e) {
                if (!v.is_number_integer())
                    throw std::runtime_error("card value weights: energy_band_edges holds a non-integer");
                w.energy_band_edges.push_back(v.get<int>());
            }
            std::sort(w.energy_band_edges.begin(), w.energy_band_edges.end());
        }
    }
    if (auto o = j.find("overrides"); o != j.end()) {
        if (!o->is_object()) throw std::runtime_error("card value weights: overrides is not an object");
        for (const auto& [key, patch] : o->items()) {
            if (!key.empty() && key[0] == '_') continue;  // "_comment"
            w.overrides[lower(key)] = patch;
        }
    }
    return w;
}

nlohmann::json cardValueWeightsToJson(const CardValueWeights& w) {
    nlohmann::json j;
    j["legality_date"] = w.legality_date;
    for (const DoubleField& f : doubleFields()) j[f.section][f.key] = w.*f.member;
    j["normalization"]["energy_band_edges"] = w.energy_band_edges;
    nlohmann::json overrides = nlohmann::json::object();
    for (const auto& [key, patch] : w.overrides) overrides[key] = patch;
    j["overrides"] = overrides;
    return j;
}

CardValueWeights loadCardValueWeights(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot read card value weights: " + path);
    nlohmann::json j;
    try {
        j = nlohmann::json::parse(in, nullptr, /*allow_exceptions=*/true, /*ignore_comments=*/true);
    } catch (const nlohmann::json::exception& e) {
        throw std::runtime_error("card value weights " + path + ": " + e.what());
    }
    return cardValueWeightsFromJson(j);
}

std::string findCardValueWeightsFile() {
    std::vector<std::filesystem::path> bases;
    if (const char* root = std::getenv("RIFTBOUND_ROOT"))
        if (root[0] != '\0') bases.emplace_back(root);
    std::error_code ec;
    std::filesystem::path cur = std::filesystem::current_path(ec);
    for (int i = 0; i < 6 && !ec && !cur.empty(); ++i) {
        bases.push_back(cur);
        const std::filesystem::path parent = cur.parent_path();
        if (parent.empty() || parent == cur) break;
        cur = parent;
    }
    for (const auto& base : bases) {
        const auto file = base / "configs" / "card_value_weights.json";
        std::error_code err;
        if (std::filesystem::is_regular_file(file, err)) return file.string();
    }
    return {};
}

// ─── Playrates ────────────────────────────────────────────────────────────────

double Playrates::of(const std::string& name) const {
    auto it = by_name.find(lower(name));
    return it == by_name.end() ? 0.0 : it->second;
}

Playrates computePlayrates(const CardDB& db, CardDefId legend,
                           const std::vector<std::string>& roots) {
    return computePlayrates(db, legend, roots, RegionFilter{});
}

Playrates computePlayrates(const CardDB& db, CardDefId legend,
                           const std::vector<std::string>& roots, const RegionFilter& regions) {
    std::vector<std::filesystem::path> files;
    for (const std::string& root : roots) {
        std::error_code ec;
        if (!std::filesystem::is_directory(root, ec)) continue;
        std::filesystem::recursive_directory_iterator it(
            root, std::filesystem::directory_options::skip_permission_denied, ec);
        const std::filesystem::recursive_directory_iterator end;
        for (; !ec && it != end; it.increment(ec)) {
            std::error_code ferr;
            if (!it->is_regular_file(ferr) || it->path().extension() != ".txt") continue;
            std::error_code size_err;
            if (it->file_size(size_err) > 200000u) continue;
            // Canonical, so a root named twice ("." and its absolute path) or
            // a root inside another counts each file once.
            std::error_code canon_err;
            const std::filesystem::path canon = std::filesystem::weakly_canonical(it->path(), canon_err);
            files.push_back(canon_err ? it->path().lexically_normal() : canon);
        }
    }
    std::sort(files.begin(), files.end());
    files.erase(std::unique(files.begin(), files.end()), files.end());

    Playrates out;
    std::map<std::string, int> lists_with;
    for (const auto& path : files) {
        if (!regions.all() && !regions.includes(readListRegions(path))) continue;
        std::ifstream in(path);
        if (!in) continue;
        std::string raw, section;
        CardDefId list_legend = kInvalidId;
        std::set<std::string> played;
        int main_cards = 0;
        while (std::getline(in, raw)) {
            const std::string line = trim(raw);
            if (line.empty() || line[0] == '#') continue;
            if (line.back() == ':') {
                section = lower(trim(line.substr(0, line.size() - 1)));
                continue;
            }
            std::istringstream iss(line);
            int count = 0;
            if (!(iss >> count) || count <= 0) continue;
            std::string name;
            std::getline(iss, name);
            name = listName(name);
            if (name.empty()) continue;
            if (section == "legend") {
                const CardDef* d = db.findByName(name);
                if (d) list_legend = d->id;
            } else if (section == "maindeck" || section == "champion") {
                if (section == "maindeck") main_cards += count;
                played.insert(lower(name));
            }
        }
        if (list_legend == kInvalidId || main_cards == 0) continue;  // not a deck list
        if (legend != kInvalidId && list_legend != legend) continue;
        ++out.lists;
        for (const std::string& name : played) ++lists_with[name];
    }
    for (const auto& [name, n] : lists_with)
        out.by_name[name] = static_cast<double>(n) / static_cast<double>(out.lists);
    return out;
}

// ─── Ranker ───────────────────────────────────────────────────────────────────

CardRanker::CardRanker(const CardDB& db, CardValueWeights weights)
    : db_(db), weights_(std::move(weights)) {
    // legality_date 0 is the UTC calendar date (setLegalityDate(0)),
    // resolved once here so every ranking of this ranker uses one day.
    weights_.legality_date = resolveLegalityDate(weights_.legality_date);
}

int CardRanker::energyBand(int energy_cost) const {
    const auto& edges = weights_.energy_band_edges;
    for (size_t i = 0; i < edges.size(); ++i)
        if (energy_cost <= edges[i]) return static_cast<int>(i);
    return static_cast<int>(edges.size());
}

CardEffectProfile CardRanker::profile(const CardDef& card) const {
    CardEffectProfile p = extractCardEffectProfile(card);
    if (!weights_.overrides.empty()) {
        auto it = weights_.overrides.find(lower(card.def_id));
        if (it == weights_.overrides.end()) it = weights_.overrides.find(lower(card.name));
        if (it != weights_.overrides.end()) applyProfileOverride(p, it->second, it->first);
    }
    return p;
}

CardScoreBreakdown CardRanker::scoreCard(const CardDef& card) const {
    const CardValueWeights& w = weights_;
    CardScoreBreakdown s;
    s.profile = profile(card);
    const CardEffectProfile& p = s.profile;
    s.id = card.id;
    s.name = card.name;
    s.def_id = card.def_id;
    s.card_type = card.card_type;
    s.energy_cost = card.energy_cost;
    s.power_cost = card.power_cost;
    s.energy_band = energyBand(card.energy_cost);
    s.energy_band_label = bandLabel(w, s.energy_band);

    s.tempo_penalty = (p.additional_cost ? w.tempo_penalty_additional_cost : 0.0) +
                      (p.temporary ? w.tempo_penalty_temporary : 0.0);
    s.self_discount = w.self_discount_realization * p.self_discount;
    s.effective_cost = std::max(w.min_cost, w.energy_coeff * card.energy_cost +
                                                w.power_coeff * card.power_cost +
                                                s.tempo_penalty - s.self_discount);

    double draw = w.draw_per_card * p.cards_drawn + w.draw_from_look * p.cards_drawn_from_look +
                  w.dig_per_card * p.dig + (p.tutor ? w.tutor : 0.0) +
                  (p.predict ? w.predict : 0.0) + (p.recycle ? w.recycle : 0.0) +
                  (p.recursion ? w.recursion : 0.0) +
                  w.symmetric_per_card * p.cards_drawn_symmetric +
                  w.opponent_per_card * p.cards_drawn_opponent;
    if (p.repeatable_draw) draw *= w.repeatable_draw_multiplier;
    s.draw_value = w.w_draw * draw;

    const double free = (p.free_play ? w.free_play : 0.0) +
                        (p.cheat_from_deck ? w.cheat_from_deck : 0.0) + w.per_token * p.tokens;
    s.free_value = w.w_free * free;

    double discount = w.discount_per_point * p.cost_discount;
    if (p.repeatable_discount) discount *= w.repeatable_discount_multiplier;
    discount += (p.ramp ? w.ramp : 0.0) + w.per_add * p.adds_resources;
    s.discount_value = w.w_discount * discount;

    const double might = card.card_type == CardType::Unit ? std::max(0, card.might) : 0;
    const double baseline =
        w.might_per_point * might + w.per_tempo_keyword * p.tempo_keywords +
        (p.enters_ready ? w.enters_ready : 0.0) + (p.readies_unit ? w.readies_unit : 0.0) +
        (p.changes_might ? w.changes_might : 0.0) + (p.removal ? w.removal : 0.0) +
        (p.damage ? w.damage : 0.0) + (p.stun ? w.stun : 0.0) + (p.counter ? w.counter : 0.0) +
        (p.bounce ? w.bounce : 0.0) + (p.move ? w.move : 0.0) + (p.recall ? w.recall : 0.0);
    s.baseline_value = w.w_baseline * baseline;

    s.value = std::max(w.min_value, s.draw_value + s.free_value + s.discount_value + s.baseline_value);
    s.raw_efficiency = s.value / s.effective_cost;
    return s;
}

std::vector<CardDefId> CardRanker::candidatePool(CardDefId legend) const {
    const int date = weights_.legality_date;
    const CardDef* legend_def = nullptr;
    if (legend != kInvalidId) {
        auto it = db_.all().find(legend);
        if (it == db_.all().end() || it->second.card_type != CardType::Legend)
            throw std::invalid_argument("card ranker: legend id is not a legend");
        legend_def = &it->second;
    }
    std::vector<const CardDef*> defs;
    for (const auto& [id, d] : db_.all()) defs.push_back(&d);
    std::sort(defs.begin(), defs.end(),
              [](const CardDef* a, const CardDef* b) { return a->id < b->id; });
    std::set<std::string> names;
    std::vector<CardDefId> out;
    for (const CardDef* d : defs) {
        if (!isMainDeckType(*d) || d->isTokenCard() || d->bannedOn(date)) continue;
        if (legend_def && !isLegendPoolCard(*d, *legend_def, date)) continue;
        if (!names.insert(lower(d->name)).second) continue;  // one printing per name
        out.push_back(d->id);
    }
    return out;
}

std::vector<CardScoreBreakdown> CardRanker::rank(CardDefId legend, const Playrates& playrates) const {
    std::vector<CardScoreBreakdown> scored;
    for (CardDefId id : candidatePool(legend)) scored.push_back(scoreCard(db_.get(id)));

    std::map<std::pair<int, int>, std::pair<double, int>> bands;  // (type, band) -> sum, n
    for (const auto& s : scored) {
        auto& b = bands[{static_cast<int>(s.card_type), s.energy_band}];
        b.first += s.raw_efficiency;
        ++b.second;
    }
    const bool known = playrates.lists > 0;
    for (auto& s : scored) {
        const auto& b = bands[{static_cast<int>(s.card_type), s.energy_band}];
        const double mean = b.first / b.second;
        s.band_size = b.second;
        s.efficiency = mean > 0.0 ? s.raw_efficiency / mean : 1.0;
        s.playrate_known = known;
        s.playrate = known ? playrates.of(s.name) : 0.0;
        s.sleeper_eligible = s.playrate < weights_.sleeper_playrate_threshold;
        s.sleeper = s.sleeper_eligible
                        ? s.efficiency * std::pow(1.0 - s.playrate, weights_.sleeper_exponent)
                        : 0.0;
    }
    std::sort(scored.begin(), scored.end(), [](const CardScoreBreakdown& a, const CardScoreBreakdown& b) {
        if (a.efficiency != b.efficiency) return a.efficiency > b.efficiency;
        if (a.value != b.value) return a.value > b.value;
        if (a.effective_cost != b.effective_cost) return a.effective_cost < b.effective_cost;
        if (a.name != b.name) return a.name < b.name;
        return a.id < b.id;
    });
    for (size_t i = 0; i < scored.size(); ++i) scored[i].rank = static_cast<int>(i) + 1;
    return scored;
}

// ─── Output ───────────────────────────────────────────────────────────────────

namespace {

std::vector<const CardScoreBreakdown*> sleepersOf(const std::vector<CardScoreBreakdown>& ranked,
                                                  size_t limit) {
    std::vector<const CardScoreBreakdown*> out;
    for (const auto& s : ranked)
        if (s.sleeper_eligible) out.push_back(&s);
    std::stable_sort(out.begin(), out.end(), [](const CardScoreBreakdown* a, const CardScoreBreakdown* b) {
        if (a->sleeper != b->sleeper) return a->sleeper > b->sleeper;
        return a->rank < b->rank;
    });
    if (out.size() > limit) out.resize(limit);
    return out;
}

nlohmann::json breakdownToJson(const CardScoreBreakdown& s) {
    nlohmann::json j;
    j["rank"] = s.rank;
    j["id"] = s.id.raw();
    j["name"] = s.name;
    j["def_id"] = s.def_id;
    j["card_type"] = toString(s.card_type);
    j["energy_cost"] = s.energy_cost;
    j["power_cost"] = s.power_cost;
    j["energy_band"] = s.energy_band;
    j["energy_band_label"] = s.energy_band_label;
    j["band_size"] = s.band_size;
    j["tempo_penalty"] = s.tempo_penalty;
    j["self_discount"] = s.self_discount;
    j["effective_cost"] = s.effective_cost;
    j["draw_value"] = s.draw_value;
    j["free_value"] = s.free_value;
    j["discount_value"] = s.discount_value;
    j["baseline_value"] = s.baseline_value;
    j["value"] = s.value;
    j["raw_efficiency"] = s.raw_efficiency;
    j["efficiency"] = s.efficiency;
    j["playrate"] = s.playrate;
    j["playrate_known"] = s.playrate_known;
    j["sleeper_eligible"] = s.sleeper_eligible;
    j["sleeper"] = s.sleeper;
    j["features"] = s.profile.featureNames();
    j["profile"] = profileToJson(s.profile);
    return j;
}

}  // namespace

std::string formatCardRanking(const std::vector<CardScoreBreakdown>& ranked, int top,
                              const std::vector<std::string>& header) {
    std::ostringstream out;
    for (const std::string& line : header) out << line << "\n";
    out << "\n";
    out << std::left << std::setw(5) << "Rank" << std::setw(34) << "Card" << std::setw(6) << "Type"
        << std::setw(6) << "Cost" << std::setw(6) << "Band" << std::right << std::setw(7) << "V"
        << std::setw(7) << "C_eff" << std::setw(7) << "E" << std::setw(8) << "Play%" << std::setw(8)
        << "Sleeper" << "  Features\n";
    const size_t rows = top > 0 ? std::min(ranked.size(), static_cast<size_t>(top)) : ranked.size();
    for (size_t i = 0; i < rows; ++i) {
        const CardScoreBreakdown& s = ranked[i];
        std::string name = s.name;
        if (name.size() > 32) name = name.substr(0, 31) + "~";
        const std::string type = s.card_type == CardType::Unit ? "Unit"
                                 : s.card_type == CardType::Spell ? "Spell" : "Gear";
        std::string cost = std::to_string(s.energy_cost);
        if (s.power_cost > 0) cost += "+" + std::to_string(s.power_cost) + "P";
        std::string features;
        for (const std::string& f : s.profile.featureNames()) {
            if (!features.empty()) features += ",";
            features += f;
        }
        if (s.profile.overridden) features += features.empty() ? "(override)" : " (override)";
        out << std::left << std::setw(5) << s.rank << std::setw(34) << name << std::setw(6) << type
            << std::setw(6) << cost << std::setw(6) << s.energy_band_label << std::right
            << std::setw(7) << fixed(s.value, 2) << std::setw(7) << fixed(s.effective_cost, 2)
            << std::setw(7) << fixed(s.efficiency, 2) << std::setw(8)
            << (s.playrate_known ? fixed(100.0 * s.playrate, 1) : std::string("-")) << std::setw(8)
            << (s.sleeper_eligible ? fixed(s.sleeper, 2) : std::string("-")) << "  " << features
            << "\n";
    }
    if (rows < ranked.size()) out << "... " << (ranked.size() - rows) << " more (use --top 0 for all)\n";

    out << "\nTop sleepers (inclusion under the sleeper threshold, by E * (1 - playrate)^0.75)\n";
    const auto sleepers = sleepersOf(ranked, 10);
    if (sleepers.empty()) out << "(none)\n";
    for (const CardScoreBreakdown* s : sleepers) {
        out << "  " << s->name << " — sleeper " << fixed(s->sleeper, 2) << ", E " << fixed(s->efficiency, 2)
            << ", played in "
            << (s->playrate_known ? fixed(100.0 * s->playrate, 1) + "%" : std::string("unknown"))
            << " of lists, rank " << s->rank << "\n";
    }
    return out.str();
}

nlohmann::json cardRankingToJson(const std::vector<CardScoreBreakdown>& ranked, int top,
                                 const nlohmann::json& meta) {
    nlohmann::json j = meta.is_object() ? meta : nlohmann::json::object();
    nlohmann::json cards = nlohmann::json::array();
    const size_t rows = top > 0 ? std::min(ranked.size(), static_cast<size_t>(top)) : ranked.size();
    for (size_t i = 0; i < rows; ++i) cards.push_back(breakdownToJson(ranked[i]));
    j["cards"] = cards;
    j["total_cards"] = ranked.size();
    nlohmann::json sleepers = nlohmann::json::array();
    for (const CardScoreBreakdown* s : sleepersOf(ranked, 25)) {
        sleepers.push_back({{"id", s->id.raw()}, {"name", s->name}, {"sleeper", s->sleeper},
                            {"efficiency", s->efficiency}, {"playrate", s->playrate},
                            {"rank", s->rank}});
    }
    j["sleepers"] = sleepers;
    return j;
}

}  // namespace riftbound
