/// @file deck_explorer.cpp
/// See deck_explorer.h.

#include "rules/deck_explorer.h"

#include "cards/card_registry.h"
#include "engine/batch_runner.h"
#include "rules/region_filter.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>

namespace riftbound::explorer {
namespace fs = std::filesystem;

namespace {

std::string lowerCopy(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return s;
}

std::string fixed(double v, int places) {
    std::ostringstream o;
    o << std::fixed << std::setprecision(places) << v;
    return o.str();
}

std::string pct(double v) { return fixed(100.0 * v, 1) + "%"; }

std::string signedPct(double v) { return (v >= 0 ? "+" : "") + fixed(100.0 * v, 1) + "%"; }

std::string padRight(const std::string& s, std::size_t w) {
    return s.size() >= w ? s : s + std::string(w - s.size(), ' ');
}

std::string padLeft(const std::string& s, std::size_t w) {
    return s.size() >= w ? s : std::string(w - s.size(), ' ') + s;
}

}  // namespace

// ── Statistics ─────────────────────────────────────────────────────────────

WilsonInterval wilson95(int64_t wins, int64_t n) {
    WilsonInterval w;
    if (n <= 0) return w;  // [0, 1], center 0.5
    const double N = static_cast<double>(n);
    const double p = static_cast<double>(std::clamp<int64_t>(wins, 0, n)) / N;
    const double z = kWilsonZ;
    const double z2 = z * z;
    const double denom = 1.0 + z2 / N;
    const double center = (p + z2 / (2.0 * N)) / denom;
    const double half = (z / denom) * std::sqrt(p * (1.0 - p) / N + z2 / (4.0 * N * N));
    w.center = center;
    w.low = std::clamp(center - half, 0.0, 1.0);
    w.high = std::clamp(center + half, 0.0, 1.0);
    return w;
}

PairedDelta pairedDelta(const std::vector<int>& d) {
    PairedDelta out;
    out.n = static_cast<int64_t>(d.size());
    if (d.empty()) return out;
    double sum = 0.0;
    for (int x : d) sum += x;
    out.mean = sum / static_cast<double>(d.size());
    if (d.size() >= 2) {
        double ss = 0.0;
        for (int x : d) ss += (x - out.mean) * (x - out.mean);
        out.stddev = std::sqrt(ss / static_cast<double>(d.size() - 1));
    }
    out.se = out.stddev / std::sqrt(static_cast<double>(d.size()));
    out.low = out.mean - 1.96 * out.se;
    out.high = out.mean + 1.96 * out.se;
    return out;
}

const char* toString(Verdict v) {
    switch (v) {
        case Verdict::Promote: return "PROMOTE";
        case Verdict::Inconclusive: return "INCONCLUSIVE";
        case Verdict::KeepBaseline: return "KEEP_BASELINE";
    }
    return "KEEP_BASELINE";
}

GateResult promotionGate(const GateInput& in) {
    GateResult g;
    g.decided = in.wins + in.losses;
    const int64_t games = g.decided + in.no_result;
    g.p_cand = g.decided > 0 ? static_cast<double>(in.wins) / static_cast<double>(g.decided) : 0.0;
    g.timeout_rate = games > 0 ? static_cast<double>(in.no_result) / static_cast<double>(games) : 0.0;
    g.ci = wilson95(in.wins, g.decided);
    g.delta_wr = in.head_to_head ? g.p_cand - 0.5 : g.p_cand - in.p_base;
    g.paired_low = in.paired.low;

    const bool enough = g.decided >= kGateMinDecided;
    const bool clean = g.timeout_rate <= kGateMaxTimeoutRate;
    bool passes = false;
    if (enough && clean) {
        passes = in.head_to_head ? g.ci.low > 0.5
                                 : (g.delta_wr >= kGateMinDeltaWr - 1e-12 && in.paired.low > 0.0);
    }
    if (passes) {
        g.verdict = Verdict::Promote;
        g.reason = in.head_to_head
            ? "Wilson 95% low " + fixed(g.ci.low, 3) + " > 0.500 over " + std::to_string(g.decided) +
                  " decided games"
            : "delta WR " + signedPct(g.delta_wr) + " >= +3.0% and paired low " +
                  fixed(in.paired.low, 3) + " > 0";
        return g;
    }
    const bool leaning = in.head_to_head ? g.p_cand > 0.5 : g.delta_wr > 0.0;
    g.verdict = leaning ? Verdict::Inconclusive : Verdict::KeepBaseline;
    std::string why;
    if (!enough)
        why = std::to_string(g.decided) + " decided games < " + std::to_string(kGateMinDecided);
    else if (!clean)
        why = "no-result rate " + pct(g.timeout_rate) + " > 10.0%";
    else if (in.head_to_head)
        why = "Wilson 95% low " + fixed(g.ci.low, 3) + " <= 0.500";
    else
        why = "delta WR " + signedPct(g.delta_wr) + ", paired low " + fixed(in.paired.low, 3);
    g.reason = (leaning ? "leans ahead but " : "not ahead: ") + why;
    return g;
}

// ── Schedule ───────────────────────────────────────────────────────────────

std::vector<ScheduledGame> pairedSchedule(int opponents, int pairs, uint64_t base_seed) {
    std::vector<ScheduledGame> out;
    if (opponents <= 0 || pairs <= 0) return out;
    out.reserve(static_cast<std::size_t>(opponents) * static_cast<std::size_t>(pairs) * 2);
    for (int o = 0; o < opponents; ++o)
        for (int p = 0; p < pairs; ++p)
            for (int seat = 0; seat < 2; ++seat)
                out.push_back(ScheduledGame{o, p, base_seed + static_cast<uint64_t>(p), seat == 0});
    return out;
}

// ── Candidates ─────────────────────────────────────────────────────────────

const char* toString(CandidateSource s) {
    return s == CandidateSource::File ? "file" : "generated";
}

const std::vector<std::string>& generatedCandidateNames() {
    static const std::vector<std::string> names = {"anchor",     "legacy",     "ranked_b3",   "ranked_b6",
                                                   "sleeper_b4", "sleeper_b6", "sleeper_agg", "alt_archetype"};
    return names;
}

std::string legendListName(const CardDB& db, CardDefId legend) {
    const CardDef& d = db.get(legend);
    const std::string& tag = d.legendChampionTag();
    return tag.empty() ? d.name : tag + ", " + d.name;
}

std::vector<CandidateSpec> candidateSpecs(const DeckBuildOptions& base, int cluster_count) {
    auto make = [&](const std::string& name, BuildMode mode, int budget, int cap, double bonus,
                    int archetype) {
        CandidateSpec s;
        s.name = name;
        s.options = base;
        s.options.mode = mode;
        s.options.swap_budget = budget;
        s.options.max_sleeper_copies = cap;
        s.options.sleeper_bonus = bonus;
        s.options.archetype_index = archetype;
        return s;
    };
    std::vector<CandidateSpec> out;
    out.push_back(make("anchor", BuildMode::Ranked, 0, 6, 0.35, 0));
    out.push_back(make("legacy", BuildMode::Legacy, 6, 6, 0.35, 0));
    out.push_back(make("ranked_b3", BuildMode::Ranked, 3, 6, 0.35, 0));
    out.push_back(make("ranked_b6", BuildMode::Ranked, 6, 6, 0.35, 0));
    out.push_back(make("sleeper_b4", BuildMode::Sleeper, 4, 4, 0.35, 0));
    out.push_back(make("sleeper_b6", BuildMode::Sleeper, 6, 6, 0.35, 0));
    out.push_back(make("sleeper_agg", BuildMode::Sleeper, 8, 6, 0.50, 0));
    if (cluster_count >= 2) out.push_back(make("alt_archetype", BuildMode::Ranked, 6, 6, 0.35, 1));
    else out.push_back(make("alt_archetype", BuildMode::Ranked, 10, 6, 0.35, 0));
    return out;
}

std::string multisetKey(const CardDB& db, const DeckSubmission& deck) {
    std::map<std::string, int> counts;
    for (CardDefId id : deck.main_deck) ++counts[lowerCopy(db.get(id).name)];
    if (deck.chosen_champion != kInvalidId) ++counts[lowerCopy(db.get(deck.chosen_champion).name)];
    std::string key;
    for (const auto& [name, n] : counts) key += std::to_string(n) + " " + name + "\n";
    return key;
}

std::vector<Candidate> dedupCandidates(std::vector<Candidate> built) {
    // The anchor and the file candidates are kept whatever their position;
    // then first come, first kept.
    auto always = [](const Candidate& c) { return c.anchor || c.source == CandidateSource::File; };
    std::stable_partition(built.begin(), built.end(), always);
    std::vector<Candidate> out;
    for (Candidate& c : built) {
        auto same = std::find_if(out.begin(), out.end(), [&](const Candidate& k) {
            return k.multiset_key == c.multiset_key;
        });
        if (same != out.end() && !always(c)) {
            same->aliases.push_back(c.name);
            continue;
        }
        out.push_back(std::move(c));
    }
    return out;
}

std::vector<Candidate> generateCandidates(const CardDB& db, const std::string& legend,
                                          const DeckBuildOptions& base,
                                          const std::vector<std::string>& list_roots,
                                          const std::vector<Candidate>& files) {
    const std::vector<std::string> roots = list_roots.empty() ? discoverDeckListRoots() : list_roots;
    static const std::set<std::string> kSwapBuilds = {"ranked_b3", "ranked_b6", "sleeper_b4", "sleeper_b6",
                                                      "sleeper_agg"};
    auto build = [&](const CandidateSpec& spec) {
        Candidate c;
        c.name = spec.name;
        c.spec = spec;
        if (!files.empty() && kSwapBuilds.count(spec.name)) {
            c.spec.options.start_deck = files.front().build.deck;
            c.spec.options.start_name = files.front().name;
        }
        DeckBuildOptions o = c.spec.options;
        o.list_roots = roots;
        c.build = buildLegendDeck(db, legend, roots, o);
        c.entrant.name = spec.name;
        c.entrant.deck = c.build.deck;
        c.entrant.list_text = c.build.list;
        c.multiset_key = multisetKey(db, c.build.deck);
        c.anchor = spec.name == "anchor";
        return c;
    };
    std::vector<CandidateSpec> specs = candidateSpecs(base, 0);
    std::vector<Candidate> built;
    built.push_back(build(specs.front()));  // anchor: its cluster count picks alt_archetype
    specs = candidateSpecs(base, built.front().build.cluster_count);
    for (std::size_t i = 1; i < specs.size(); ++i) built.push_back(build(specs[i]));
    for (const Candidate& f : files) built.push_back(f);
    return dedupCandidates(std::move(built));
}

std::string listFileStem(const std::string& name) {
    std::string stem;
    for (char ch : name)
        stem.push_back(std::isalnum(static_cast<unsigned char>(ch)) || ch == '_' || ch == '-' ? ch : '_');
    return stem;
}

void writeEntrantLists(std::vector<Entrant*> entrants, const std::string& dir) {
    fs::create_directories(dir);
    for (Entrant* e : entrants) {
        const fs::path p = fs::path(dir) / (listFileStem(e->name) + ".txt");
        std::ofstream out(p);
        if (!out) throw std::runtime_error("cannot write " + p.string());
        out << e->list_text;
        e->path = p.string();
    }
}

// ── Gauntlet ───────────────────────────────────────────────────────────────

namespace {

std::vector<fs::path> listFilesUnder(const std::vector<std::string>& paths) {
    std::vector<fs::path> files;
    std::set<std::string> seen;
    auto add = [&](const fs::path& p) {
        std::error_code ec;
        const std::string key = fs::weakly_canonical(p, ec).string();
        if (seen.insert(ec ? p.string() : key).second) files.push_back(p);
    };
    for (const std::string& raw : paths) {
        const fs::path p(raw);
        std::error_code ec;
        if (fs::is_directory(p, ec)) {
            std::vector<fs::path> here;
            for (const auto& e : fs::recursive_directory_iterator(p))
                if (e.is_regular_file() && e.path().extension() == ".txt") here.push_back(e.path());
            std::sort(here.begin(), here.end());
            for (const auto& f : here) add(f);
        } else if (fs::is_regular_file(p, ec)) {
            add(p);
        } else {
            throw std::runtime_error("gauntlet path not found: " + raw);
        }
    }
    return files;
}

std::string readText(const fs::path& p) {
    std::ifstream in(p);
    std::stringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

}  // namespace

std::vector<Entrant> loadGauntletFiles(const CardDB& db, const std::vector<std::string>& paths,
                                       int legality_date) {
    const DeckValidator validator(db);
    std::vector<Entrant> out;
    std::map<std::string, int> used;
    for (const fs::path& f : listFilesUnder(paths)) {
        Entrant e;
        e.deck = DeckValidator::loadFromDeckList(f.string(), db);
        const ValidationResult v = validator.validateOn(e.deck, legality_date);
        if (!v.is_legal) {
            std::string why = v.errors.empty() ? std::string("illegal") : v.errors.front();
            throw std::runtime_error("gauntlet deck " + f.string() + " is not legal on " +
                                     std::to_string(legality_date) + ": " + why);
        }
        std::string name = f.stem().string();
        const int n = ++used[name];
        if (n > 1) name += "#" + std::to_string(n);
        e.name = name;
        e.path = f.string();
        e.list_text = readText(f);
        out.push_back(std::move(e));
    }
    return out;
}

std::vector<Candidate> loadCandidateFiles(const CardDB& db, const std::vector<std::string>& paths,
                                          const std::string& legend, int legality_date) {
    if (paths.empty()) return {};
    const DeckValidator validator(db);
    const std::vector<std::string>& reserved = generatedCandidateNames();
    CardDefId want = kInvalidId;
    if (!legend.empty()) {
        const CardDef* found = db.findByName(legend);
        if (!found || found->card_type != CardType::Legend)
            throw std::invalid_argument("--legend '" + legend + "' is not a legend");
        want = found->id;
    }
    // Candidate lists are written as candidates/<listFileStem(name)>.txt, on
    // file systems that may ignore case: two names that agree there would
    // share one file, and a search agent would read the other deck.
    auto fileKey = [](const std::string& name) { return lowerCopy(listFileStem(name)); };
    std::set<std::string> taken;
    for (const std::string& g : reserved) taken.insert(fileKey(g));
    std::vector<Candidate> out;
    for (const std::string& raw : paths) {
        const fs::path f(raw);
        const std::string stem = f.stem().string();
        if (taken.count(fileKey(stem))) {
            const bool generated = std::any_of(reserved.begin(), reserved.end(), [&](const std::string& g) {
                return fileKey(g) == fileKey(stem);
            });
            throw std::invalid_argument(
                "candidate " + raw + ": the name '" + stem + "' " +
                (generated ? "is a generated candidate's" : "is also another candidate file's") +
                " once written as a list file (case and characters other than letters, digits, _ and - "
                "do not count); rename the file");
        }
        taken.insert(fileKey(stem));
        std::error_code ec;
        if (!fs::is_regular_file(f, ec)) throw std::invalid_argument("candidate " + raw + ": no such file");
        Candidate c;
        try {
            c.build.deck = DeckValidator::loadFromDeckList(f.string(), db);
        } catch (const std::exception& e) {
            throw std::invalid_argument("candidate " + raw + " does not load: " + e.what());
        }
        const ValidationResult v = validator.validateOn(c.build.deck, legality_date);
        if (!v.is_legal)
            throw std::invalid_argument("candidate " + raw + " is not legal on " + std::to_string(legality_date) +
                                        ": " + (v.errors.empty() ? std::string("illegal") : v.errors.front()));
        if (want == kInvalidId) want = c.build.deck.legend;
        if (c.build.deck.legend != want)
            throw std::invalid_argument("candidate " + raw + " has legend '" +
                                        legendListName(db, c.build.deck.legend) + "', not '" +
                                        legendListName(db, want) + "'");
        c.name = stem;
        c.source = CandidateSource::File;
        c.spec.name = stem;
        c.spec.options.swap_budget = 0;
        c.build.build_mode = "file";
        c.build.legality_date = legality_date;
        c.build.list = readText(f);
        c.entrant.name = stem;
        c.entrant.deck = c.build.deck;
        c.entrant.path = f.string();
        c.entrant.list_text = c.build.list;
        c.multiset_key = multisetKey(db, c.build.deck);
        out.push_back(std::move(c));
    }
    return out;
}

std::vector<Entrant> metaGauntlet(const CardDB& db, const std::vector<std::string>& roots,
                                  const std::vector<std::string>& regions, int legality_date,
                                  int top_n) {
    const RegionFilter filter = RegionFilter::fromCodes(regions);
    const DeckValidator validator(db);
    std::map<CardDefId, int> counts;
    std::vector<std::string> existing;
    for (const std::string& r : roots) {
        std::error_code ec;
        if (fs::is_directory(r, ec)) existing.push_back(r);
    }
    for (const fs::path& f : listFilesUnder(existing)) {
        if (!filter.all() && !filter.includes(readListRegions(f))) continue;
        try {
            const DeckSubmission d = DeckValidator::loadFromDeckList(f.string(), db);
            if (d.legend == kInvalidId || d.main_deck.size() != 39) continue;
            if (!validator.validateOn(d, legality_date).is_legal) continue;
            ++counts[d.legend];
        } catch (const std::exception&) {
        }
    }
    std::vector<std::pair<CardDefId, int>> ranked(counts.begin(), counts.end());
    std::sort(ranked.begin(), ranked.end(), [&](const auto& a, const auto& b) {
        if (a.second != b.second) return a.second > b.second;
        return db.get(a.first).name < db.get(b.first).name;
    });
    std::vector<Entrant> out;
    for (const auto& [legend, n] : ranked) {
        if (static_cast<int>(out.size()) >= top_n) break;
        DeckBuildOptions o;
        o.mode = BuildMode::Ranked;
        o.swap_budget = 0;
        o.regions = regions;
        o.legality_date = legality_date;
        o.list_roots = roots;
        try {
            const DeckBuild b = buildLegendDeck(db, db.get(legend).name, roots, o);
            Entrant e;
            e.name = "meta:" + db.get(legend).name;
            e.deck = b.deck;
            e.list_text = b.list;
            out.push_back(std::move(e));
        } catch (const std::exception&) {
        }
        (void)n;
    }
    return out;
}

// ── Running games ──────────────────────────────────────────────────────────

BatchMatchRunner::BatchMatchRunner(const CardDB& db, const CardRegistry& registry, int threads,
                                   AgentFactoryBuilder factories)
    : db_(db), registry_(registry), threads_(threads), factories_(std::move(factories)) {}

void BatchMatchRunner::play(const Entrant& p1, const Entrant& p2, int games, uint64_t base_seed,
                            const std::string& agent_spec, AggregateResults& out,
                            CardTelemetryCollector* telemetry) {
    GameConfig cfg;
    cfg.base_seed = base_seed;
    cfg.quiet = true;
    cfg.total_games = games;
    cfg.agent1_spec = agent_spec;
    cfg.agent2_spec = agent_spec;
    cfg.deck1_name = p1.name;
    cfg.deck2_name = p2.name;
    if (factories_) cfg.agent_factory = factories_(agent_spec, p1.path, p2.path);
    BatchRunner batch(db_, registry_, threads_);
    batch.runBatch(p1.deck, p2.deck, games, cfg, out, telemetry);
}

// ── Successive halving ─────────────────────────────────────────────────────

std::vector<StageConfig> defaultStages() {
    return {
        StageConfig{"stage1", "random-player:pass=0", 10, false, 0},
        StageConfig{"stage2", "alpha:sims=25", 15, false, 2},
        StageConfig{"stage3", "alpha:sims=50", 25, true, 0},
    };
}

CandidateResult evaluateEntrant(const Entrant& entrant, const std::vector<Entrant>& opponents,
                                MatchRunner& runner, const std::string& agent, int pairs,
                                uint64_t base_seed, bool telemetry,
                                const std::function<void(const MatchupResult&, double)>& on_matchup) {
    CandidateResult r;
    r.candidate = entrant.name;
    r.has_telemetry = telemetry;
    for (const Entrant& opp : opponents) {
        const auto started = std::chrono::steady_clock::now();
        CardTelemetryCollector ta, tb;
        ta.setTracked(PlayerId::Player2, false);  // game A: candidate is P1
        tb.setTracked(PlayerId::Player1, false);  // game B: candidate is P2
        AggregateResults a;
        a.record_games = true;
        a.record_failures = true;
        runner.play(entrant, opp, pairs, base_seed, agent, a, telemetry ? &ta : nullptr);
        AggregateResults b;
        b.record_games = true;
        b.record_failures = true;
        runner.play(opp, entrant, pairs, base_seed, agent, b, telemetry ? &tb : nullptr);

        MatchupResult m;
        m.opponent = opp.name;
        auto tally = [&](const GameRecord& g, PlayerId me) {
            int score = 0;
            if (!g.done) {
                ++m.errors;
            } else if (g.winner == me) {
                ++m.wins;
                score = 1;
            } else if (g.winner != PlayerId::None) {
                ++m.losses;
            } else if (g.timeout) {
                ++m.timeouts;
            } else {
                ++m.draws;
            }
            r.scores.push_back(score);
            return score;
        };
        for (int p = 0; p < pairs; ++p) {
            const int sa = tally(a.games.at(static_cast<std::size_t>(p)), PlayerId::Player1);
            const int sb = tally(b.games.at(static_cast<std::size_t>(p)), PlayerId::Player2);
            m.scores.push_back({sa, sb});
        }
        r.wins += m.wins;
        r.losses += m.losses;
        r.draws += m.draws;
        r.timeouts += m.timeouts;
        r.errors += m.errors;
        if (telemetry) {
            r.telemetry.mergeSeat(ta, PlayerId::Player1, PlayerId::Player1);
            r.telemetry.mergeSeat(tb, PlayerId::Player2, PlayerId::Player1);
        }
        if (on_matchup)
            on_matchup(m, std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count());
        r.matchups.push_back(std::move(m));
    }
    const int64_t decided = r.wins + r.losses;
    const int64_t games = decided + r.draws + r.timeouts;
    r.wr = decided > 0 ? static_cast<double>(r.wins) / static_cast<double>(decided) : 0.0;
    r.ci = wilson95(r.wins, decided);
    r.timeout_rate = games > 0 ? static_cast<double>(r.draws + r.timeouts) / static_cast<double>(games) : 0.0;
    return r;
}

void rankStage(std::vector<CandidateResult>& results) {
    std::stable_sort(results.begin(), results.end(), [](const CandidateResult& a, const CandidateResult& b) {
        if (a.wr != b.wr) return a.wr > b.wr;
        if (a.ci.low != b.ci.low) return a.ci.low > b.ci.low;
        if (a.timeout_rate != b.timeout_rate) return a.timeout_rate < b.timeout_rate;
        if (a.objective_final != b.objective_final) return a.objective_final > b.objective_final;
        return a.candidate < b.candidate;
    });
}

std::string resolveBaseline(const std::vector<Candidate>& candidates, const std::string& requested,
                            bool head_to_head) {
    if (requested.empty()) {
        for (const Candidate& c : candidates)
            if (c.source == CandidateSource::File) return c.name;
        for (const Candidate& c : candidates)
            if (c.anchor) return c.name;
        return "";
    }
    const Candidate* found = nullptr;
    for (const Candidate& c : candidates)
        if (c.name == requested || std::count(c.aliases.begin(), c.aliases.end(), requested)) {
            found = &c;
            break;
        }
    if (!found) throw std::invalid_argument("deck explorer: --baseline '" + requested + "' names no candidate");
    if (head_to_head && !found->anchor)
        throw std::invalid_argument("deck explorer: --baseline '" + requested +
                                    "' needs a gauntlet; head-to-head judges every candidate against the anchor");
    return found->name;
}

ExplorerReport runSuccessiveHalving(const std::vector<Candidate>& candidates,
                                    const std::vector<Entrant>& opponents, MatchRunner& runner,
                                    const ExplorerConfig& config) {
    if (candidates.empty()) throw std::invalid_argument("deck explorer: no candidates");
    const auto anchor_it = std::find_if(candidates.begin(), candidates.end(),
                                        [](const Candidate& c) { return c.anchor; });
    const auto first_file = std::find_if(candidates.begin(), candidates.end(), [](const Candidate& c) {
        return c.source == CandidateSource::File;
    });
    if (opponents.empty() && anchor_it == candidates.end())
        throw std::invalid_argument("deck explorer: head-to-head needs an anchor candidate");
    if (opponents.empty() && first_file != candidates.end())
        throw std::invalid_argument(
            "deck explorer: a --candidate list needs a gauntlet of opponents (--gauntlet meta[:N] or deck "
            "files), not head-to-head against the anchor");
    for (const Candidate& c : candidates) {
        if (c.source != CandidateSource::File) continue;
        for (const Entrant& o : opponents)
            if (o.name == c.name)
                throw std::invalid_argument("deck explorer: candidate '" + c.name +
                                            "' has the name of a gauntlet opponent; leave its file out of "
                                            "the gauntlet or rename one of them");
    }

    ExplorerReport report;
    report.head_to_head = opponents.empty();
    report.base_seed = config.base_seed;
    report.baseline = resolveBaseline(candidates, config.baseline, report.head_to_head);
    auto index_of = [&](const std::string& name) -> std::optional<std::size_t> {
        for (std::size_t j = 0; j < candidates.size(); ++j)
            if (candidates[j].name == name) return j;
        return std::nullopt;
    };
    const std::optional<std::size_t> baseline_index = index_of(report.baseline);

    std::vector<Entrant> opps = opponents;
    if (opps.empty()) {
        Entrant a = anchor_it->entrant;
        a.name = "anchor";
        opps.push_back(std::move(a));
    }
    for (const Entrant& o : opps) report.opponents.push_back(o.name);

    const std::vector<StageConfig> stages = config.stages.empty() ? defaultStages() : config.stages;
    std::vector<std::size_t> alive;
    for (std::size_t i = 0; i < candidates.size(); ++i)
        if (candidates[i].source != CandidateSource::File) alive.push_back(i);

    for (std::size_t s = 0; s < stages.size(); ++s) {
        const StageConfig& st = stages[s];
        const bool last = s + 1 == stages.size();
        if (last) {
            // The anchor, the baseline and the file candidates play the final stage.
            auto join = [&](std::size_t i) {
                if (std::find(alive.begin(), alive.end(), i) == alive.end()) alive.push_back(i);
            };
            if (anchor_it != candidates.end()) join(static_cast<std::size_t>(anchor_it - candidates.begin()));
            if (baseline_index) join(*baseline_index);
            for (std::size_t i = 0; i < candidates.size(); ++i)
                if (candidates[i].source == CandidateSource::File) join(i);
        }
        StageReport sr;
        sr.config = st;
        for (std::size_t i : alive) {
            const Candidate& c = candidates[i];
            std::function<void(const MatchupResult&, double)> progress;
            if (config.on_matchup)
                progress = [&](const MatchupResult& m, double seconds) {
                    config.on_matchup(MatchupProgress{st.name, st.agent, c.name, m, seconds});
                };
            CandidateResult r = evaluateEntrant(c.entrant, opps, runner, st.agent, st.pairs,
                                                config.base_seed, st.telemetry, progress);
            r.candidate = c.name;
            r.anchor = c.anchor;
            r.baseline = c.name == report.baseline;
            r.source = c.source;
            r.objective_final = c.build.objective_final;
            report.games += r.wins + r.losses + r.draws + r.timeouts + r.errors;
            report.errors += r.errors;
            sr.leaderboard.push_back(std::move(r));
        }
        rankStage(sr.leaderboard);
        const int k_all = static_cast<int>(sr.leaderboard.size());
        int keep = k_all;
        if (!last) {
            keep = st.keep > 0 ? st.keep : std::max(2, (k_all + 1) / 2);
            keep = std::min(keep, k_all);
        }
        alive.clear();
        for (int i = 0; i < keep; ++i) {
            const std::string& name = sr.leaderboard[static_cast<std::size_t>(i)].candidate;
            sr.advanced.push_back(name);
            if (const auto j = index_of(name)) alive.push_back(*j);
        }
        report.stages.push_back(std::move(sr));
        if (static_cast<double>(report.errors) > kMaxErrorRate * static_cast<double>(report.games)) {
            report.failed = true;
            report.failure = std::to_string(report.errors) + " of " + std::to_string(report.games) +
                             " games did not finish (more than " + pct(kMaxErrorRate) + ") by the end of " +
                             st.name;
            report.recommended = report.baseline;
            return report;
        }
    }

    // ── Verdicts on the final stage, against the baseline ─────────────────
    report.recommended = report.baseline;
    report.verdict = Verdict::KeepBaseline;
    if (report.stages.empty()) return report;
    const std::vector<CandidateResult>& fin = report.stages.back().leaderboard;
    const CandidateResult* base = nullptr;
    for (const CandidateResult& r : fin)
        if (r.baseline) base = &r;
    bool first = true;
    for (const CandidateResult& r : fin) {
        if (r.baseline) continue;
        FinalistVerdict v;
        v.candidate = r.candidate;
        if (base && base->scores.size() == r.scores.size()) {
            std::vector<int> d(r.scores.size());
            for (std::size_t i = 0; i < d.size(); ++i) d[i] = r.scores[i] - base->scores[i];
            v.paired = pairedDelta(d);
        }
        GateInput in;
        in.head_to_head = report.head_to_head;
        in.wins = r.wins;
        in.losses = r.losses;
        in.no_result = r.draws + r.timeouts + r.errors;  // an error is a game without a result
        in.p_base = base ? base->wr : 0.5;
        in.paired = v.paired;
        v.gate = promotionGate(in);
        if (v.gate.verdict == Verdict::Promote && report.verdict != Verdict::Promote) {
            report.verdict = Verdict::Promote;
            report.recommended = r.candidate;
        } else if (first && report.verdict != Verdict::Promote) {
            report.verdict = v.gate.verdict;
        }
        first = false;
        report.verdicts.push_back(std::move(v));
    }
    return report;
}

// ── Output ─────────────────────────────────────────────────────────────────

namespace {

const Candidate* findCandidate(const ReportContext& ctx, const std::string& name) {
    for (const Candidate& c : ctx.candidates)
        if (c.name == name) return &c;
    return nullptr;
}

std::set<std::string> sleeperSwapNames(const Candidate* c) {
    std::set<std::string> out;
    if (!c) return out;
    for (const DeckBuild::Swap& s : c->build.swaps)
        if (s.sleeper) out.insert(lowerCopy(s.in_name));
    for (const std::string& n : c->build.sleeper_picks) out.insert(lowerCopy(n));
    return out;
}

std::set<std::string> swappedInNames(const Candidate* c) {
    std::set<std::string> out;
    if (!c) return out;
    for (const DeckBuild::Swap& s : c->build.swaps) out.insert(lowerCopy(s.in_name));
    return out;
}

/// Telemetry rows for display: not low-sample first, then |delta_drawn_wr|
/// descending, then name.
std::vector<CardTelemetrySummary> orderedTelemetry(const CardDB& db, const CandidateResult& r) {
    std::vector<CardTelemetrySummary> rows = r.telemetry.summarize(db, true, false);
    std::stable_sort(rows.begin(), rows.end(), [](const CardTelemetrySummary& a, const CardTelemetrySummary& b) {
        if (a.derived.low_sample != b.derived.low_sample) return !a.derived.low_sample;
        const double da = std::fabs(a.derived.delta_drawn_wr), dbv = std::fabs(b.derived.delta_drawn_wr);
        if (da != dbv) return da > dbv;
        return a.name < b.name;
    });
    return rows;
}

}  // namespace

std::string formatReport(const CardDB& db, const ExplorerReport& report, const ReportContext& ctx) {
    std::ostringstream out;
    out << "Deck explorer: " << ctx.legend << "\n";
    out << "Legality date: " << ctx.legality_date << ". Region filter: " << ctx.region
        << ". Base seed: " << report.base_seed << ".\n";
    out << "Gauntlet: "
        << (report.head_to_head ? std::string("head-to-head vs anchor") : std::to_string(report.opponents.size()) + " opponent(s)");
    if (!report.head_to_head) {
        out << " [";
        for (std::size_t i = 0; i < report.opponents.size(); ++i)
            out << (i ? ", " : "") << report.opponents[i];
        out << "]";
    }
    out << "\n\nCandidates (" << ctx.candidates.size() << " after 40-card dedup):\n";
    for (const Candidate& c : ctx.candidates) {
        out << "  " << padRight(c.name, 14) << padRight(c.build.build_mode, 8) << " swaps "
            << padLeft(std::to_string(c.build.swaps.size()), 2) << "  sleeper copies "
            << padLeft(std::to_string(c.build.sleeper_copies), 2) << "  F "
            << fixed(c.build.objective_final, 3);
        if (!c.aliases.empty()) {
            out << "  (same 40 as:";
            for (const std::string& a : c.aliases) out << " " << a;
            out << ")";
        }
        out << "\n";
    }

    for (const StageReport& s : report.stages) {
        const int per_opp = s.config.pairs * 2;
        out << "\n" << s.config.name << " — agent " << s.config.agent << ", " << s.config.pairs
            << " pairs (" << per_opp << " games/opponent)" << (s.config.telemetry ? ", telemetry on" : "")
            << "\n";
        out << "  " << padRight("#", 3) << padRight("candidate", 14) << padLeft("W", 5) << padLeft("L", 5)
            << padLeft("T", 4) << padLeft("E", 4) << padLeft("WR", 8) << "  " << padRight("Wilson 95%", 17)
            << padLeft("F", 8) << "\n";
        int rank = 0;
        for (const CandidateResult& r : s.leaderboard) {
            ++rank;
            const bool adv = std::find(s.advanced.begin(), s.advanced.end(), r.candidate) != s.advanced.end();
            out << "  " << padRight(std::to_string(rank), 3) << padRight(r.candidate, 14)
                << padLeft(std::to_string(r.wins), 5) << padLeft(std::to_string(r.losses), 5)
                << padLeft(std::to_string(r.timeouts + r.draws), 4) << padLeft(std::to_string(r.errors), 4)
                << padLeft(pct(r.wr), 8) << "  "
                << padRight("[" + fixed(r.ci.low, 3) + ", " + fixed(r.ci.high, 3) + "]", 17)
                << padLeft(fixed(r.objective_final, 3), 8)
                << (adv && &s != &report.stages.back() ? "  -> advances" : "") << "\n";
        }
    }

    if (report.failed) out << "\nRun failed: " << report.failure << "\n";
    out << "\nPromotion gate (" << (report.head_to_head ? "head-to-head" : "gauntlet") << ", baseline "
        << (report.baseline.empty() ? std::string("none") : report.baseline) << "):\n";
    if (report.verdicts.empty()) out << "  no finalist other than the baseline\n";
    for (const FinalistVerdict& v : report.verdicts) {
        out << "  " << padRight(v.candidate, 14) << padRight(toString(v.gate.verdict), 14)
            << "WR " << pct(v.gate.p_cand) << "  Wilson low " << fixed(v.gate.ci.low, 3) << "  dWR "
            << signedPct(v.gate.delta_wr) << "  paired mean " << fixed(v.paired.mean, 3) << " low "
            << fixed(v.paired.low, 3) << "  — " << v.gate.reason << "\n";
    }
    out << "Verdict: " << toString(report.verdict) << ". Recommended: " << report.recommended << "\n";

    for (const StageReport& s : report.stages) {
        if (!s.config.telemetry) continue;
        for (const CandidateResult& r : s.leaderboard) {
            if (!r.has_telemetry) continue;
            const Candidate* c = findCandidate(ctx, r.candidate);
            const std::set<std::string> sleepers = sleeperSwapNames(c);
            const std::set<std::string> swapped = swappedInNames(c);
            const std::vector<CardTelemetrySummary> rows = orderedTelemetry(db, r);
            out << "\nCard telemetry: " << r.candidate << " (" << s.config.name << ", "
                << r.telemetry.games(PlayerId::Player1).games << " games; * = low sample, S = sleeper swap-in, + = swap-in)\n";
            out << "  " << padRight("card", 34) << padLeft("deck", 6) << padLeft("drawn", 7)
                << padLeft("played", 7) << padLeft("dDrawnWR", 10) << padLeft("dPlayedWR", 11)
                << padLeft("stuck", 8) << padLeft("disc", 7) << padLeft("turn", 6) << "\n";
            int shown = 0;
            for (const CardTelemetrySummary& row : rows) {
                const bool sl = sleepers.count(row.name) > 0;
                const bool sw = swapped.count(row.name) > 0;
                if (shown >= ctx.telemetry_top && !sl && !sw) continue;
                ++shown;
                std::string tag = std::string(row.derived.low_sample ? "*" : " ") + (sl ? "S" : (sw ? "+" : " "));
                out << "  " << padRight(tag + " " + row.printed_name, 34)
                    << padLeft(std::to_string(row.stats.games_in_deck), 6)
                    << padLeft(std::to_string(row.stats.games_drawn), 7)
                    << padLeft(std::to_string(row.stats.games_played), 7)
                    << padLeft(signedPct(row.derived.delta_drawn_wr), 10)
                    << padLeft(signedPct(row.derived.delta_played_wr), 11)
                    << padLeft(pct(row.derived.stuck_rate), 8)
                    << padLeft(fixed(row.derived.avg_discount_realized, 2), 7)
                    << padLeft(fixed(row.derived.avg_turn_played, 1), 6) << "\n";
            }
        }
    }
    return out.str();
}

std::string reportJson(const CardDB& db, const ExplorerReport& report, const ReportContext& ctx,
                       int indent) {
    using nlohmann::json;
    auto wilsonJson = [](const WilsonInterval& w) {
        return json{{"low", w.low}, {"high", w.high}, {"center", w.center}};
    };
    json j;
    j["legend"] = ctx.legend;
    j["legality_date"] = ctx.legality_date;
    j["region"] = ctx.region;
    j["base_seed"] = report.base_seed;
    j["head_to_head"] = report.head_to_head;
    j["opponents"] = report.opponents;
    json cands = json::array();
    for (const Candidate& c : ctx.candidates) {
        json swaps = json::array();
        for (const DeckBuild::Swap& s : c.build.swaps)
            swaps.push_back({{"out", s.out_name}, {"in", s.in_name}, {"delta_f", s.delta_f},
                             {"efficiency", s.efficiency}, {"playrate", s.playrate}, {"sleeper", s.sleeper}});
        cands.push_back({{"name", c.name},
                         {"anchor", c.anchor},
                         {"source", toString(c.source)},
                         {"baseline", c.name == report.baseline},
                         {"aliases", c.aliases},
                         {"build_mode", c.build.build_mode},
                         {"swap_budget", c.spec.options.swap_budget},
                         {"max_sleeper_copies", c.spec.options.max_sleeper_copies},
                         {"sleeper_bonus", c.spec.options.sleeper_bonus},
                         {"archetype_index", c.build.archetype_index},
                         {"cluster_count", c.build.cluster_count},
                         {"objective_anchor", c.build.objective_anchor},
                         {"objective_final", c.build.objective_final},
                         {"sleeper_copies", c.build.sleeper_copies},
                         {"swaps", swaps},
                         {"list", c.build.list}});
    }
    j["candidates"] = cands;
    json stages = json::array();
    for (const StageReport& s : report.stages) {
        json board = json::array();
        for (const CandidateResult& r : s.leaderboard) {
            json m = json::array();
            for (const MatchupResult& x : r.matchups)
                m.push_back({{"opponent", x.opponent}, {"wins", x.wins}, {"losses", x.losses},
                             {"draws", x.draws}, {"timeouts", x.timeouts}, {"errors", x.errors},
                             {"scores", x.scores}});
            json row = {{"candidate", r.candidate}, {"anchor", r.anchor},       {"wins", r.wins},
                        {"baseline", r.baseline},   {"source", toString(r.source)},
                        {"errors", r.errors},
                        {"losses", r.losses},       {"draws", r.draws},         {"timeouts", r.timeouts},
                        {"wr", r.wr},               {"wilson95", wilsonJson(r.ci)},
                        {"timeout_rate", r.timeout_rate}, {"objective_final", r.objective_final},
                        {"matchups", m}};
            if (r.has_telemetry) {
                const Candidate* c = findCandidate(ctx, r.candidate);
                const std::set<std::string> sleepers = sleeperSwapNames(c);
                const std::set<std::string> swapped = swappedInNames(c);
                json cards = json::array();
                for (const CardTelemetrySummary& t : orderedTelemetry(db, r)) {
                    const CardTelemetryStats& st = t.stats;
                    const CardTelemetryDerived& d = t.derived;
                    cards.push_back({{"card", t.printed_name},
                                     {"games_in_deck", st.games_in_deck},
                                     {"games_in_opening_hand", st.games_in_opening_hand},
                                     {"games_drawn", st.games_drawn},
                                     {"games_played", st.games_played},
                                     {"games_stuck_in_hand", st.games_stuck_in_hand},
                                     {"wins_drawn", st.wins_drawn},
                                     {"losses_drawn", st.losses_drawn},
                                     {"wins_played", st.wins_played},
                                     {"losses_played", st.losses_played},
                                     {"total_plays", st.total_plays},
                                     {"free_plays", st.free_plays},
                                     {"delta_drawn_wr", d.delta_drawn_wr},
                                     {"delta_played_wr", d.delta_played_wr},
                                     {"stuck_rate", d.stuck_rate},
                                     {"avg_discount_realized", d.avg_discount_realized},
                                     {"avg_turn_played", d.avg_turn_played},
                                     {"low_sample", d.low_sample},
                                     {"sleeper_swap", sleepers.count(t.name) > 0},
                                     {"swapped_in", swapped.count(t.name) > 0}});
                }
                row["telemetry"] = cards;
            }
            board.push_back(row);
        }
        stages.push_back({{"name", s.config.name},
                          {"agent", s.config.agent},
                          {"pairs", s.config.pairs},
                          {"games_per_opponent", s.config.pairs * 2},
                          {"telemetry", s.config.telemetry},
                          {"leaderboard", board},
                          {"advanced", s.advanced}});
    }
    j["stages"] = stages;
    json verdicts = json::array();
    for (const FinalistVerdict& v : report.verdicts)
        verdicts.push_back({{"candidate", v.candidate},
                            {"verdict", toString(v.gate.verdict)},
                            {"reason", v.gate.reason},
                            {"decided", v.gate.decided},
                            {"p_cand", v.gate.p_cand},
                            {"wilson95", wilsonJson(v.gate.ci)},
                            {"timeout_rate", v.gate.timeout_rate},
                            {"delta_wr", v.gate.delta_wr},
                            {"paired_mean", v.paired.mean},
                            {"paired_se", v.paired.se},
                            {"paired_low", v.paired.low},
                            {"paired_n", v.paired.n}});
    j["verdicts"] = verdicts;
    j["verdict"] = toString(report.verdict);
    j["baseline"] = report.baseline;
    j["recommended"] = report.recommended;
    j["games"] = report.games;
    j["errors"] = report.errors;
    j["failed"] = report.failed;
    j["failure"] = report.failure;
    return j.dump(indent);
}

}  // namespace riftbound::explorer
