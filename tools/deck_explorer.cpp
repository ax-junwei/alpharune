/// deck_explorer: candidate decks for a legend, evaluated by a successive-
/// halving gauntlet with paired-seed seat swaps (PR 3).
///
///   deck_explorer --legend "Kai'Sa, Daughter of the Void" [--region NA,EU]
///                 [--candidate FILE]... [--baseline NAME]
///                 [--legality-date 20261123] [--gauntlet anchor|meta[:N]|PATH[,PATH...]]
///                 [--threads N] [--seed 1]
///                 [--stage1-pairs 10] [--stage2-pairs 15] [--stage3-pairs 25]
///                 [--stage1-agent random-player:pass=0]
///                 [--stage2-agent alpha:sims=25 | --stage2-sims 25]
///                 [--stage2-select uct|puct|gumbel]
///                 [--stage3-agent alpha:sims=50 | --stage3-sims 50]
///                 [--json] [--out-deck FILE] [--out-dir DIR]
///
/// The library logic (statistics, schedule, candidates, stages, report) is in
/// src/rules/deck_explorer.{h,cpp}; this file parses flags and seats the
/// search agents (alpha / ismcts / mcts live outside riftbound_core).

#include "agents/mcts_agent.h"
#include "agents/random_agent.h"
#include "agents/random_player_agent.h"
#include "agents/search_agent_spec.h"
#include "openspiel/riftbound_game.h"
#include "rules/deck_builder.h"
#include "rules/deck_explorer.h"
#include "rules/region_filter.h"

#include "open_spiel/algorithms/mcts.h"

#include <unistd.h>

#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace riftbound;
using namespace riftbound::explorer;
namespace fs = std::filesystem;

namespace {

const char* kUsage =
    "Usage: deck_explorer --legend \"Champion, Title\" [options]\n"
    "       deck_explorer --candidate FILE [--candidate FILE]... --gauntlet meta[:N]|PATH [options]\n"
    "\n"
    "Builds up to 8 candidate decks for the legend (anchor, legacy, ranked_b3,\n"
    "ranked_b6, sleeper_b4, sleeper_b6, sleeper_agg, alt_archetype), drops\n"
    "duplicate 40-card lists, and runs a 3-stage successive-halving gauntlet\n"
    "with paired-seed seat swaps (every seed played from both seats against\n"
    "every opponent). Stage 3 collects per-card telemetry; a Wilson 95% /\n"
    "paired-delta gate decides PROMOTE / INCONCLUSIVE / KEEP_BASELINE.\n"
    "\n"
    "Every --candidate list joins the final stage without playing the earlier\n"
    "ones. The first is where the swap builds (ranked_b3 ... sleeper_agg)\n"
    "start instead of the cluster medoid, and the baseline the verdicts\n"
    "compare with unless --baseline names another candidate.\n"
    "\n"
    "One line per finished matchup goes to stderr (not with --json):\n"
    "  matchup | STAGE | AGENT | CANDIDATE | OPPONENT | W-L-D-T w-l-d-t | errors E | games G\n"
    "          | took Ss | elapsed Ss\n"
    "(elapsed counts from the start of stage 1). The run exits 1, after writing\n"
    "its report, when games the engine did not finish exceed 1% of the games\n"
    "played by the end of a stage.\n"
    "\n"
    "Options:\n"
    "  --legend NAME            target legend (required without --candidate;\n"
    "                           with it, taken from the first candidate)\n"
    "  --candidate FILE         a deck list to evaluate (repeatable); named by\n"
    "                           file stem, legal on --legality-date, of the\n"
    "                           legend; needs --gauntlet meta[:N] or deck files\n"
    "  --baseline NAME          the candidate the verdicts compare with (default:\n"
    "                           the first --candidate, else anchor; head-to-head\n"
    "                           takes only anchor)\n"
    "  --region CODES           ALL (default) or NA,EU,APAC,AU,ONLINE,UNKNOWN\n"
    "  --legality-date D        YYYYMMDD (default 20261123; 0 = today, UTC)\n"
    "  --gauntlet SPEC          anchor (default: head-to-head vs anchor),\n"
    "                           meta[:N] (top N legal post-ban legends, default 4),\n"
    "                           or deck list files / directories, comma-separated\n"
    "  --opponents SPEC         same as --gauntlet (with --candidate: required)\n"
    "  --list-root DIR          saved-list root (repeatable; default: discovered)\n"
    "  --threads N              worker threads per batch (default 1)\n"
    "  --seed S                 base seed, >= 1 (default 1): pair p uses seed S+p\n"
    "  --stage1-pairs N         default 10 (20 games per opponent)\n"
    "  --stage2-pairs N         default 15\n"
    "  --stage3-pairs N         default 25\n"
    "  --stage1-agent SPEC      default random-player:pass=0\n"
    "  --stage2-agent SPEC      default alpha:sims=25\n"
    "  --stage3-agent SPEC      default alpha:sims=50\n"
    "  --stage2-sims N          shorthand for --stage2-agent alpha:sims=N\n"
    "  --stage3-sims N          shorthand for --stage3-agent alpha:sims=N\n"
    "  --stage2-select SEL      uct|puct|gumbel (default uct). Appends\n"
    "                           select= to the stage-2 agent unless the spec\n"
    "                           already names one. Stage 3 is unchanged.\n"
    "  --telemetry-top N        telemetry rows per candidate in the table (default 15)\n"
    "  --json                   print the report as JSON instead of the table\n"
    "  --out-deck FILE          write the recommended deck list to FILE\n"
    "  --out-dir DIR            write candidates/, promoted/, recommended.txt,\n"
    "                           report.txt and report.json under DIR\n"
    "Agent specs: random, random-player[:pass=P], alpha[:sims=N], ismcts:sims=N,\n"
    "mcts:sims=N. alpha and ismcts also take ,world=sampled|perfect,\n"
    ",det=uniform|weighted (tournament-weighted worlds; det_region=NA+EU filters\n"
    "the lists), ,select=uct|puct|gumbel, ,c=X, the Gumbel keys, and (alpha)\n"
    ",model=PATH, e.g. --stage3-agent alpha:sims=50,det=weighted,select=gumbel.\n";

/// A search seat (agents/search_agent_spec.h, the same parser as the
/// riftbound binary): alpha[:sims=N][,world=..][,det=uniform|weighted],
/// ismcts:sims=N[,...], mcts:sims=N.
SearchAgentSpec parseSearchSpec(const std::string& s) { return parseSearchAgentSpec(s); }

/// model=PATH checkpoints, loaded once by checkAgentSpec at startup and
/// shared (read-only) by every game's seats.
std::map<std::string, std::shared_ptr<::open_spiel::algorithms::Evaluator>>& loadedModels() {
    static std::map<std::string, std::shared_ptr<::open_spiel::algorithms::Evaluator>> m;
    return m;
}

/// Validates every agent spec up front (a bad spec fails before any build),
/// and loads its model= checkpoint once (a bad checkpoint is a one-line
/// error before any game).
void checkAgentSpec(const std::string& s) {
    if (s == "random" || isRandomPlayerSpec(s)) return;
    const SearchAgentSpec spec = parseSearchSpec(s);
    if (!spec.model.empty() && !loadedModels().count(spec.model))
        loadedModels()[spec.model] = loadSearchAgentModel(spec);
}

AgentFactory buildFactory(const std::string& spec, const std::string& p1_path,
                          const std::string& p2_path) {
    if (spec == "random" || isRandomPlayerSpec(spec)) return {};  // GameRunner's own
    const SearchAgentSpec s = parseSearchSpec(spec);
    if (p1_path.empty() || p2_path.empty())
        throw std::runtime_error("search agent '" + spec + "' needs deck list files");
    std::shared_ptr<::open_spiel::algorithms::Evaluator> model;
    if (!s.model.empty()) {
        const auto it = loadedModels().find(s.model);
        if (it != loadedModels().end()) model = it->second;
    }
    return [s, p1_path, p2_path, model](int seat,
                                        uint64_t game_seed) -> std::unique_ptr<AgentInterface> {
        const uint64_t derived = game_seed * 2 + static_cast<uint64_t>(seat);
        return makeSearchAgent(s, p1_path, p2_path, "", game_seed, derived,
                               MatchFormat::BestOf1, model);
    };
}

std::vector<std::string> splitComma(const std::string& s) {
    std::vector<std::string> out;
    std::string cur;
    std::istringstream in(s);
    while (std::getline(in, cur, ','))
        if (!cur.empty()) out.push_back(cur);
    return out;
}

int toInt(const std::string& flag, const std::string& v) {
    std::size_t used = 0;
    int n = 0;
    try {
        n = std::stoi(v, &used);
    } catch (const std::exception&) {
        used = 0;
    }
    if (used == 0 || used != v.size()) throw std::invalid_argument(flag + " needs a whole number, got '" + v + "'");
    return n;
}

}  // namespace

int main(int argc, char** argv) {
    std::map<std::string, std::string> opt;
    std::vector<std::string> list_roots;
    std::vector<std::string> candidate_files;
    std::set<std::string> bool_flags = {"--json", "--help", "-h"};
    std::set<std::string> value_flags = {
        "--legend", "--region", "--legality-date", "--gauntlet", "--opponents", "--threads",
        "--seed", "--stage1-pairs", "--stage2-pairs", "--stage3-pairs", "--stage1-agent",
        "--stage2-agent", "--stage3-agent", "--stage2-sims", "--stage3-sims", "--stage2-select",
        "--out-deck",
        "--out-dir", "--list-root", "--telemetry-top", "--candidate", "--baseline"};
    try {
        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            std::string v;
            const auto eq = a.find('=');
            const bool inline_value = a.rfind("--", 0) == 0 && eq != std::string::npos;
            if (inline_value) {
                v = a.substr(eq + 1);
                a = a.substr(0, eq);
            }
            if (bool_flags.count(a)) {
                opt[a] = "1";
                continue;
            }
            if (!value_flags.count(a)) throw std::invalid_argument("unknown flag '" + a + "'");
            if (!inline_value) {
                if (i + 1 >= argc) throw std::invalid_argument(a + " needs a value");
                v = argv[++i];
            }
            if (a == "--list-root") list_roots.push_back(v);
            else if (a == "--candidate") candidate_files.push_back(v);
            else opt[a] = v;
        }
        if (opt.count("--help") || opt.count("-h")) {
            std::cout << kUsage;
            return 0;
        }
        if (!opt.count("--legend") && candidate_files.empty())
            throw std::invalid_argument("--legend is required without --candidate");
        const std::string g = opt.count("--gauntlet") ? opt["--gauntlet"]
                            : (opt.count("--opponents") ? opt["--opponents"] : "anchor");
        if (!candidate_files.empty() && (g == "anchor" || g.empty()))
            throw std::invalid_argument(
                "--candidate needs --gauntlet meta[:N] or deck files; head-to-head plays the anchor");
    } catch (const std::exception& e) {
        std::cerr << "deck_explorer: " << e.what() << "\n\n" << kUsage;
        return 2;
    }

    try {
        const openspiel::SharedCards& cards = openspiel::sharedCards();
        const CardDB& db = cards.db;
        const CardRegistry& registry = cards.registry;

        DeckBuildOptions base;
        if (opt.count("--region")) {
            const RegionFilter f = RegionFilter::parse(opt["--region"]);
            if (!f.all()) base.regions.assign(f.codes().begin(), f.codes().end());
        }
        if (opt.count("--legality-date")) base.legality_date = toInt("--legality-date", opt["--legality-date"]);
        if (base.legality_date == 0) base.legality_date = resolveLegalityDate(0);
        if (list_roots.empty()) list_roots = discoverDeckListRoots();
        base.list_roots = list_roots;

        const std::vector<Candidate> files =
            loadCandidateFiles(db, candidate_files, opt.count("--legend") ? opt["--legend"] : std::string(),
                               base.legality_date);
        const std::string legend =
            opt.count("--legend") ? opt["--legend"] : legendListName(db, files.front().build.deck.legend);

        const int threads = opt.count("--threads") ? toInt("--threads", opt["--threads"]) : 1;
        const int seed = opt.count("--seed") ? toInt("--seed", opt["--seed"]) : 1;
        if (seed < 1) throw std::invalid_argument("--seed must be >= 1 (0 would mean random seeds)");

        std::vector<StageConfig> stages = defaultStages();
        auto setPairs = [&](int s, const char* flag) {
            if (opt.count(flag)) {
                stages[static_cast<std::size_t>(s)].pairs = toInt(flag, opt[flag]);
                if (stages[static_cast<std::size_t>(s)].pairs < 1)
                    throw std::invalid_argument(std::string(flag) + " must be >= 1");
            }
        };
        setPairs(0, "--stage1-pairs");
        setPairs(1, "--stage2-pairs");
        setPairs(2, "--stage3-pairs");
        if (opt.count("--stage2-sims")) stages[1].agent = "alpha:sims=" + std::to_string(toInt("--stage2-sims", opt["--stage2-sims"]));
        if (opt.count("--stage3-sims")) stages[2].agent = "alpha:sims=" + std::to_string(toInt("--stage3-sims", opt["--stage3-sims"]));
        if (opt.count("--stage1-agent")) stages[0].agent = opt["--stage1-agent"];
        if (opt.count("--stage2-agent")) stages[1].agent = opt["--stage2-agent"];
        if (opt.count("--stage3-agent")) stages[2].agent = opt["--stage3-agent"];
        if (opt.count("--stage2-select")) {
            const std::string sel = opt["--stage2-select"];
            if (sel != "uct" && sel != "puct" && sel != "gumbel")
                throw std::invalid_argument(
                    "--stage2-select must be uct, puct or gumbel, got '" + sel + "'");
            stages[1].agent = appendSearchSelect(stages[1].agent, sel);
        }
        for (const StageConfig& s : stages) checkAgentSpec(s.agent);

        const bool json = opt.count("--json") > 0;
        auto progress = [&](const std::string& line) {
            if (!json) std::cerr << line << "\n";
        };

        // ── Candidates ────────────────────────────────────────────────────
        progress("Building candidates for " + legend + "...");
        std::vector<Candidate> candidates = generateCandidates(db, legend, base, list_roots, files);
        const std::string gspec = opt.count("--gauntlet") ? opt["--gauntlet"]
                                : (opt.count("--opponents") ? opt["--opponents"] : "anchor");
        const bool head_to_head = gspec == "anchor" || gspec.empty();
        // A bad --baseline fails here, before the gauntlet is built.
        const std::string baseline =
            resolveBaseline(candidates, opt.count("--baseline") ? opt["--baseline"] : std::string(), head_to_head);

        // ── Gauntlet ──────────────────────────────────────────────────────
        std::vector<Entrant> opponents;
        if (head_to_head) {
            // head-to-head vs the anchor
        } else if (gspec == "meta" || gspec.rfind("meta:", 0) == 0) {
            const int n = gspec == "meta" ? 4 : toInt("--gauntlet meta:N", gspec.substr(5));
            progress("Building the meta gauntlet (top " + std::to_string(n) + " legends)...");
            opponents = metaGauntlet(db, list_roots, base.regions, base.legality_date, n);
            if (opponents.empty()) throw std::runtime_error("no legal meta decks for the gauntlet");
        } else {
            opponents = loadGauntletFiles(db, splitComma(gspec), base.legality_date);
        }

        // ── Deck files for the search agents ──────────────────────────────
        const bool keep_files = opt.count("--out-dir") > 0;
        const fs::path work = keep_files ? fs::path(opt["--out-dir"])
                                         : fs::temp_directory_path() / ("deck_explorer_" + std::to_string(::getpid()));
        std::vector<Entrant*> to_write;
        for (Candidate& c : candidates) to_write.push_back(&c.entrant);
        std::vector<Entrant*> gauntlet_write;
        for (Entrant& o : opponents)
            if (o.path.empty()) gauntlet_write.push_back(&o);
        writeEntrantLists(to_write, (work / "candidates").string());
        if (!gauntlet_write.empty()) writeEntrantLists(gauntlet_write, (work / "gauntlet").string());

        // ── Stages ────────────────────────────────────────────────────────
        BatchMatchRunner runner(db, registry, threads, buildFactory);
        ExplorerConfig cfg;
        cfg.base_seed = static_cast<uint64_t>(seed);
        cfg.stages = stages;
        cfg.baseline = baseline;
        const auto stages_start = std::chrono::steady_clock::now();
        cfg.on_matchup = [&](const MatchupProgress& p) {
            const MatchupResult& m = p.result;
            const double elapsed =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - stages_start).count();
            std::ostringstream line;
            line << std::fixed << std::setprecision(1) << "matchup | " << p.stage << " | " << p.agent << " | "
                 << p.candidate << " | " << m.opponent << " | W-L-D-T " << m.wins << "-" << m.losses << "-"
                 << m.draws << "-" << m.timeouts << " | errors " << m.errors << " | games "
                 << (m.wins + m.losses + m.draws + m.timeouts + m.errors) << " | took " << p.seconds
                 << "s | elapsed " << elapsed << "s";
            progress(line.str());
        };
        progress("Running " + std::to_string(stages.size()) + " stages over " +
                 std::to_string(candidates.size()) + " candidate(s)...");
        const ExplorerReport report = runSuccessiveHalving(candidates, opponents, runner, cfg);

        ReportContext ctx;
        ctx.legend = legend;
        ctx.candidates = candidates;
        ctx.legality_date = base.legality_date;
        ctx.region = RegionFilter::fromCodes(base.regions).describe();
        if (opt.count("--telemetry-top")) ctx.telemetry_top = toInt("--telemetry-top", opt["--telemetry-top"]);
        const std::string table = formatReport(db, report, ctx);
        const std::string json_text = reportJson(db, report, ctx);
        std::cout << (json ? json_text + "\n" : table);

        // A failed run recommends nothing: its report says why it stopped.
        const Candidate* rec = nullptr;
        for (const Candidate& c : candidates)
            if (!report.failed && c.name == report.recommended) rec = &c;
        if (opt.count("--out-deck") && rec) {
            std::ofstream out(opt["--out-deck"]);
            if (!out) throw std::runtime_error("cannot write " + opt["--out-deck"]);
            out << rec->build.list;
        }
        if (keep_files) {
            // A reused --out-dir keeps nothing a previous run recommended.
            std::error_code ec;
            fs::remove(work / "recommended.txt", ec);
            fs::remove_all(work / "promoted", ec);
            fs::create_directories(work / "promoted");
            for (const FinalistVerdict& v : report.verdicts) {
                if (v.gate.verdict != Verdict::Promote) continue;
                for (const Candidate& c : candidates)
                    if (c.name == v.candidate) std::ofstream(work / "promoted" / (c.name + ".txt")) << c.build.list;
            }
            if (rec) std::ofstream(work / "recommended.txt") << rec->build.list;
            std::ofstream(work / "report.txt") << table;
            std::ofstream(work / "report.json") << json_text << "\n";
        } else {
            std::error_code ec;
            fs::remove_all(work, ec);
        }
        if (report.failed) {
            std::cerr << "deck_explorer: " << report.failure << "\n";
            return 1;
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "deck_explorer: " << e.what() << "\n";
        return 1;
    }
}
