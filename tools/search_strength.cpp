/// search_strength: how strong a search agent is, against another agent, over
/// the deck lists of a directory (batch 5 item T3: the trainer's choice of a
/// policy teacher and its budget).
///
///   search_strength --a ismcts:100 --b random --games 200 --seed 1 --threads 3
///   search_strength --a alpha:sims=16,det=weighted,select=gumbel
///                   --b alpha:sims=16,det=weighted,select=puct --pairs 400 --seed 5001
///
/// Agents: the same specs as the riftbound binary (agents/search_agent_spec.h),
/// plus the aliases ismcts:N, mcts:N, and ismcts-perfect:N. random and
/// random-player are also accepted.
///
/// --games G: G games, agent A in seat 1 on even games and seat 2 on odd ones;
/// each game draws its own seed and deck pair (the original unpaired mode).
/// --pairs P: 2P games. Games 2p and 2p+1 are the same engine setup (same
/// seed; seat 1 plays deck i, seat 2 deck j) with the agents swapped, so
/// within a pair each agent plays both seats AND both decks (spec §5.3:
/// removes seat and deck-pair variance). Statistics are per pair: a pair
/// scores A's mean over its two games (0, ¼, ½, ¾ or 1) and counts only
/// when both games completed; the report gives pairs W-L-T, the mean pair
/// score with a paired 95% CI (mean ± 1.96·sd/√pairs), and Wilson's interval
/// on pairs won (ties as halves). The per-game line is still printed.
/// The engine still tosses the coin for the first player.
/// A draw counts half a win; an engine error is reported and left out of the
/// rate (and, under --pairs, drops its pair). The per-game interval is
/// Wilson's at 95%. Reports µs/sim (search wall time / simulations),
/// forwards (evaluator calls) per searched decision, sh_misses and
/// sh_reassigned.
///
/// A model=PATH seat loads its checkpoint once at startup (a bad path is a
/// one-line error and exit code 2 before any game) and shares it.

#include "agents/mcts_agent.h"
#include "agents/random_agent.h"
#include "agents/random_player_agent.h"
#include "agents/search_agent_spec.h"
#include "core/events.h"
#include "engine/game_engine.h"
#include "openspiel/riftbound_game.h"
#include "rules/deck_validator.h"
#include "tools/search_strength_stats.h"

#include "open_spiel/algorithms/mcts.h"

#include <limits>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace riftbound;
using riftbound::search_strength::gameLayout;
using riftbound::search_strength::GameScore;
using riftbound::search_strength::parseWholeNumber;
constexpr long long kMaxCount = std::numeric_limits<int>::max();
using riftbound::search_strength::summarizePairs;
using riftbound::search_strength::wilson;

namespace {

struct Built {
    std::unique_ptr<AgentInterface> agent;
    IsMctsAgent* ismcts = nullptr;
    AlphaAgent* alpha = nullptr;
};

using EvaluatorPtr = std::shared_ptr<::open_spiel::algorithms::Evaluator>;

Built build(const std::string& spec, const std::string& d1, const std::string& d2,
            uint64_t engine_seed, uint64_t agent_seed, MatchFormat format,
            const EvaluatorPtr& model) {
    Built out;
    if (spec == "random" || isRandomPlayerSpec(spec)) {
        if (spec == "random") out.agent = std::make_unique<RandomAgent>(agent_seed);
        else {
            const auto colon = spec.find(':');
            const double pass = parseRandomPlayerOptions(
                colon == std::string::npos ? std::string() : spec.substr(colon + 1));
            out.agent = std::make_unique<RandomPlayerAgent>(agent_seed, pass);
        }
        return out;
    }
    const SearchAgentSpec s = parseSearchAgentSpec(expandSearchAgentAlias(spec));
    out.agent = makeSearchAgent(s, d1, d2, "", engine_seed, agent_seed, format, model);
    out.ismcts = dynamic_cast<IsMctsAgent*>(out.agent.get());
    out.alpha = dynamic_cast<AlphaAgent*>(out.agent.get());
    return out;
}

/// Parses the spec and loads its model= checkpoint, if any (once; shared by
/// every game and thread).
EvaluatorPtr checkSpec(const std::string& spec) {
    if (spec == "random" || isRandomPlayerSpec(spec)) return nullptr;
    return loadSearchAgentModel(parseSearchAgentSpec(expandSearchAgentAlias(spec)));
}

const SearchSummary* lastOf(const Built& b) {
    if (b.ismcts) return &b.ismcts->lastSearch();
    if (b.alpha) return &b.alpha->lastSearch();
    return nullptr;
}
long callsOf(const Built& b) {
    if (b.ismcts) return b.ismcts->evaluatorCalls();
    if (b.alpha) return b.alpha->evaluatorCalls();
    return 0;
}

/// Times an agent's decisions and, for search seats, accumulates simulations,
/// evaluator calls, and Sequential-Halving miss / reassignment counts.
class Timed : public AgentInterface {
public:
    Timed(Built built) : built_(std::move(built)) {}
    Intent selectAction(const GameState& state, const std::vector<Intent>& legal) override {
        const long calls0 = callsOf(built_);
        const auto t0 = std::chrono::steady_clock::now();
        Intent out = built_.agent->selectAction(state, legal);
        if (legal.size() > 1) {
            seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            ++decisions;
            if (const SearchSummary* s = lastOf(built_)) {
                if (s->searched) {
                    ++searched;
                    simulations += s->simulations;
                    sh_misses += s->sh_misses;
                    sh_reassigned += s->sh_reassigned;
                    forwards += callsOf(built_) - calls0;
                }
            }
        }
        return out;
    }
    double seconds = 0;
    long decisions = 0;
    long searched = 0;
    long simulations = 0;
    long forwards = 0;
    long sh_misses = 0;
    long sh_reassigned = 0;
private:
    Built built_;
};

uint64_t mix(uint64_t x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

const char* kUsage =
    "Usage: search_strength --a SPEC --b SPEC [options]\n"
    "  --a SPEC --b SPEC     agents (riftbound specs, or ismcts:N / mcts:N /\n"
    "                        ismcts-perfect:N aliases). Default A ismcts:50, B random.\n"
    "  --games N             unpaired games (default 100). Each game has its own seed.\n"
    "  --pairs P             2P games; games 2p and 2p+1 share seed and decks and swap\n"
    "                        the agents (seats and decks); stats per completed pair.\n"
    "                        Mutually exclusive with --games.\n"
    "  --seed S              base seed (default 1)\n"
    "  --threads T           workers (default 3)\n"
    "  --deck-dir DIR        deck lists (default decks)\n"
    "  --game-mode MODE      match format (default BestOf1)\n";

}  // namespace

int main(int argc, char** argv) {
    std::string a_spec = "ismcts:50", b_spec = "random", deck_dir = "decks";
    int games = 100, pairs = 0, threads = 3;
    bool games_set = false, pairs_set = false;
    uint64_t seed = 1;
    MatchFormat format = MatchFormat::BestOf1;
    try {
        for (int i = 1; i < argc; ++i) {
            const std::string k = argv[i];
            auto next = [&]() -> std::string {
                if (i + 1 >= argc) throw std::invalid_argument(k + " needs a value");
                return argv[++i];
            };
            if (k == "--a") a_spec = next();
            else if (k == "--b") b_spec = next();
            else if (k == "--games") {
                games = static_cast<int>(parseWholeNumber(k, next(), 0, kMaxCount));
                games_set = true;
            } else if (k == "--pairs") {
                pairs = static_cast<int>(parseWholeNumber(k, next(), 0, kMaxCount));
                pairs_set = true;
            } else if (k == "--seed") {
                const long long v = parseWholeNumber(k, next());
                if (v < 0) throw std::invalid_argument("--seed must be >= 0");
                seed = static_cast<uint64_t>(v);
            } else if (k == "--threads") threads = static_cast<int>(parseWholeNumber(k, next(), 0, kMaxCount));
            else if (k == "--deck-dir") deck_dir = next();
            else if (k == "--game-mode") format = matchFormatFromString(next());
            else if (k == "--help" || k == "-h") { std::printf("%s", kUsage); return 0; }
            else throw std::invalid_argument("unknown flag " + k);
        }
        if (games_set && pairs_set)
            throw std::invalid_argument("--games and --pairs cannot be used together");
        if (pairs_set && pairs < 1) throw std::invalid_argument("--pairs must be >= 1");
        if (games < 1) throw std::invalid_argument("--games must be >= 1");
        if (threads < 1) throw std::invalid_argument("--threads must be >= 1");
    } catch (const std::exception& e) {
        std::cerr << "search_strength: " << e.what() << "\n" << kUsage;
        return 2;
    }
    EvaluatorPtr a_model, b_model;
    try {
        a_model = checkSpec(a_spec);
        b_model = checkSpec(b_spec);
    } catch (const std::exception& e) {
        std::cerr << "search_strength: " << e.what() << "\n";
        return 2;
    }

    const int n_games = pairs_set ? 2 * pairs : games;

    const auto& cards = openspiel::sharedCards();
    std::vector<std::string> paths;
    for (const auto& e : std::filesystem::directory_iterator(deck_dir))
        if (e.path().extension() == ".txt") paths.push_back(e.path().string());
    std::sort(paths.begin(), paths.end());
    std::vector<DeckSubmission> decks;
    for (const auto& p : paths) decks.push_back(DeckValidator::loadFromDeckList(p, cards.db));
    if (decks.size() < 2) { std::cerr << "need two deck lists\n"; return 2; }

    std::mutex m;
    double a_score = 0, a_seat1 = 0, a_first = 0;
    int done = 0, errors = 0, draws = 0, n_seat1 = 0, n_first = 0;
    double a_sec = 0, b_sec = 0;
    long a_dec = 0, b_dec = 0, a_searched = 0, b_searched = 0;
    long a_sims = 0, b_sims = 0, a_fwd = 0, b_fwd = 0;
    long a_miss = 0, b_miss = 0, a_re = 0, b_re = 0;
    std::vector<std::string> error_lines;
    std::vector<GameScore> per_game(static_cast<size_t>(n_games));
    std::atomic<int> next_game{0};
    const auto t0 = std::chrono::steady_clock::now();

    auto worker = [&] {
        for (int g = next_game++; g < n_games; g = next_game++) {
            const int unit = pairs_set ? g / 2 : g;
            const uint64_t gs = mix(seed * 1000003u + static_cast<uint64_t>(unit));
            const size_t i = gs % decks.size();
            size_t j = mix(gs) % (decks.size() - 1);
            if (j >= i) ++j;
            const auto layout = gameLayout(pairs_set, g, i, j);
            const bool a_first_seat = layout.a_in_seat1;
            const size_t d1 = layout.seat1_deck, d2 = layout.seat2_deck;
            const uint64_t engine_seed = gs & 0x7FFFFFFFu;
            std::unique_ptr<Timed> agent_a, agent_b;
            std::string error;
            try {
                agent_a = std::make_unique<Timed>(build(a_spec, paths[d1], paths[d2], engine_seed,
                                                        mix(gs + 1), format, a_model));
                agent_b = std::make_unique<Timed>(build(b_spec, paths[d1], paths[d2], engine_seed,
                                                        mix(gs + 2), format, b_model));
            } catch (const std::exception& e) {
                error = std::string("agent build: ") + e.what();
            }
            EventBus bus;
            GameEngine engine(cards.db, bus, cards.registry);
            engine.setMatchFormat(format);
            GameResult r;
            if (error.empty()) {
                try {
                    r = a_first_seat
                        ? engine.runGame(decks[d1], decks[d2], *agent_a, *agent_b, engine_seed)
                        : engine.runGame(decks[d1], decks[d2], *agent_b, *agent_a, engine_seed);
                    if (r.termination_reason == "engine_error") error = "engine_error";
                } catch (const std::exception& e) {
                    error = e.what();
                }
            }
            const PlayerId a_seat = a_first_seat ? PlayerId::Player1 : PlayerId::Player2;
            std::lock_guard<std::mutex> lock(m);
            if (!agent_a || !agent_b) {
                ++errors;
                if (error_lines.size() < 5)
                    error_lines.push_back("game " + std::to_string(g) + ": " + error);
                continue;
            }
            a_sec += agent_a->seconds; a_dec += agent_a->decisions;
            b_sec += agent_b->seconds; b_dec += agent_b->decisions;
            a_searched += agent_a->searched; b_searched += agent_b->searched;
            a_sims += agent_a->simulations; b_sims += agent_b->simulations;
            a_fwd += agent_a->forwards; b_fwd += agent_b->forwards;
            a_miss += agent_a->sh_misses; b_miss += agent_b->sh_misses;
            a_re += agent_a->sh_reassigned; b_re += agent_b->sh_reassigned;
            if (!error.empty()) {
                ++errors;
                if (error_lines.size() < 5)
                    error_lines.push_back("game " + std::to_string(g) + " (" + paths[d1] + " v " +
                                          paths[d2] + ", seed " + std::to_string(engine_seed) +
                                          "): " + error.substr(0, 300));
                continue;
            }
            ++done;
            double sc = r.winner == a_seat ? 1.0 : r.winner == PlayerId::None ? 0.5 : 0.0;
            per_game[static_cast<size_t>(g)] = {true, sc};
            if (r.winner == PlayerId::None) ++draws;
            a_score += sc;
            if (a_first_seat) { a_seat1 += sc; ++n_seat1; }
            if (engine.state().turn.starting_player == a_seat) { a_first += sc; ++n_first; }
        }
    };
    std::vector<std::thread> pool;
    for (int t = 0; t < std::max(1, threads); ++t) pool.emplace_back(worker);
    for (auto& t : pool) t.join();
    const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    const auto w = wilson(a_score, done);
    auto us_per_sim = [](double sec, long sims) { return sims ? (sec * 1e6) / sims : 0.0; };
    auto per_dec = [](long num, long den) { return den ? static_cast<double>(num) / den : 0.0; };
    std::printf("A=%s B=%s %s=%d decided=%d errors=%d draws=%d | A score %.1f/%d = %.3f "
                "[%.3f, %.3f] | A as seat 1 %.3f (n=%d), A going first %.3f (n=%d), "
                "A going second %.3f (n=%d) | µs/sim A %.1f B %.1f | forwards/decision "
                "A %.2f B %.2f | sh_misses A %ld (%.3f/dec) B %ld (%.3f/dec) | "
                "sh_reassigned A %ld (%.3f/dec) B %ld (%.3f/dec) | wall %.0fs\n",
                a_spec.c_str(), b_spec.c_str(),
                pairs_set ? "pairs" : "games", pairs_set ? pairs : games,
                done, errors, draws, a_score, done,
                done ? a_score / done : 0.0, w.lo, w.hi,
                n_seat1 ? a_seat1 / n_seat1 : 0.0, n_seat1,
                n_first ? a_first / n_first : 0.0, n_first,
                done - n_first ? (a_score - a_first) / (done - n_first) : 0.0, done - n_first,
                us_per_sim(a_sec, a_sims), us_per_sim(b_sec, b_sims),
                per_dec(a_fwd, a_searched), per_dec(b_fwd, b_searched),
                a_miss, per_dec(a_miss, a_searched), b_miss, per_dec(b_miss, b_searched),
                a_re, per_dec(a_re, a_searched), b_re, per_dec(b_re, b_searched), wall);
    if (pairs_set) {
        const auto ps = summarizePairs(per_game);
        std::printf("pairs: complete=%d incomplete=%d (dropped) | A pairs W-L-T %d-%d-%d | "
                    "A pair score %.3f, paired 95%% CI [%.3f, %.3f], delta vs 0.5 %+.3f | "
                    "Wilson on pairs won [%.3f, %.3f]\n",
                    ps.complete, ps.incomplete, ps.won, ps.lost, ps.tied, ps.mean, ps.ci.lo,
                    ps.ci.hi, ps.mean - 0.5, ps.wilson.lo, ps.wilson.hi);
    }
    for (const auto& l : error_lines) std::printf("  error: %s\n", l.c_str());
    return 0;
}
