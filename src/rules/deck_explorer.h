#pragma once
/// @file deck_explorer.h
/// Deck explorer library (PR 3): candidate decks for a legend, a paired-seed
/// seat-swapped gauntlet over BatchRunner, successive halving across three
/// stages, Wilson 95% intervals, a paired-delta promotion gate, and per-card
/// telemetry summaries. tools/deck_explorer.cpp is the CLI over this; tests
/// link it directly (tests/test_deck_explorer.cpp).
///
/// Determinism: nothing here draws a random number. Every candidate in a
/// stage plays the same (opponent, seed, seat) schedule; seeds are
/// base_seed + pair. Rankings break ties by fixed keys (see rankStage).

#include "agents/agent_interface.h"
#include "core/card_db.h"
#include "engine/card_telemetry.h"
#include "engine/game_runner.h"
#include "rules/deck_builder.h"
#include "rules/deck_validator.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace riftbound {

class CardRegistry;

namespace explorer {

// ── Statistics ─────────────────────────────────────────────────────────────

/// z for a two-sided 95% interval.
inline constexpr double kWilsonZ = 1.959963984540054;

struct WilsonInterval {
    double low = 0.0;
    double high = 1.0;
    double center = 0.5;
};

/// Wilson score interval for `wins` successes in `n` decided games:
///   p = W/N, denom = 1 + z^2/N, center = (p + z^2/(2N)) / denom,
///   half = (z/denom) * sqrt(p(1-p)/N + z^2/(4N^2)).
/// N == 0 gives [0, 1] (center 0.5). Bounds are clamped to [0, 1].
WilsonInterval wilson95(int64_t wins, int64_t n);

/// Mean and normal-approximation lower bound of paired differences d_i:
///   se = stddev(d) / sqrt(n) (sample stddev, n-1), low = mean - 1.96 se.
/// n == 0: all zero. n == 1: stddev 0.
struct PairedDelta {
    int64_t n = 0;
    double mean = 0.0;
    double stddev = 0.0;
    double se = 0.0;
    double low = 0.0;
    double high = 0.0;
};
PairedDelta pairedDelta(const std::vector<int>& d);

// ── Promotion gate ─────────────────────────────────────────────────────────

enum class Verdict { Promote, Inconclusive, KeepBaseline };
const char* toString(Verdict v);

inline constexpr int64_t kGateMinDecided = 40;
inline constexpr double kGateMaxTimeoutRate = 0.10;
inline constexpr double kGateMinDeltaWr = 0.03;

struct GateInput {
    bool head_to_head = true;  // candidate vs the anchor; else vs an external gauntlet
    int64_t wins = 0;
    int64_t losses = 0;
    int64_t no_result = 0;     // timeouts + draws (games without a winner)
    double p_base = 0.5;       // gauntlet: the anchor's win rate on the same schedule
    PairedDelta paired;        // gauntlet: d_i = score(cand, i) - score(anchor, i)
};

struct GateResult {
    Verdict verdict = Verdict::KeepBaseline;
    std::string reason;
    int64_t decided = 0;
    double p_cand = 0.0;
    double timeout_rate = 0.0;
    WilsonInterval ci;
    double delta_wr = 0.0;     // p_cand - p_base (gauntlet), p_cand - 0.5 (head-to-head)
    double paired_low = 0.0;
};

/// PROMOTE needs N >= 40 decided games and a no-result rate <= 10%, then
/// head-to-head: wilson_low(W, N) > 0.50; gauntlet: delta_wr >= +0.03 and
/// paired_low > 0. Otherwise INCONCLUSIVE when p_cand > 0.50 (head-to-head)
/// or delta_wr > 0 (gauntlet), else KEEP_BASELINE.
GateResult promotionGate(const GateInput& in);

// ── Paired-seed schedule ───────────────────────────────────────────────────

struct ScheduledGame {
    int opponent = 0;
    int pair = 0;
    uint64_t seed = 0;       // base_seed + pair
    bool candidate_p1 = true;  // game A: candidate P1; game B: opponent P1
};

/// Opponent-major, then pair, then seat (A before B): 2 * pairs games per
/// opponent, each seed played once from each seat.
std::vector<ScheduledGame> pairedSchedule(int opponents, int pairs, uint64_t base_seed);

// ── Entrants and candidates ────────────────────────────────────────────────

/// A deck that plays: a candidate or a gauntlet opponent. `path` is a deck
/// list file on disk, needed by search agents (alpha/mcts) that rebuild the
/// game from files; random agents ignore it.
struct Entrant {
    std::string name;
    DeckSubmission deck;
    std::string path;
    std::string list_text;
};

struct CandidateSpec {
    std::string name;
    DeckBuildOptions options;
};

/// The eight explorer candidates (anchor first), from `base` (legend
/// options: roots, regions, weights, legality date):
///   anchor (ranked, budget 0), legacy, ranked_b3, ranked_b6,
///   sleeper_b4 (cap 4, bonus .35), sleeper_b6 (cap 6, bonus .35),
///   sleeper_agg (budget 8, cap 6, bonus .50), alt_archetype
///   (archetype 1, budget 6 when cluster_count >= 2; else budget 10).
std::vector<CandidateSpec> candidateSpecs(const DeckBuildOptions& base, int cluster_count);

struct Candidate {
    std::string name;
    std::vector<std::string> aliases;  // other specs that built the same 40 cards
    CandidateSpec spec;
    DeckBuild build;
    Entrant entrant;
    std::string multiset_key;
    bool anchor = false;
};

/// The 40-card multiset (39 main + champion) as a canonical key.
std::string multisetKey(const CardDB& db, const DeckSubmission& deck);

/// Builds the candidates for `legend` and drops duplicates by 40-card
/// multiset (the first spec wins; anchor is first so it is always kept).
std::vector<Candidate> generateCandidates(const CardDB& db, const std::string& legend,
                                          const DeckBuildOptions& base,
                                          const std::vector<std::string>& list_roots);

/// Deduplicate already-built candidates by multiset (exposed for tests).
std::vector<Candidate> dedupCandidates(std::vector<Candidate> built);

/// Writes each entrant's list to `dir/<name>.txt` and sets its path.
void writeEntrantLists(std::vector<Entrant*> entrants, const std::string& dir);

// ── Gauntlet ───────────────────────────────────────────────────────────────

/// Deck list files or directories (every *.txt below, sorted). Each list
/// must load and be legal on `legality_date` (else std::runtime_error).
std::vector<Entrant> loadGauntletFiles(const CardDB& db, const std::vector<std::string>& paths,
                                       int legality_date);

/// The top `top_n` legends by number of saved lists under `roots` that the
/// region filter keeps and that are legal on `legality_date`, each as its
/// ranked anchor (legalized cluster medoid, swap budget 0). Ties: by legend
/// name. Names are "meta:<legend>".
std::vector<Entrant> metaGauntlet(const CardDB& db, const std::vector<std::string>& roots,
                                  const std::vector<std::string>& regions, int legality_date,
                                  int top_n);

// ── Running games ──────────────────────────────────────────────────────────

/// Plays `games` games, p1 vs p2, seeds base_seed + i (i < games), with
/// `agent_spec` in both seats, into `out` (record_games is set by the
/// caller) and, when not null, `telemetry`.
class MatchRunner {
public:
    virtual ~MatchRunner() = default;
    virtual void play(const Entrant& p1, const Entrant& p2, int games, uint64_t base_seed,
                      const std::string& agent_spec, AggregateResults& out,
                      CardTelemetryCollector* telemetry) = 0;
};

using AgentFactory = std::function<std::unique_ptr<AgentInterface>(int seat, uint64_t game_seed)>;
/// Given (agent spec, p1 deck path, p2 deck path), an agent factory for
/// GameConfig, or an empty function for the specs riftbound_core plays on
/// its own (random, random-player[:pass=P]).
using AgentFactoryBuilder =
    std::function<AgentFactory(const std::string& spec, const std::string& p1_path,
                               const std::string& p2_path)>;

/// MatchRunner over BatchRunner (quiet; one batch per call).
class BatchMatchRunner : public MatchRunner {
public:
    BatchMatchRunner(const CardDB& db, const CardRegistry& registry, int threads,
                     AgentFactoryBuilder factories = {});
    void play(const Entrant& p1, const Entrant& p2, int games, uint64_t base_seed,
              const std::string& agent_spec, AggregateResults& out,
              CardTelemetryCollector* telemetry) override;

private:
    const CardDB& db_;
    const CardRegistry& registry_;
    int threads_;
    AgentFactoryBuilder factories_;
};

// ── Successive halving ─────────────────────────────────────────────────────

struct StageConfig {
    std::string name;
    std::string agent;
    int pairs = 10;
    bool telemetry = false;
    /// Survivors kept after this stage: 0 = max(2, ceil(K/2)) (stage 1),
    /// N > 0 = top N. The last stage keeps everyone it played.
    int keep = 0;
};

struct ExplorerConfig {
    uint64_t base_seed = 1;
    std::vector<StageConfig> stages;  // empty: defaultStages()
};

/// Stage 1 random-player:pass=0, 10 pairs, keep max(2, ceil(K/2));
/// stage 2 alpha:sims=25, 15 pairs, keep 2; stage 3 alpha:sims=50, 25 pairs,
/// telemetry on (top 2 + anchor).
std::vector<StageConfig> defaultStages();

struct MatchupResult {
    std::string opponent;
    int64_t wins = 0, losses = 0, draws = 0, timeouts = 0;
};

struct CandidateResult {
    std::string candidate;
    bool anchor = false;
    int64_t wins = 0, losses = 0, draws = 0, timeouts = 0;
    double wr = 0.0;           // wins / (wins + losses); 0 with no decided game
    WilsonInterval ci;
    double timeout_rate = 0.0; // (timeouts + draws) / games
    double objective_final = 0.0;
    std::vector<int> scores;   // per scheduled game: 1 win, 0 otherwise
    std::vector<MatchupResult> matchups;
    CardTelemetryCollector telemetry;  // candidate's cards, in seat Player1
    bool has_telemetry = false;
};

/// Sorts by (1) WR desc, (2) Wilson low desc, (3) timeout rate asc,
/// (4) objective_final desc, (5) name asc.
void rankStage(std::vector<CandidateResult>& results);

struct StageReport {
    StageConfig config;
    std::vector<CandidateResult> leaderboard;  // ranked
    std::vector<std::string> advanced;         // names kept for the next stage
};

struct FinalistVerdict {
    std::string candidate;
    GateResult gate;
    PairedDelta paired;
};

struct ExplorerReport {
    bool head_to_head = true;
    std::vector<std::string> opponents;
    uint64_t base_seed = 1;
    std::vector<StageReport> stages;
    std::vector<FinalistVerdict> verdicts;  // final-stage non-anchor candidates, ranked
    std::string recommended;                // promoted candidate, else the anchor
    Verdict verdict = Verdict::KeepBaseline;
};

/// Runs the stages. `opponents` empty: head-to-head against the anchor
/// candidate (which must be present). Candidates are evaluated in the order
/// given; the anchor joins the final stage when it did not survive.
ExplorerReport runSuccessiveHalving(const std::vector<Candidate>& candidates,
                                    const std::vector<Entrant>& opponents, MatchRunner& runner,
                                    const ExplorerConfig& config);

/// Evaluates one entrant against the opponents on the paired schedule
/// (exposed for tests).
CandidateResult evaluateEntrant(const Entrant& entrant, const std::vector<Entrant>& opponents,
                                MatchRunner& runner, const std::string& agent, int pairs,
                                uint64_t base_seed, bool telemetry);

// ── Output ─────────────────────────────────────────────────────────────────

struct ReportContext {
    std::string legend;
    std::vector<Candidate> candidates;
    int legality_date = CardDef::kRadianceBanListDate;
    std::string region = "ALL";
    int telemetry_top = 15;
};

/// A readable report: candidates, stage leaderboards, verdict, telemetry.
std::string formatReport(const CardDB& db, const ExplorerReport& report, const ReportContext& ctx);
/// The same as JSON text.
std::string reportJson(const CardDB& db, const ExplorerReport& report, const ReportContext& ctx,
                       int indent = 2);

}  // namespace explorer
}  // namespace riftbound
