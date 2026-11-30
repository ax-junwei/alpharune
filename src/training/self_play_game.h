#pragma once
/// @file self_play_game.h
/// One honest V3 self-play game, without LibTorch: the search, the worlds it
/// searches and the tuples it records. `runSelfPlayV3` (self_play.h) wraps
/// it with the V3 evaluator; tests run it with the heuristic evaluator.
///
/// Every decision is searched by the information-set search shared with the
/// `alpha` / `ismcts` agents (agents/ismcts_search.h), with PUCT selection
/// and Dirichlet root noise. Its worlds are drawn by a `WorldSampler` from
/// what the deciding player knows (`world=sampled`, the default), from the
/// tournament-weighted prior (`det=weighted`, the default for V3 self-play;
/// agents/deck_prior.h) or a uniform legal deck (`det=uniform`). The search
/// never reads a card the deciding player cannot see, so neither does the
/// policy target it produces. `world=perfect` searches copies of the real
/// game instead: a debug / ablation switch only (it trains on hidden cards).
///
/// One tuple per decision:
///   flat_state         extractStateFeatures(state, acting player): the
///                      observer-only feature vector (FeatureExtractorZeroLeak).
///   legal_actions      the live position's legal action ids, ascending.
///   policy_over_legal  root visits pi_a = N(a) / sum_b N(b), aligned to
///                      legal_actions (options with one id are summed).
///   value              returns[acting player] at the end of the game.
/// The move played is drawn from the visits with the temperature schedule
/// (`temperature` until decision `temperature_drop_at_decision`, then the
/// most visited action).

#include "agents/determinizer_mode.h"
#include "training/replay_buffer.h"

#include <cstdint>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace open_spiel {
class Game;
namespace algorithms { class Evaluator; }
}  // namespace open_spiel

namespace riftbound {
class CardDB;
class WorldSampler;
}  // namespace riftbound

namespace riftbound::training {

/// What a self-play search's worlds are.
enum class SelfPlayWorld { Sampled, Perfect };

/// "sampled" / "perfect".
const char* toString(SelfPlayWorld world);
/// "sampled" / "perfect"; throws std::invalid_argument otherwise.
SelfPlayWorld parseSelfPlayWorld(const std::string& text);
/// "weighted" / "uniform"; throws std::invalid_argument otherwise.
DeterminizerMode parseDeterminizerMode(const std::string& text);

struct SelfPlayConfig {
    int num_games = 1;
    int mcts_sims = 50;
    int max_decisions = 600;
    /// PUCT's c_puct.
    double uct_c = 1.4;
    double dirichlet_alpha = 0.3;
    double dirichlet_fraction = 0.25;
    double temperature = 1.0;
    int temperature_drop_at_decision = 30;
    /// False: heuristic value, uniform prior (bootstrap). True: V3.
    /// Either way the same determinized PUCT search.
    bool use_model = true;
    bool verbose = false;

    /// Sampled (default): worlds drawn from what the deciding player knows.
    /// Perfect: the real game (debug / ablation only; `det` is not used).
    SelfPlayWorld world = SelfPlayWorld::Sampled;
    /// How a sampled world draws the opponent's unseen cards. Weighted is
    /// the default for V3 self-play; a legend with no tournament list falls
    /// back to the uniform draw.
    DeterminizerMode det = DeterminizerMode::Weighted;
    /// RegionFilter::parse spec of the tournament lists (det=weighted).
    std::string det_region = "ALL";
    /// Verify every sampled world against the deciding player's knowledge
    /// (WorldSampler::check). Also on when RIFTBOUND_ISMCTS_CHECK_WORLDS=1.
    bool check_worlds = false;
    /// The weighted prior's legality date (YYYYMMDD; 0 = today) and the
    /// roots of its tournament lists (empty = discoverDeckListRoots()).
    int det_legality_date = 0;
    std::vector<std::string> det_roots;
};

struct SelfPlayStats {
    int games_played = 0;
    int p1_wins = 0;
    int p2_wins = 0;
    int draws = 0;
    int64_t tuples_added = 0;
    int64_t total_decisions = 0;
    int exit_terminal = 0;
    int exit_cap = 0;
    int exit_stuck = 0;
    /// 0 terminal, 1 decision cap, 2 no legal actions. The last game.
    int last_exit_reason = 0;
    /// Decisions answered by a search (the rest had one option).
    int64_t searched_decisions = 0;
    /// Sampled worlds verified (check_worlds) and the ones that failed.
    int64_t worlds_checked = 0;
    int64_t world_check_violations = 0;
};

/// One game's record. `samples[i].value` is already backfilled.
struct SelfPlayGameRecord {
    std::vector<ReplaySample> samples;
    std::vector<int> acting_players;     // parallel to samples
    std::vector<int32_t> actions_played; // parallel to samples
    int decisions = 0;
    std::vector<double> returns;
    int exit_reason = 0;                 // as SelfPlayStats::last_exit_reason
    int64_t searched_decisions = 0;
    int64_t worlds_checked = 0;
    int64_t world_check_violations = 0;
    std::vector<std::string> world_check_problems;   // first few
};

/// Plays self-play games with one sampler: build one per worker thread. The
/// tournament prior it reads is the process-wide immutable index
/// (DeckPriorIndex::shared), so workers share the corpus and each keeps its
/// own posterior cache.
class SelfPlayWorker {
public:
    SelfPlayWorker(const CardDB& db, const SelfPlayConfig& cfg);
    ~SelfPlayWorker();
    SelfPlayWorker(const SelfPlayWorker&) = delete;
    SelfPlayWorker& operator=(const SelfPlayWorker&) = delete;

    /// One game of `game` (a riftbound game), searched with `evaluator`.
    /// Seeds come from `rng` only, so the same rng state plays the same game.
    SelfPlayGameRecord playGame(const ::open_spiel::Game& game,
                                std::shared_ptr<::open_spiel::algorithms::Evaluator> evaluator,
                                std::mt19937& rng) const;

    /// The determinizer its sampled worlds use (Uniform for world=perfect,
    /// and for det=weighted when no tournament list was read).
    DeterminizerMode determinizerMode() const;
    const SelfPlayConfig& config() const { return cfg_; }

private:
    SelfPlayConfig cfg_;
    std::unique_ptr<WorldSampler> sampler_;   // Sampled only
};

/// `playGame` for `cfg.num_games` games into `buffer`, with stats.
SelfPlayStats runSelfPlayGames(const ::open_spiel::Game& game,
                               std::shared_ptr<::open_spiel::algorithms::Evaluator> evaluator,
                               ReplayBuffer& buffer,
                               const SelfPlayConfig& cfg,
                               std::mt19937& rng);

}  // namespace riftbound::training
