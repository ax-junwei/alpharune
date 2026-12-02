#pragma once
/// @file self_play_game.h
/// One honest V3 self-play game, without LibTorch: the search, the worlds it
/// searches and the tuples it records. `runSelfPlayV3` (self_play.h) wraps
/// it with the V3 evaluator; tests run it with the heuristic evaluator.
///
/// Every decision is searched by the information-set search shared with the
/// `alpha` / `ismcts` agents (agents/ismcts_search.h). The default rule is
/// PUCT with Dirichlet root noise; `select=gumbel` is opt-in (Gumbel
/// AlphaZero, Sequential Halving at the root, Dirichlet off). Its worlds are
/// drawn by a `WorldSampler` from what the deciding player knows
/// (`world=sampled`, the default), from the tournament-weighted prior
/// (`det=weighted`, the default for V3 self-play; agents/deck_prior.h) or a
/// uniform legal deck (`det=uniform`). The search never reads a card the
/// deciding player cannot see, so neither does the policy target it
/// produces. `world=perfect` searches copies of the real game instead: a
/// debug / ablation switch only (it trains on hidden cards).
///
/// One tuple per decision:
///   flat_state         extractStateFeatures(state, acting player): the
///                      observer-only feature vector (FeatureExtractorZeroLeak).
///   legal_actions      the live position's legal action ids, ascending.
///   policy_over_legal  the search policy target, aligned to legal_actions
///                      (options with one id are summed): root visits
///                      pi_a = N(a) / sum_b N(b) by default, or Gumbel pi'
///                      (SearchSummary::improved_policy) when
///                      policy_target=improved.
///   value              returns[acting player] at the end of the game.
/// The move under PUCT is drawn from the visits with the temperature
/// schedule (`temperature` until decision `temperature_drop_at_decision`,
/// then the most visited action). Under Gumbel, `gumbel_act=sh` (the
/// default) plays the Sequential-Halving final action (`summary.chosen`)
/// with no temperature; `gumbel_act=temperature` samples pi' instead. If
/// the search leaves chosen = -1 (no world offered a searchable option) or
/// the decision was not searched, the target is uniform over the legal
/// actions at the real state. The move under Gumbel with gumbel_act=sh is
/// then a uniform integer draw over those legal actions, using the game
/// rng. Under PUCT (and under Gumbel with gumbel_act=temperature) the same
/// uniform target is then run through the temperature schedule: a
/// uniform_real draw over equal weights before the drop, and the first
/// legal action (first among equals) after the drop.

#include "agents/determinizer_mode.h"
#include "agents/ismcts_search.h"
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

/// The search policy target recorded in each tuple (already resolved:
/// config "auto" becomes Improved under Gumbel and Visits otherwise).
enum class PolicyTarget { Visits, Improved };

/// How a Gumbel self-play decision picks the move to play.
enum class GumbelAct { SH, Temperature };

/// "sampled" / "perfect".
const char* toString(SelfPlayWorld world);
/// "sampled" / "perfect"; throws std::invalid_argument otherwise.
SelfPlayWorld parseSelfPlayWorld(const std::string& text);
/// "weighted" / "uniform"; throws std::invalid_argument otherwise.
DeterminizerMode parseDeterminizerMode(const std::string& text);

/// "visits" / "improved".
const char* toString(PolicyTarget target);
/// "visits" / "improved"; throws std::invalid_argument otherwise.
PolicyTarget parsePolicyTarget(const std::string& text);
/// "auto" | "visits" | "improved" resolved against `select`.
/// Throws std::invalid_argument on a bad string, or if "improved" is
/// asked of a non-Gumbel search.
PolicyTarget resolvePolicyTarget(SelectionPolicy select, const std::string& text);
/// training.mcts.policy_mask: "auto" is on exactly under select=gumbel;
/// "on" / "off" force it. Throws std::invalid_argument otherwise.
bool resolvePolicyMask(SelectionPolicy select, const std::string& text);

/// "sh" / "temperature".
const char* toString(GumbelAct act);
/// "sh" / "temperature"; throws std::invalid_argument otherwise.
GumbelAct parseGumbelAct(const std::string& text);

struct SelfPlayConfig {
    int num_games = 1;
    int mcts_sims = 50;
    int max_decisions = 600;
    /// PUCT's c_puct (also used by GumbelNonRoot::Puct).
    double uct_c = 1.4;
    double dirichlet_alpha = 0.3;
    double dirichlet_fraction = 0.25;
    double temperature = 1.0;
    int temperature_drop_at_decision = 30;
    /// False: heuristic value, uniform prior (bootstrap). True: V3.
    /// Either way the same determinized search (`select`).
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

    /// Search rule. Default PUCT (unchanged). Gumbel is opt-in.
    SelectionPolicy select = SelectionPolicy::PUCT;
    /// 0 = auto, min(16, max(1, sims/2)), capped at |U| (JT Q1).
    int gumbel_m = 0;
    double gumbel_c_visit = 50.0;
    double gumbel_c_scale = 1.0;
    /// Self-play keeps noise on (JT Q6). Agent seats default to 0 in PR C.
    double gumbel_scale = 1.0;
    GumbelNonRoot gumbel_nonroot = GumbelNonRoot::Deterministic;
    PolicyTarget policy_target = PolicyTarget::Visits;
    GumbelAct gumbel_act = GumbelAct::SH;
    /// S2: mark forced / unsearched / chosen=-1 tuples `skip_policy` (the
    /// trainer drops their policy loss when its mask is on). Off (default)
    /// leaves every tuple unmarked, as before S2. resolvePolicyMask turns
    /// it on under Gumbel.
    bool mask_uniform_policy = false;
};

/// Index into `legal` of live option `chosen`, or `legal.size()` if `chosen`
/// is out of range or its action id is not legal (including chosen = -1).
size_t legalIndexOfLiveChoice(int chosen,
                              const std::vector<int>& live_action_ids,
                              const std::vector<::open_spiel::Action>& legal);

/// `mass` (already aligned to the legal list) renormalised to a policy;
/// uniform over the legal list if the sum is 0 or not finite.
std::vector<float> policyFromMass(const std::vector<double>& mass);

/// The legal-list index self-play plays for one decision.
///
/// Under Gumbel with gumbel_act=sh, a searched decision with a valid
/// `summary.chosen` plays that live option. If the decision was not
/// searched, or chosen is -1 (no world offered a searchable option), the
/// pick is a uniform integer draw, using `rng` (the game rng), over the
/// legal actions at the real state. Under PUCT, or Gumbel with
/// gumbel_act=temperature, the existing temperature schedule is applied
/// to `mass` (visits or pi'): uniform_real over the (equal, if unsearched)
/// weights before the drop, first among equals after it.
size_t pickSelfPlayAction(const SelfPlayConfig& cfg, bool searched,
                          const SearchSummary& summary,
                          const std::vector<int>& live_action_ids,
                          const std::vector<::open_spiel::Action>& legal,
                          const std::vector<double>& mass, int decision_index,
                          std::mt19937& rng);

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
    /// Tuples whose policy target is the uniform fallback (skip_policy).
    int64_t uniform_target_tuples = 0;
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
