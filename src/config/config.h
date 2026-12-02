#pragma once
/// @file config.h
/// Training config for the V3 self-play loop. Parsed from the JSON files
/// under configs/. Play mode is not part of this restoration.

#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace riftbound::config {

enum class Mode { Train };

struct OptimizerConfig {
    double lr = 0.001;
    double weight_decay = 0.0;
    double grad_clip = 0.0;
};

struct MctsConfig {
    double uct_c = 1.4;
    double dirichlet_alpha = 0.3;
    double dirichlet_fraction = 0.25;
    double temperature = 1.0;
    int temperature_drop_at_decision = 30;
    /// V3 self-play's worlds (training/self_play_game.h): "sampled" (drawn
    /// from what the acting player knows) or "perfect" (debug / ablation).
    std::string world = "sampled";
    /// How a sampled world draws the opponent's unseen cards: "weighted"
    /// (tournament lists, the default) or "uniform".
    std::string det = "weighted";
    /// RegionFilter spec of the weighted prior's tournament lists.
    std::string det_region = "ALL";
    /// Verify every sampled world (also RIFTBOUND_ISMCTS_CHECK_WORLDS=1).
    bool check_worlds = false;
    /// Self-play search rule: "puct" (default) or "gumbel". "uct" is rejected
    /// for self-play (it never reads the net prior).
    std::string select = "puct";
    /// 0 = auto, min(16, max(1, sims/2)), capped at |U| (JT Q1).
    /// No upper bound in validation: a value larger than sims or |U| is
    /// allowed (accepted in PR #58) and is capped at the root option
    /// count when the search runs.
    int gumbel_m = 0;
    /// 0 is allowed (with c_scale = 0, or on its own): pi' = softmax(logits)
    /// = the (split) prior. A useful ablation; not rejected.
    double gumbel_c_visit = 50.0;
    /// 0 is allowed: sigma = 0, so pi' = the (split) prior.
    double gumbel_c_scale = 1.0;
    /// Self-play keeps Gumbel noise on (JT Q6).
    double gumbel_scale = 1.0;
    std::string gumbel_nonroot = "deterministic";
    /// "sh" (default, Sequential-Halving final action, no temperature) or
    /// "temperature" (sample pi' with the existing schedule).
    std::string gumbel_act = "sh";
    /// "auto" (improved under Gumbel, visits otherwise), "visits", or
    /// "improved". "improved" requires select=gumbel.
    std::string policy_target = "auto";
    /// S2 policy mask: "auto" (default: on under select=gumbel, off
    /// otherwise), "on", or "off". When on, forced / unsearched /
    /// chosen=-1 tuples are left out of the policy loss and entropy, which
    /// are then normalized over the remaining rows. Off keeps the pre-S2
    /// loss exactly (mean over every row).
    std::string policy_mask = "auto";
};

struct ModelConfig {
    std::string kind = "v3";
    int trunk_hidden = 512;
    int trunk_blocks = 6;
    int policy_hidden = 256;
    int value_hidden = 128;
};

/// training.legality_date's default: the Radiance ban date (checked against
/// CardDef::kRadianceBanListDate in config.cpp).
inline constexpr int kDefaultTrainingLegalityDate = 20261123;

struct DeckPools {
    std::vector<std::string> self;
    std::vector<std::string> opponent;
};

struct AgentSpec {
    std::string kind = "mcts";
    std::optional<int> sims;
    // world / det / det_region / check_worlds / select / gumbel_* /
    // policy_target may also be written here; the parser merges them into
    // `TrainingConfig::mcts` (this block wins).
};

struct TrainingConfig {
    std::string legend;
    int iterations = 1;
    int games_per_iter = 1;
    int train_steps_per_iter = 0;
    int batch_size = 1;
    int replay_capacity = 1;
    double mirror_ratio = 0.5;
    std::string checkpoint_dir;
    int checkpoint_every_iter = 1;
    int keep_last_n = 0;
    int num_self_play_workers = 1;
    /// LibTorch intra-op threads per self-play worker (training/self_play.h):
    /// -1 auto (1 when train_device is "cpu", LibTorch's default otherwise),
    /// 0 LibTorch's default, n > 0 exactly n.
    int torch_threads_per_worker = -1;
    int max_decisions_per_game = 600;
    /// Constructed legality date (YYYYMMDD) of the run: the deck pools are
    /// validated on it and the weighted determinizer prior reads its
    /// tournament lists as of it, so a run does not follow the wall clock.
    /// Default: the Radiance ban date (CardDef::kRadianceBanListDate);
    /// 0 = the UTC calendar date at startup (resolved once).
    int legality_date = kDefaultTrainingLegalityDate;
    int bootstrap_iters = 0;
    int bootstrap_mcts_sims = 40;
    int bootstrap_iters_min = 0;
    double bootstrap_value_loss_threshold = 0.0;
    int start_iter = 0;
    std::optional<std::string> resume_checkpoint;
    AgentSpec self_play_agent;
    DeckPools deck_pools;
    std::vector<std::string> devices = {"cpu"};
    std::string train_device = "cpu";
    OptimizerConfig optimizer;
    MctsConfig mcts;
    ModelConfig model;
    /// When set, overrides the entropy-bonus schedule (0.02 in bootstrap,
    /// then a 10-iter decay). Unset + policy_target=improved ⇒ 0 (Q4).
    std::optional<double> entropy_coef;
};

struct Config {
    Mode mode = Mode::Train;
    int seed = 0;
    std::optional<std::string> root_dir;
    /// Accepted and ignored. Card data is compiled into the engine.
    std::string registry;
    std::optional<TrainingConfig> training;
};

class ConfigError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

Config parseConfig(const std::string& config_path);

/// True for 0 (today's UTC date) or a real calendar date YYYYMMDD in
/// 2000-01-01 .. 2099-12-31 (leap years counted). Inline: the LibTorch-free
/// deck legality test reads it without linking the config parser.
inline bool isValidLegalityDate(int yyyymmdd) {
    if (yyyymmdd == 0) return true;
    const int y = yyyymmdd / 10000, m = yyyymmdd / 100 % 100, d = yyyymmdd % 100;
    if (y < 2000 || y > 2099 || m < 1 || m > 12 || d < 1) return false;
    constexpr int kDays[] = {31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};
    const bool leap = (y % 4 == 0 && y % 100 != 0) || y % 400 == 0;
    return d <= kDays[m - 1] + (m == 2 && leap ? 1 : 0);
}

/// Throws ConfigError unless `m.world` is sampled|perfect, `m.det` is
/// weighted|uniform and `m.det_region` is a valid region spec; also unless
/// `m.select` is puct|gumbel (uct is rejected for self-play), the Gumbel
/// keys are in range, `gumbel_act` is sh|temperature, `gumbel_nonroot` is
/// deterministic|puct, and `policy_target` is auto|visits|improved
/// (improved requires select=gumbel). With `det_written` (det was set
/// explicitly), det=weighted together with world=perfect is rejected: a
/// perfect world draws nothing. (The default det=weighted is simply unused
/// with world=perfect.)
void validateSelfPlayWorld(const MctsConfig& m, bool det_written);

}  // namespace riftbound::config
