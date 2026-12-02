#pragma once
/// @file ismcts_search.h
/// The information-set search shared by `IsMctsAgent` / `AlphaAgent`
/// (agents/mcts_agent.h) and V3 self-play (training/self_play_game.h).
///
/// The algorithm is OpenSpiel's `ISMCTSBot` (one world per simulation, tree
/// nodes keyed by what a player observes), reimplemented with ordered
/// containers so that a search is a function of its seed and of the worlds it
/// is handed (see ismcts_search.cpp for the differences). Two selection rules:
///
/// * `SelectionPolicy::UCT` — the default, and the only rule `IsMctsAgent`
///   uses: try every action once (in a shuffled order), then
///   Q(a) + c * sqrt(ln N / N(a)). The evaluator's prior is not read.
/// * `SelectionPolicy::PUCT` — AlphaZero-style, for V3 self-play: over the
///   actions L_w a world w offers at a node,
///       Q(a) + c * P~(a) * sqrt(sum_{b in L_w} N(b) + 1) / (1 + N(a))
///   with Q(a) = return_sum(a) / N(a) (0 when unvisited) and P~ the node's
///   cached prior renormalised over L_w (uniform over L_w when that sum is 0).
///   A node's prior is read once, when it is expanded, from the same
///   evaluator call that scores it (`evaluateAndPrior`).
///
/// * `SelectionPolicy::Gumbel` — Gumbel AlphaZero (Danihelka et al., ICLR
///   2022; DeepMind mctx), opt-in, for low budgets. At the root, ONCE per
///   decision on the first world (where PUCT takes its prior): the root
///   prior over U = E ∪ O (below), logits log(P / k) with k the options of U
///   sharing a world_0 action id, and one Gumbel g per option of U in
///   ascending live index from the search RNG (`gumbelFromBits(rng())`, even
///   when gumbel_scale = 0). The top m by g + logit are the candidates;
///   simulation k serves the candidate the Sequential-Halving schedule
///   (`gumbel::consideredVisitSequence(m, sims)`) names: argmax of
///   g + logit + sigma(q_hat) among candidates with N == schedule[k] that
///   this world offers (matched against its UNFILTERED legal intents). No
///   such candidate: a lagging survivor of the phase (in the frozen
///   top-S(t) set, with N < t) is served first — the set is the previous
///   phase's survivors, shrunk to the top-S by score at the cut, so an
///   eliminated option cannot come back after a later score flip;
///   otherwise the best one still in the halving (N >= schedule[k],
///   fewest visits first) is reassigned;
///   none at all: the simulation is a
///   miss (consumed, no visit). The schedule index k is the number of root
///   visits so far (a miss does not advance it), the same as mctx. Exactly
///   `max_simulations` worlds per decision.
///   The move is the halving's final action: argmax g + logit + sigma(q_hat)
///   among the most-visited candidates (no RNG). Below the root
///   (`GumbelNonRoot::Deterministic`): argmax pi'(a) - N(a) / (1 + sum N)
///   with pi' = softmax(log P~ + sigma(q_hat)) over L_w, ties to the lowest
///   id, no RNG; `GumbelNonRoot::Puct` uses PUCT there (ablation). q_hat is
///   the completed Q (v_mix for unvisited actions, the node's expansion value
///   as v_hat) min-max rescaled over the node's actions, and
///   sigma = (c_visit + max N) * c_scale * q_hat. Dirichlet noise must be off
///   (the constructor throws otherwise). RNG draws per decision with sampled
///   worlds: 2 * max_simulations (the worlds) + |U| (the Gumbel vector);
///   perfect worlds: |U|.
///
/// **Zero leakage.** The search only ever reads worlds from `make_world`. With
/// a sampled-world maker (`DeterminizedWorlds`) every world is drawn from what
/// the deciding player knows, so the root prior — evaluated once, on the
/// FIRST world of the search, never on the real position — and every node
/// below are functions of that player's information and of the seed. With
/// sampled worlds every node is keyed by what the ROOT's player observes
/// (single-observer ISMCTS, `root_player_keys = true`).
///
/// **Root prior fill (PUCT, Gumbel).** The root prior covers U = E ∪ O, where E is
/// the eligible live options (those the first world judges worth
/// searching, or all of them when none is) and O the options the first
/// world offers. An option of U the first world does not offer, or that the
/// evaluator gives no positive prior, gets kRootPriorFill / |E ∪ O|
/// (kRootPriorFill = 0.05) next to the positive priors (normalised to sum to
/// 1), and the whole is renormalised; with no positive prior at all the
/// root prior is uniform over E ∪ O. A live option outside E ∪ O (offered
/// later only by the unfiltered fallback) is scored with that same fill.
/// Like the prior itself the fill is a function of the live options and of
/// the first world only.
///
/// **Dirichlet root noise (PUCT).** When `dirichlet_fraction > 0`,
/// `dirichlet_alpha > 0` and |E ∪ O| > 1, the root prior becomes
/// (1 - eps) P + eps * eta with eta ~ Dirichlet(alpha), drawn from the
/// search's own RNG (std::gamma_distribution(alpha, 1) per option of
/// E ∪ O, in ascending live-index order, normalised by the sum; a zero sum
/// leaves the prior unchanged).

#include "agents/search_summary.h"
#include "core/intent.h"
#include "core/types.h"

#include "open_spiel/algorithms/mcts.h"
#include "open_spiel/spiel.h"

#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace riftbound {

class CardRegistry;
class WorldSampler;
struct GameState;
namespace openspiel { class RiftboundState; }

/// The lines a search considers among `legal`: friendly-harm pruning
/// (searchCandidates), then the battlefield assignment filter. The engine's
/// list is not changed.
std::vector<Intent> linesWorthSearching(const GameState& state,
                                        const std::vector<Intent>& legal,
                                        const CardRegistry& cards);

enum class SelectionPolicy { UCT, PUCT, Gumbel };

/// "uct" / "puct" / "gumbel".
const char* toString(SelectionPolicy policy);
/// "uct" / "puct" / "gumbel"; throws std::invalid_argument otherwise.
SelectionPolicy parseSelectionPolicy(const std::string& text);

/// The Gumbel rule below the root: the paper's deterministic
/// pi' - N / (1 + sum N) (default), or PUCT (ablation).
enum class GumbelNonRoot { Deterministic, Puct };

/// "deterministic" / "puct".
const char* toString(GumbelNonRoot rule);
/// "deterministic" / "puct"; throws std::invalid_argument otherwise.
GumbelNonRoot parseGumbelNonRoot(const std::string& text);

/// A value and a prior from one evaluation of a position.
struct ValueAndPrior {
    std::vector<double> value;               // per player, like Evaluator::Evaluate
    ::open_spiel::ActionsAndProbs prior;     // like Evaluator::Prior
};

/// An evaluator that can score a position and give its prior in a single
/// pass (LibTorchEvaluatorV3: one forward of the net instead of two).
/// Implemented next to `open_spiel::algorithms::Evaluator` by multiple
/// inheritance; `evaluateAndPrior` finds it by dynamic_cast.
class CombinedEvaluator {
public:
    virtual ~CombinedEvaluator() = default;
    virtual ValueAndPrior EvaluateAndPrior(const ::open_spiel::State& state) = 0;
};

/// `CombinedEvaluator::EvaluateAndPrior` when `evaluator` implements it,
/// otherwise `Evaluate` then `Prior` (two calls).
ValueAndPrior evaluateAndPrior(::open_spiel::algorithms::Evaluator& evaluator,
                               const ::open_spiel::State& state);

/// Top-`S` of `pool` (or of `considered` when `pool` is empty) by `score`,
/// ties to the lower live index. Used to freeze Sequential-Halving
/// survivors at a cut so an eliminated candidate cannot be ranked back in.
std::vector<int> gumbelHalvingSurvivors(const std::vector<int>& considered,
                                        const std::vector<int>& pool, int S,
                                        const std::map<int, double>& score);

/// Catch-up pick among `survivors`: offered, N < `target`, fewest visits
/// then best score, ties to the lower index. Returns -1 if none qualify
/// (the simulation is not a catch-up).
int gumbelCatchUpCandidate(const std::vector<int>& survivors,
                           const std::map<int, ::open_spiel::Action>& offered,
                           const std::map<int, int>& visits, int target,
                           const std::map<int, double>& score);

struct IsMctsSearchOptions {
    SelectionPolicy policy = SelectionPolicy::UCT;
    /// The exploration constant: UCT's c, or PUCT's c_puct.
    double c = 2.0;
    int max_simulations = 50;
    /// Key every node by what the ROOT's player observes (single-observer
    /// ISMCTS) instead of by what the player to move observes. With sampled
    /// worlds the opponent's own observation names the cards each world drew
    /// for them, so keyed by it every opponent decision would be a new node
    /// in every world.
    bool root_player_keys = true;
    /// PUCT only (ignored under UCT; must be off under Gumbel): Dirichlet
    /// root noise.
    double dirichlet_alpha = 0.0;
    double dirichlet_fraction = 0.0;

    // Gumbel only (ignored by UCT/PUCT):
    /// Max considered root actions. 0 (default) = min(16, max(1, sims / 2));
    /// either way capped at |U| (`gumbelConsideredCount`).
    int gumbel_m = 0;
    /// sigma's visit offset and scale: (c_visit + max N) * c_scale * q_hat.
    double gumbel_c_visit = 50.0;
    double gumbel_c_scale = 1.0;
    /// Multiplier on g (0: no noise, a deterministic search; the draws are
    /// still taken).
    double gumbel_scale = 1.0;
    GumbelNonRoot gumbel_nonroot = GumbelNonRoot::Deterministic;
};

/// m before the |U| cap: `gumbel_m`, or min(16, max(1, sims / 2)) when it
/// is 0.
int gumbelConsideredLimit(const IsMctsSearchOptions& options);
/// The number of Gumbel candidates for a root of `num_options` options:
/// min(gumbelConsideredLimit(options), num_options).
int gumbelConsideredCount(const IsMctsSearchOptions& options, int num_options);

class IsMctsSearch {
public:
    /// Makes the world of one simulation, at the root's decision.
    using WorldMaker = std::function<std::unique_ptr<openspiel::RiftboundState>()>;

    IsMctsSearch(uint64_t seed,
                 std::shared_ptr<::open_spiel::algorithms::Evaluator> evaluator,
                 IsMctsSearchOptions options);
    /// UCT, as `IsMctsAgent` has always searched.
    IsMctsSearch(uint64_t seed,
                 std::shared_ptr<::open_spiel::algorithms::Evaluator> evaluator,
                 double uct_c, int max_simulations, bool root_player_keys);

    /// The search's RNG: it also draws the worlds (DeterminizedWorlds).
    std::mt19937_64& rng() { return rng_; }
    const IsMctsSearchOptions& options() const { return options_; }

    /// Search the decision whose options are `live_legal`, one world per
    /// simulation from `make_world`. Root visits / values / prior are per
    /// index into `live_legal`; `chosen` is `chooseMixedRootAction` on the
    /// visits (a caller with its own move rule, such as self-play's
    /// temperature, may ignore it).
    SearchSummary step(const WorldMaker& make_world, const std::vector<Intent>& live_legal);

private:
    using Key = std::pair<::open_spiel::Player, std::string>;
    struct Child {
        int visits = 0;
        double return_sum = 0.0;
    };
    struct Node {
        std::map<::open_spiel::Action, Child> children;   // ordered: see the .cpp
        std::map<::open_spiel::Action, double> prior;     // PUCT: cached at expansion
        int total_visits = kUnexpanded;
        /// The value for the player to move here, from the expansion's
        /// evaluateAndPrior (written whenever the prior is cached; read
        /// only by Gumbel's completed Q).
        double value_hat = 0.0;
    };
    static constexpr int kUnexpanded = -1;

    Key keyOf(const ::open_spiel::State& state) const;
    void simulateRoot(openspiel::RiftboundState& world, const std::vector<Intent>& live_legal);
    std::vector<double> simulate(::open_spiel::State& state);
    ::open_spiel::Action selectUct(const Node& node,
                                   const std::vector<::open_spiel::Action>& legal);
    ::open_spiel::Action selectPuct(const Node& node,
                                    const std::vector<::open_spiel::Action>& legal);
    ::open_spiel::Action selectGumbelNonRoot(const Node& node,
                                             const std::vector<::open_spiel::Action>& legal);
    void setRootPrior(openspiel::RiftboundState& world,
                      const std::map<int, ::open_spiel::Action>& offered,
                      const std::vector<int>& eligible);
    static std::vector<int> eligibleOf(const std::vector<char>& worth, bool any_worth);
    /// Root selection over this world's `offered` options (live index ->
    /// this world's action id); returns a live index.
    int selectRootPuct(const std::map<int, ::open_spiel::Action>& offered);
    int selectRootUct(const std::map<int, ::open_spiel::Action>& offered);
    /// Gumbel: logits, noise, candidates and schedule, once per decision.
    void setGumbelRoot(const std::map<int, ::open_spiel::Action>& offered);
    /// g + logit + sigma(q_hat) per option of U (ascending live index), from
    /// the current root statistics. Cached until a root visit changes the
    /// stats (a miss reuses the last scores).
    const std::map<int, double>& gumbelRootScores() const;
    /// Gumbel's candidate for this simulation among `offered_unfiltered`;
    /// -1 on a miss.
    int selectRootGumbel(const std::map<int, ::open_spiel::Action>& offered_unfiltered);
    void fillGumbelSummary(SearchSummary& out, size_t live_size) const;
    /// One root visit of live option `index` (this world's `action`): apply,
    /// descend, back up the root player's return.
    void backUpRoot(openspiel::RiftboundState& world, ::open_spiel::Action action, int index,
                    ::open_spiel::Player player);

    std::mt19937_64 rng_;
    std::shared_ptr<::open_spiel::algorithms::Evaluator> evaluator_;
    IsMctsSearchOptions options_;
    ::open_spiel::Player root_player_ = 0;
    std::map<Key, Node> nodes_;
    std::map<int, Child> root_;          // by index into the live legal list
    std::map<int, double> root_prior_;   // PUCT: by live index, after noise
    /// PUCT: the prior of a live option outside root_prior_ (one a later
    /// world offers through the unfiltered fallback), before noise.
    double root_prior_fill_ = 0.0;
    /// world_0's value for the root player (setRootPrior); Gumbel's v_hat.
    double root_value_hat_ = 0.0;
    // Gumbel, per decision (cleared in step):
    std::map<int, double> root_logit_;    // by live index over U
    std::map<int, double> root_gumbel_;   // by live index over U (x gumbel_scale)
    std::vector<int> considered_;         // live indices, Gumbel-top-m order
    std::vector<int> visit_sequence_;     // consideredVisitSequence(m, sims)
    bool gumbel_ready_ = false;
    /// Index into visit_sequence_: the number of root visits so far (a miss
    /// does not advance it), the same as mctx's schedule index.
    int sim_index_ = 0;
    /// Cached g + logit + sigma(q_hat) over U; invalidated after a root visit.
    mutable std::map<int, double> root_score_cache_;
    mutable bool root_score_valid_ = false;
    int sh_misses_ = 0;
    int sh_reassigned_ = 0;
    /// Frozen Sequential-Halving survivors of the current phase (size
    /// `sh_survivor_count_`). Reset in step; shrunk at a cut.
    std::vector<int> sh_survivors_;
    int sh_survivor_count_ = 0;
};

/// Makes the worlds of a search for one observer: copies of a root position
/// whose hidden information is redrawn by a `WorldSampler` (sampled worlds),
/// or exact copies (perfect worlds, `sampler == nullptr`; a benchmark /
/// ablation only, it sees the opponent's hand and both deck orders).
///
/// A sampled world takes two draws from the caller's RNG (the sampler's seed,
/// then the engine RNG reseed) — the same stream `IsMctsAgent` has always
/// used. With `check` on, every world is verified against the root
/// (`WorldSampler::check`).
class DeterminizedWorlds {
public:
    /// What a failed check does: throw std::logic_error (an agent), or count
    /// it and keep the first problems (a self-play recorder).
    enum class OnViolation { Throw, Count };

    explicit DeterminizedWorlds(const WorldSampler* sampler, bool check = false,
                                OnViolation on_violation = OnViolation::Throw);

    std::unique_ptr<openspiel::RiftboundState> make(const openspiel::RiftboundState& root,
                                                    PlayerId observer,
                                                    std::mt19937_64& rng);

    void setCheck(bool on) { check_ = on; }
    bool checking() const { return check_; }
    long checked() const { return checked_; }
    long violations() const { return violations_; }
    /// Up to 20 problem lines of failed checks (OnViolation::Count).
    const std::vector<std::string>& problems() const { return problems_; }

    /// True when the environment variable RIFTBOUND_ISMCTS_CHECK_WORLDS is set
    /// to anything but "" or "0".
    static bool checkWorldsFromEnv();

private:
    const WorldSampler* sampler_;
    bool check_;
    OnViolation on_violation_;
    long checked_ = 0;
    long violations_ = 0;
    std::vector<std::string> problems_;
};

} // namespace riftbound
