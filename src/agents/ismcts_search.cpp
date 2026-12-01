#include "agents/ismcts_search.h"

#include "agents/battlefield_assignment.h"
#include "agents/determinizer.h"
#include "agents/friendly_harm.h"
#include "core/game_state.h"
#include "openspiel/action_vocab.h"
#include "openspiel/riftbound_game.h"
#include "openspiel/riftbound_state.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <stdexcept>

namespace riftbound {

/// Information-set MCTS: the algorithm of OpenSpiel's `ISMCTSBot`
/// (open_spiel/algorithms/is_mcts.cc) — a fresh world per simulation, nodes
/// keyed by (deciding player, ObservationString) — with these differences:
///
/// * A node's children are kept in ACTION ORDER (std::map). `ISMCTSBot` keeps
///   them in an absl::flat_hash_map and iterates it to build the tie-break
///   candidates of every selection step and the final policy; absl seeds every
///   table from an address, so the order was not a function of the bot's
///   seed and a seeded game differed from run to run (plans/09 item 9.E2).
///   Here every choice is a function of the seed and the position only
///   (IsMctsAgentTest.TheSameSeedsPlayTheSameGame).
/// * The root is one node whose children are the options of the LIVE
///   decision (by index into its legal list), found in each world by Intent
///   equality. A world's action id for an option can name a card the world
///   drew (a prompt's object is keyed by its card), and its observation key
///   carries the offered ids; keyed like any other node the root would split
///   into one node per world.
/// * With sampled worlds, every node is keyed by what the ROOT's player
///   observes (single-observer ISMCTS), not by what the player to move
///   observes: the opponent's own observation names the cards each world drew
///   for them, so every opponent decision would be a new node in every world.
///   (Measured: keyed that way, honest ISMCTS-50 won 6 of 20 against random
///   where random itself wins 34%; keyed by the root player, 21 of 30.)
/// * The move `step` reports is `chooseMixedRootAction`: a draw in
///   proportion to visits among actions with at least three quarters of the
///   leader's visits. A clear best is that action alone and is not drawn.
///   The draw is the search RNG, so a seed repeats the choice. Every
///   option's visits are still reported (SearchSummary) for a recorder.
/// * PUCT (SelectionPolicy::PUCT, V3 self-play) as described in the header.

namespace {

constexpr double kTieTolerance = 1e-5;

/// PUCT root: the prior mass, split evenly over the root's options
/// (eligible ∪ offered by world_0), that an option without an evaluator
/// prior on world_0 gets (kRootPriorFill / |eligible ∪ offered| each, before
/// renormalisation). Small, so a
/// trained prior still dominates, and non-zero, so such an option can be
/// selected and takes Dirichlet noise like the rest.
constexpr double kRootPriorFill = 0.05;

const CardRegistry* registryOf(const openspiel::RiftboundState& world) {
    const auto game = world.GetGame();
    if (!game) return nullptr;
    const auto* rg = dynamic_cast<const openspiel::RiftboundGame*>(game.get());
    return rg ? &rg->cardRegistry() : nullptr;
}

/// Action ids from `legal` that the search keeps. The engine's list is
/// not changed. When every option was an empty friendly harm, the result is
/// empty: those lines are not put back.
std::vector<::open_spiel::Action> actionsWorthSearching(
    const openspiel::RiftboundState& world,
    const std::vector<::open_spiel::Action>& legal) {
    const CardRegistry* reg = registryOf(world);
    if (!reg) return legal;
    const auto& intents = world.legalIntents();
    const std::vector<Intent> kept =
        linesWorthSearching(world.engineState(), intents, *reg);
    if (kept.empty()) return {};
    if (kept.size() == intents.size()) return legal;
    const std::vector<int> ids = openspiel::actionIds(intents, world.engineState());
    std::vector<::open_spiel::Action> allow;
    allow.reserve(kept.size());
    for (size_t i = 0; i < intents.size() && i < ids.size(); ++i) {
        if (std::find(kept.begin(), kept.end(), intents[i]) != kept.end())
            allow.push_back(static_cast<::open_spiel::Action>(ids[i]));
    }
    std::vector<::open_spiel::Action> out;
    out.reserve(allow.size());
    for (auto action : legal)
        if (std::find(allow.begin(), allow.end(), action) != allow.end())
            out.push_back(action);
    return out;
}

/// Uniformly among `candidates` from `rng`; one candidate does not draw.
template <typename T>
T pickTie(const std::vector<T>& candidates, std::mt19937_64& rng) {
    if (candidates.size() == 1) return candidates.front();
    std::uniform_int_distribution<size_t> dist(0, candidates.size() - 1);
    return candidates[dist(rng)];
}

} // namespace

const char* toString(SelectionPolicy policy) {
    return policy == SelectionPolicy::PUCT ? "puct" : "uct";
}

std::vector<Intent> linesWorthSearching(const GameState& state,
                                        const std::vector<Intent>& legal,
                                        const CardRegistry& cards) {
    return keepBattlefieldAssignment(state, searchCandidates(state, legal, cards), cards);
}

ValueAndPrior evaluateAndPrior(::open_spiel::algorithms::Evaluator& evaluator,
                               const ::open_spiel::State& state) {
    if (auto* combined = dynamic_cast<CombinedEvaluator*>(&evaluator))
        return combined->EvaluateAndPrior(state);
    ValueAndPrior out;
    out.value = evaluator.Evaluate(state);
    out.prior = evaluator.Prior(state);
    return out;
}

// ─── IsMctsSearch ──────────────────────────────────────────────────────────

IsMctsSearch::IsMctsSearch(uint64_t seed,
                           std::shared_ptr<::open_spiel::algorithms::Evaluator> evaluator,
                           IsMctsSearchOptions options)
    : rng_(seed), evaluator_(std::move(evaluator)), options_(options) {
    if (!evaluator_) throw std::invalid_argument("IsMctsSearch: null evaluator");
}

IsMctsSearch::IsMctsSearch(uint64_t seed,
                           std::shared_ptr<::open_spiel::algorithms::Evaluator> evaluator,
                           double uct_c, int max_simulations, bool root_player_keys)
    : IsMctsSearch(seed, std::move(evaluator),
                   IsMctsSearchOptions{SelectionPolicy::UCT, uct_c, max_simulations,
                                       root_player_keys, 0.0, 0.0}) {}

SearchSummary IsMctsSearch::step(const WorldMaker& make_world,
                                 const std::vector<Intent>& live_legal) {
    nodes_.clear();
    root_.clear();
    root_prior_.clear();
    root_prior_fill_ = 0.0;
    SearchSummary out;
    out.searched = true;
    for (int sim = 0; sim < options_.max_simulations; ++sim) {
        std::unique_ptr<openspiel::RiftboundState> world = make_world();
        simulateRoot(*world, live_legal);
        ++out.simulations;
    }
    out.visits.assign(live_legal.size(), 0);
    out.value.assign(live_legal.size(), 0.0);
    int total = 0;
    double sum = 0.0;
    for (const auto& [index, child] : root_) {
        out.visits[index] = child.visits;
        out.value[index] = child.visits > 0 ? child.return_sum / child.visits : 0.0;
        total += child.visits;
        sum += child.return_sum;
    }
    if (options_.policy == SelectionPolicy::PUCT) {
        out.prior.assign(live_legal.size(), 0.0);
        for (const auto& [index, p] : root_prior_) out.prior[static_cast<size_t>(index)] = p;
    }
    out.root_value = total > 0 ? sum / total : 0.0;
    // Visit-weighted draw among actions close to the leader. Nothing
    // visited (every line was dropped as empty friendly harm, or the
    // world offered none) stays -1: do not default to a dropped line.
    out.chosen = chooseMixedRootAction(out.visits, rng_);
    return out;
}

IsMctsSearch::Key IsMctsSearch::keyOf(const ::open_spiel::State& state) const {
    return {state.CurrentPlayer(), options_.root_player_keys
                                       ? state.ObservationString(root_player_)
                                       : state.ObservationString()};
}

void IsMctsSearch::setRootPrior(openspiel::RiftboundState& world,
                                const std::map<int, ::open_spiel::Action>& offered,
                                const std::vector<int>& eligible) {
    // Evaluated on a world (never on the real position): a function of what
    // the root player knows and of the seed.
    const ValueAndPrior vp = evaluateAndPrior(*evaluator_, world);
    std::map<::open_spiel::Action, double> by_action;
    for (const auto& [action, p] : vp.prior) by_action[action] += p;
    // Every eligible live option gets an entry: the evaluator's prior when
    // world_0 offers it with a positive one, otherwise none yet (filled
    // below). An option world_0 does not offer would otherwise keep prior 0
    // and no noise for the whole search, though a later world may offer it.
    std::map<int, double> raw;   // ascending live index
    for (int index : eligible) raw[index] = 0.0;
    for (const auto& [index, action] : offered) raw.emplace(index, 0.0);
    double sum = 0.0;
    int missing = 0;
    for (auto& [index, p] : raw) {
        const auto o = offered.find(index);
        if (o != offered.end()) {
            const auto it = by_action.find(o->second);
            if (it != by_action.end() && std::isfinite(it->second) && it->second > 0.0)
                p = it->second;
        }
        if (p > 0.0) sum += p;
        else ++missing;
    }
    const double m = static_cast<double>(raw.size());
    if (sum > 0.0) {
        // The positive priors sum to 1, each missing option gets
        // kRootPriorFill / |eligible ∪ offered|, then all are renormalised.
        for (auto& [index, p] : raw) p = p > 0.0 ? p / sum : kRootPriorFill / m;
        const double total = 1.0 + kRootPriorFill * static_cast<double>(missing) / m;
        for (auto& [index, p] : raw) p /= total;
        root_prior_fill_ = (kRootPriorFill / m) / total;
    } else {
        for (auto& [index, p] : raw) p = 1.0 / m;
        root_prior_fill_ = 1.0 / m;
    }
    root_prior_ = std::move(raw);
    const double eps = options_.dirichlet_fraction;
    const double alpha = options_.dirichlet_alpha;
    if (eps > 0.0 && alpha > 0.0 && root_prior_.size() > 1) {
        std::gamma_distribution<double> gamma(alpha, 1.0);
        std::vector<std::pair<int, double>> eta;   // ascending live index (std::map order)
        eta.reserve(root_prior_.size());
        double total = 0.0;
        for (const auto& [index, p] : root_prior_) {
            const double g = gamma(rng_);
            eta.emplace_back(index, g);
            total += g;
        }
        if (total > 0.0 && std::isfinite(total)) {
            for (const auto& [index, g] : eta)
                root_prior_[index] = (1.0 - eps) * root_prior_[index] + eps * (g / total);
        }
    }
}

void IsMctsSearch::simulateRoot(openspiel::RiftboundState& world,
                                const std::vector<Intent>& live_legal) {
    if (world.IsTerminal()) return;
    const ::open_spiel::Player player = world.CurrentPlayer();
    root_player_ = player;
    const std::vector<Intent> intents = world.legalIntents();   // a copy: valid past ApplyAction
    const std::vector<int> ids = openspiel::actionIds(intents, world.engineState());
    // Empty friendly-harm lines stay in the engine's legal list and are
    // not searched. The index is into the original live list, so a line
    // that was dropped keeps 0 visits and is never chosen.
    std::vector<char> worth(live_legal.size(), 1);
    if (const CardRegistry* reg = registryOf(world)) {
        const std::vector<Intent> kept =
            linesWorthSearching(world.engineState(), live_legal, *reg);
        if (kept.size() != live_legal.size()) {
            for (size_t i = 0; i < live_legal.size(); ++i)
                worth[i] = std::find(kept.begin(), kept.end(), live_legal[i]) != kept.end();
        }
    }
    auto offer = [&](bool use_filter) {
        std::map<int, ::open_spiel::Action> out;
        for (size_t i = 0; i < live_legal.size(); ++i) {
            if (use_filter && !worth[i]) continue;
            for (size_t j = 0; j < intents.size(); ++j) {
                if (intents[j] == live_legal[i]) {
                    out[static_cast<int>(i)] = ids[j];
                    break;
                }
            }
        }
        return out;
    };
    bool any_worth = false;
    for (char w : worth) any_worth = any_worth || w;
    std::map<int, ::open_spiel::Action> offered = offer(true);
    // The world may not offer a kept live option. A list that was emptied
    // because every option is empty friendly harm is not searched.
    if (offered.empty() && any_worth) offered = offer(false);
    if (offered.empty()) return;

    int chosen = -1;
    if (options_.policy == SelectionPolicy::PUCT) {
        // The root prior: once per search, on the first world that offers a
        // live option (the first world, unless it offered none).
        if (root_prior_.empty()) {
            // The live options this search may offer: those worth searching
            // (all of them when none is), as world_0 judged them.
            std::vector<int> eligible;
            for (size_t i = 0; i < live_legal.size(); ++i)
                if (!any_worth || worth[i]) eligible.push_back(static_cast<int>(i));
            setRootPrior(world, offered, eligible);
        }
        int total = 0;
        double prior_sum = 0.0;
        for (const auto& [index, action] : offered) {
            const auto it = root_.find(index);
            if (it != root_.end()) total += it->second.visits;
            const auto p = root_prior_.find(index);
            prior_sum += p != root_prior_.end() ? p->second : root_prior_fill_;
        }
        const double scale = std::sqrt(static_cast<double>(total) + 1.0);
        const double uniform = 1.0 / static_cast<double>(offered.size());
        double best = -std::numeric_limits<double>::infinity();
        std::vector<std::pair<int, double>> values;
        values.reserve(offered.size());
        for (const auto& [index, action] : offered) {
            const auto it = root_.find(index);
            const int n = it != root_.end() ? it->second.visits : 0;
            const double q = n > 0 ? it->second.return_sum / n : 0.0;
            const auto p = root_prior_.find(index);
            const double prior = prior_sum > 0.0
                                     ? (p != root_prior_.end() ? p->second : root_prior_fill_) /
                                           prior_sum
                                     : uniform;
            const double v = q + options_.c * prior * scale / (1.0 + n);
            values.emplace_back(index, v);
            best = std::max(best, v);
        }
        std::vector<int> candidates;
        for (const auto& [index, v] : values)
            if (v > best - kTieTolerance) candidates.push_back(index);
        chosen = pickTie(candidates, rng_);
    } else {
        bool untried = false;
        for (const auto& [index, action] : offered) {
            if (root_.find(index) == root_.end()) { untried = true; break; }
        }
        if (untried) {
            std::vector<int> order;
            for (const auto& [index, action] : offered) order.push_back(index);
            std::shuffle(order.begin(), order.end(), rng_);
            for (int index : order) {
                if (root_.find(index) == root_.end()) { chosen = index; break; }
            }
        } else {
            int total = 0;
            for (const auto& [index, action] : offered) total += root_[index].visits;
            std::vector<int> candidates;
            double best = -std::numeric_limits<double>::infinity();
            std::vector<std::pair<int, double>> values;
            for (const auto& [index, action] : offered) {
                const Child& c = root_[index];
                const double v = c.return_sum / c.visits +
                    options_.c * std::sqrt(std::log(static_cast<double>(std::max(total, 1))) /
                                           c.visits);
                values.emplace_back(index, v);
                best = std::max(best, v);
            }
            for (const auto& [index, v] : values)
                if (v > best - kTieTolerance) candidates.push_back(index);
            std::uniform_int_distribution<size_t> dist(0, candidates.size() - 1);
            chosen = candidates[candidates.size() == 1 ? 0 : dist(rng_)];
        }
    }
    root_[chosen].visits++;
    world.ApplyAction(offered[chosen]);
    const std::vector<double> returns = simulate(world);
    root_[chosen].return_sum += returns[player];
}

std::vector<double> IsMctsSearch::simulate(::open_spiel::State& state) {
    if (state.IsTerminal()) return state.Returns();

    std::vector<::open_spiel::Action> legal = state.LegalActions();
    if (auto* rb = dynamic_cast<openspiel::RiftboundState*>(&state))
        legal = actionsWorthSearching(*rb, legal);
    const ::open_spiel::Player player = state.CurrentPlayer();
    const bool puct = options_.policy == SelectionPolicy::PUCT;
    // std::map nodes: a reference stays valid while deeper simulations
    // insert more.
    Node& node = nodes_[keyOf(state)];
    if (node.total_visits == kUnexpanded) {
        node.total_visits = 0;              // stepped out of the tree: expand
        if (!puct) return evaluator_->Evaluate(state);
        // One evaluation scores the leaf and gives its prior.
        ValueAndPrior vp = evaluateAndPrior(*evaluator_, state);
        for (const auto& [action, p] : vp.prior)
            if (std::isfinite(p) && p > 0.0) node.prior[action] += p;
        return std::move(vp.value);
    }
    // Every legal action here was an empty friendly harm. Score the
    // position instead of playing one.
    if (legal.empty()) return evaluator_->Evaluate(state);

    ::open_spiel::Action chosen = ::open_spiel::kInvalidAction;
    if (puct) {
        chosen = selectPuct(node, legal);
    } else {
        // An action not tried yet, in a shuffled order so the move order does
        // not bias which is tried first. (In different worlds one node can
        // offer different actions; only those offered here are candidates.)
        bool untried = false;
        for (::open_spiel::Action a : legal) {
            if (node.children.find(a) == node.children.end()) { untried = true; break; }
        }
        if (untried) {
            std::vector<::open_spiel::Action> order = legal;
            std::shuffle(order.begin(), order.end(), rng_);
            for (::open_spiel::Action a : order) {
                if (node.children.find(a) == node.children.end()) { chosen = a; break; }
            }
        }
        if (chosen == ::open_spiel::kInvalidAction) chosen = selectUct(node, legal);
    }

    // Count the visit before descending: with imperfect recall the same
    // (node, action) can come up again inside this simulation.
    node.total_visits++;
    node.children[chosen].visits++;

    state.ApplyAction(chosen);
    std::vector<double> returns = simulate(state);
    node.children[chosen].return_sum += returns[player];
    return returns;
}

::open_spiel::Action IsMctsSearch::selectUct(const Node& node,
                                             const std::vector<::open_spiel::Action>& legal) {
    double best = -std::numeric_limits<double>::infinity();
    std::vector<std::pair<::open_spiel::Action, double>> values;
    values.reserve(legal.size());
    for (::open_spiel::Action action : legal) {   // ascending, like the map
        const Child& child = node.children.at(action);
        const double value = child.return_sum / child.visits +
            options_.c * std::sqrt(std::log(static_cast<double>(node.total_visits)) /
                                   child.visits);
        values.emplace_back(action, value);
        best = std::max(best, value);
    }
    std::vector<::open_spiel::Action> candidates;
    for (const auto& [action, value] : values)
        if (value > best - kTieTolerance) candidates.push_back(action);
    if (candidates.size() == 1) return candidates.front();
    std::uniform_int_distribution<size_t> dist(0, candidates.size() - 1);
    return candidates[dist(rng_)];
}

::open_spiel::Action IsMctsSearch::selectPuct(const Node& node,
                                              const std::vector<::open_spiel::Action>& legal) {
    // N and P over the actions this world offers here (L_w), not over every
    // child the node has seen in other worlds.
    long long total = 0;
    double prior_sum = 0.0;
    for (::open_spiel::Action a : legal) {
        const auto c = node.children.find(a);
        if (c != node.children.end()) total += c->second.visits;
        const auto p = node.prior.find(a);
        if (p != node.prior.end()) prior_sum += p->second;
    }
    const double scale = std::sqrt(static_cast<double>(total) + 1.0);
    const double uniform = 1.0 / static_cast<double>(legal.size());
    double best = -std::numeric_limits<double>::infinity();
    std::vector<std::pair<::open_spiel::Action, double>> values;
    values.reserve(legal.size());
    for (::open_spiel::Action a : legal) {   // ascending
        const auto c = node.children.find(a);
        const int n = c != node.children.end() ? c->second.visits : 0;
        const double q = n > 0 ? c->second.return_sum / n : 0.0;
        const auto p = node.prior.find(a);
        const double prior =
            prior_sum > 0.0 ? (p != node.prior.end() ? p->second : 0.0) / prior_sum : uniform;
        const double value = q + options_.c * prior * scale / (1.0 + n);
        values.emplace_back(a, value);
        best = std::max(best, value);
    }
    std::vector<::open_spiel::Action> candidates;
    for (const auto& [action, value] : values)
        if (value > best - kTieTolerance) candidates.push_back(action);
    return pickTie(candidates, rng_);
}

// ─── Root mix ──────────────────────────────────────────────────────────────

int chooseMixedRootAction(const std::vector<int>& visits, std::mt19937_64& rng) {
    int best = 0;
    for (int count : visits)
        if (count > best) best = count;
    if (best <= 0) return -1;

    std::vector<int> support;
    support.reserve(visits.size());
    int total = 0;
    for (int i = 0; i < static_cast<int>(visits.size()); ++i) {
        if (!inRootVisitMix(visits[static_cast<size_t>(i)], best)) continue;
        support.push_back(i);
        total += visits[static_cast<size_t>(i)];
    }
    // The leader itself qualifies, so a positive best has a support.
    if (support.size() == 1 || total <= 0) return support.empty() ? -1 : support.front();

    std::uniform_int_distribution<int> dist(0, total - 1);
    const int draw = dist(rng);
    int covered = 0;
    for (int index : support) {
        covered += visits[static_cast<size_t>(index)];
        if (draw < covered) return index;
    }
    return support.back();
}

// ─── DeterminizedWorlds ────────────────────────────────────────────────────

DeterminizedWorlds::DeterminizedWorlds(const WorldSampler* sampler, bool check,
                                       OnViolation on_violation)
    : sampler_(sampler), check_(check), on_violation_(on_violation) {}

bool DeterminizedWorlds::checkWorldsFromEnv() {
    const char* env = std::getenv("RIFTBOUND_ISMCTS_CHECK_WORLDS");
    return env && *env && std::string(env) != "0";
}

std::unique_ptr<openspiel::RiftboundState> DeterminizedWorlds::make(
    const openspiel::RiftboundState& root, PlayerId observer, std::mt19937_64& rng) {
    std::unique_ptr<openspiel::RiftboundState> world(
        static_cast<openspiel::RiftboundState*>(root.Clone().release()));
    if (!sampler_) return world;   // perfect worlds: the real position
    const uint64_t draw_seed = rng();
    const uint64_t engine_rng_seed = rng();
    world->editHiddenInformation(
        [&](GameState& g) {
            std::mt19937_64 draw(draw_seed);
            sampler_->sample(g, observer, draw);
        },
        engine_rng_seed);
    if (check_) {
        const auto problems = sampler_->check(root.engineState(), world->engineState(), observer);
        ++checked_;
        if (!problems.empty()) {
            ++violations_;
            if (on_violation_ == OnViolation::Throw) {
                std::string all;
                for (const auto& p : problems) all += "\n  " + p;
                throw std::logic_error("IsMctsAgent: a sampled world contradicts what " +
                                       std::string(toString(observer)) + " knows:" + all);
            }
            for (const auto& p : problems)
                if (problems_.size() < 20) problems_.push_back(p);
        }
    }
    return world;
}

} // namespace riftbound
