#include "training/self_play_game.h"

#include "agents/deck_prior.h"
#include "agents/determinizer.h"
#include "agents/ismcts_search.h"
#include "core/game_state.h"
#include "ml/feature_extractor.h"
#include "openspiel/action_vocab.h"
#include "openspiel/riftbound_game.h"
#include "openspiel/riftbound_state.h"

#include "open_spiel/algorithms/mcts.h"
#include "open_spiel/spiel.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <map>
#include <random>
#include <stdexcept>

namespace riftbound::training {

namespace {

enum class ExitReason : int { Terminal = 0, DecisionCap = 1, LegalEmpty = 2 };

/// Index into `legal` of the most visited action (the first among equals).
size_t mostVisited(const std::vector<double>& visits) {
    size_t best = 0;
    for (size_t i = 1; i < visits.size(); ++i)
        if (visits[i] > visits[best]) best = i;
    return best;
}

size_t sampleFromMass(const std::vector<double>& mass, double tau, std::mt19937& rng) {
    std::vector<double> v = mass;
    double total = 0.0;
    for (double x : v) {
        if (std::isfinite(x) && x > 0.0) total += x;
    }
    if (total <= 0.0) v.assign(v.size(), 1.0);
    if (v.empty()) return 0;
    if (tau <= 0.0) return mostVisited(v);
    std::vector<double> weights(v.size(), 0.0);
    double sum = 0.0;
    for (size_t i = 0; i < v.size(); ++i) {
        weights[i] = v[i] > 0.0 ? std::pow(v[i], 1.0 / tau) : 0.0;
        sum += weights[i];
    }
    if (sum > 0.0 && std::isfinite(sum)) {
        std::uniform_real_distribution<double> u(0.0, sum);
        const double draw = u(rng);
        double cum = 0.0;
        size_t pick = mostVisited(v);
        for (size_t i = 0; i < weights.size(); ++i) {
            if (weights[i] <= 0.0) continue;
            cum += weights[i];
            if (draw <= cum) { pick = i; break; }
        }
        return pick;
    }
    return mostVisited(v);
}

}  // namespace

const char* toString(SelfPlayWorld world) {
    return world == SelfPlayWorld::Perfect ? "perfect" : "sampled";
}

SelfPlayWorld parseSelfPlayWorld(const std::string& text) {
    if (text == "sampled") return SelfPlayWorld::Sampled;
    if (text == "perfect") return SelfPlayWorld::Perfect;
    throw std::invalid_argument("world must be \"sampled\" or \"perfect\" (got \"" + text + "\")");
}

DeterminizerMode parseDeterminizerMode(const std::string& text) {
    if (text == "weighted") return DeterminizerMode::Weighted;
    if (text == "uniform") return DeterminizerMode::Uniform;
    throw std::invalid_argument("det must be \"weighted\" or \"uniform\" (got \"" + text + "\")");
}

const char* toString(PolicyTarget target) {
    switch (target) {
        case PolicyTarget::Visits: return "visits";
        case PolicyTarget::Improved: return "improved";
    }
    return "visits";
}

PolicyTarget parsePolicyTarget(const std::string& text) {
    if (text == "visits") return PolicyTarget::Visits;
    if (text == "improved") return PolicyTarget::Improved;
    throw std::invalid_argument(
        "policy_target must be \"visits\" or \"improved\" (got \"" + text + "\")");
}

PolicyTarget resolvePolicyTarget(SelectionPolicy select, const std::string& text) {
    if (text == "auto" || text.empty()) {
        return select == SelectionPolicy::Gumbel ? PolicyTarget::Improved
                                                 : PolicyTarget::Visits;
    }
    if (text == "improved" && select != SelectionPolicy::Gumbel) {
        throw std::invalid_argument("policy_target=improved requires select=gumbel");
    }
    return parsePolicyTarget(text);
}

bool resolvePolicyMask(SelectionPolicy select, const std::string& text) {
    if (text == "auto" || text.empty()) return select == SelectionPolicy::Gumbel;
    if (text == "on") return true;
    if (text == "off") return false;
    throw std::invalid_argument(
        "policy_mask must be \"auto\", \"on\", or \"off\" (got \"" + text + "\")");
}

const char* toString(GumbelAct act) {
    switch (act) {
        case GumbelAct::SH: return "sh";
        case GumbelAct::Temperature: return "temperature";
    }
    return "sh";
}

GumbelAct parseGumbelAct(const std::string& text) {
    if (text == "sh") return GumbelAct::SH;
    if (text == "temperature") return GumbelAct::Temperature;
    throw std::invalid_argument(
        "gumbel_act must be \"sh\" or \"temperature\" (got \"" + text + "\")");
}

size_t legalIndexOfLiveChoice(int chosen, const std::vector<int>& live_action_ids,
                              const std::vector<::open_spiel::Action>& legal) {
    if (chosen < 0 || static_cast<size_t>(chosen) >= live_action_ids.size()) {
        return legal.size();
    }
    const int id = live_action_ids[static_cast<size_t>(chosen)];
    const auto it = std::lower_bound(legal.begin(), legal.end(),
                                     static_cast<::open_spiel::Action>(id));
    if (it == legal.end() || *it != id) return legal.size();
    return static_cast<size_t>(it - legal.begin());
}

std::vector<float> policyFromMass(const std::vector<double>& mass) {
    const size_t n = mass.size();
    std::vector<float> out(n, 0.0f);
    if (n == 0) return out;
    double sum = 0.0;
    for (double x : mass) {
        if (std::isfinite(x) && x > 0.0) sum += x;
    }
    if (sum <= 0.0) {
        const float u = 1.0f / static_cast<float>(n);
        std::fill(out.begin(), out.end(), u);
        return out;
    }
    for (size_t i = 0; i < n; ++i) {
        const double x = mass[i];
        out[i] = (std::isfinite(x) && x > 0.0) ? static_cast<float>(x / sum) : 0.0f;
    }
    return out;
}

size_t pickSelfPlayAction(const SelfPlayConfig& cfg, bool searched,
                          const SearchSummary& summary,
                          const std::vector<int>& live_action_ids,
                          const std::vector<::open_spiel::Action>& legal,
                          const std::vector<double>& mass, int decision_index,
                          std::mt19937& rng) {
    const size_t n = legal.size();
    if (n == 0) return 0;
    const bool gumbel_sh =
        cfg.select == SelectionPolicy::Gumbel && cfg.gumbel_act == GumbelAct::SH;
    if (gumbel_sh) {
        if (searched) {
            const size_t idx =
                legalIndexOfLiveChoice(summary.chosen, live_action_ids, legal);
            if (idx < n) return idx;
        }
        std::uniform_int_distribution<size_t> uni(0, n - 1);
        return uni(rng);
    }
    const double tau =
        (decision_index < cfg.temperature_drop_at_decision) ? cfg.temperature : 0.0;
    return sampleFromMass(mass, tau, rng);
}

SelfPlayWorker::SelfPlayWorker(const CardDB& db, const SelfPlayConfig& cfg) : cfg_(cfg) {
    if (cfg_.world == SelfPlayWorld::Perfect) return;
    if (cfg_.det == DeterminizerMode::Weighted) {
        sampler_ = std::make_unique<WorldSampler>(
            db, DeckPriorIndex::shared(db, cfg_.det_legality_date, cfg_.det_region,
                                       cfg_.det_roots));
    } else {
        sampler_ = std::make_unique<WorldSampler>(db);
    }
}

SelfPlayWorker::~SelfPlayWorker() = default;

DeterminizerMode SelfPlayWorker::determinizerMode() const {
    return sampler_ ? sampler_->mode() : DeterminizerMode::Uniform;
}

SelfPlayGameRecord SelfPlayWorker::playGame(
    const ::open_spiel::Game& game,
    std::shared_ptr<::open_spiel::algorithms::Evaluator> evaluator,
    std::mt19937& rng) const {
    const auto& rb_game = dynamic_cast<const ::riftbound::openspiel::RiftboundGame&>(game);
    auto state = game.NewInitialState();

    // The search's seed (its RNG also draws every world) comes from `rng`.
    const uint64_t hi = rng();
    const uint64_t lo = rng();
    IsMctsSearchOptions options;
    options.policy = cfg_.select;
    options.c = cfg_.uct_c;
    options.max_simulations = std::max(1, cfg_.mcts_sims);
    options.root_player_keys = cfg_.world == SelfPlayWorld::Sampled;
    options.dirichlet_alpha = cfg_.dirichlet_alpha;
    // Gumbel's constructor rejects any non-zero Dirichlet fraction
    // (including NaN). The SelfPlayConfig default is 0.25; zero it here
    // so select=gumbel is usable without a JSON change to dirichlet_*.
    options.dirichlet_fraction =
        cfg_.select == SelectionPolicy::Gumbel ? 0.0 : cfg_.dirichlet_fraction;
    options.gumbel_m = cfg_.gumbel_m;
    options.gumbel_c_visit = cfg_.gumbel_c_visit;
    options.gumbel_c_scale = cfg_.gumbel_c_scale;
    options.gumbel_scale = cfg_.gumbel_scale;
    options.gumbel_nonroot = cfg_.gumbel_nonroot;
    IsMctsSearch search((hi << 32) | lo, std::move(evaluator), options);
    DeterminizedWorlds worlds(sampler_.get(),
                              cfg_.check_worlds || DeterminizedWorlds::checkWorldsFromEnv(),
                              DeterminizedWorlds::OnViolation::Count);

    SelfPlayGameRecord out;
    const int cap = std::max(cfg_.max_decisions, 0);
    out.samples.reserve(static_cast<size_t>(cap));

    ExitReason exit_reason = ExitReason::Terminal;
    int decisions = 0;
    while (true) {
        if (state->IsTerminal()) { exit_reason = ExitReason::Terminal; break; }
        if (decisions >= cfg_.max_decisions) { exit_reason = ExitReason::DecisionCap; break; }
        const std::vector<::open_spiel::Action> legal = state->LegalActions();   // ascending ids
        if (legal.empty()) { exit_reason = ExitReason::LegalEmpty; break; }
        const auto cp = state->CurrentPlayer();
        if (cp != 0 && cp != 1) { exit_reason = ExitReason::LegalEmpty; break; }

        const auto& rb_state = dynamic_cast<const ::riftbound::openspiel::RiftboundState&>(*state);
        const PlayerId pid = cp == 0 ? PlayerId::Player1 : PlayerId::Player2;

        ReplaySample sample;
        // The acting player's view only (no hidden opponent card is read).
        sample.flat_state = ::riftbound::ml::extractStateFeatures(rb_state.engineState(), pid,
                                                                  rb_game.cardDb());
        sample.legal_actions.reserve(legal.size());
        for (auto a : legal) sample.legal_actions.push_back(static_cast<int32_t>(a));

        // Search policy target per legal action id (visits, or Gumbel pi').
        std::vector<double> mass(legal.size(), 0.0);
        const std::vector<Intent> live = rb_state.legalIntents();   // a copy
        const bool searchable = legal.size() > 1 && live.size() > 1 &&
                                !rb_state.engineState().battlefields.empty();
        SearchSummary summary;
        std::vector<int> ids;
        if (searchable) {
            summary = search.step(
                [&]() { return worlds.make(rb_state, pid, search.rng()); }, live);
            ++out.searched_decisions;
            ids = ::riftbound::openspiel::actionIds(live, rb_state.engineState());
            const bool improved = cfg_.policy_target == PolicyTarget::Improved;
            for (size_t i = 0; i < live.size() && i < ids.size(); ++i) {
                const auto it = std::lower_bound(legal.begin(), legal.end(),
                                                 static_cast<::open_spiel::Action>(ids[i]));
                if (it == legal.end() || *it != ids[i]) continue;
                const size_t li = static_cast<size_t>(it - legal.begin());
                if (improved) {
                    if (i < summary.improved_policy.size())
                        mass[li] += summary.improved_policy[i];
                } else if (i < summary.visits.size()) {
                    mass[li] += static_cast<double>(summary.visits[i]);
                }
            }
        }
        // Not searched (one option; the setup battlefield choice, which a
        // world cannot redraw; or every option dropped by the search's
        // prune): a uniform target over the engine's options (policyFromMass
        // on a zero mass). Under Gumbel SH, chosen = -1 (no world offered a
        // searchable option) is the same uniform-target + uniform-draw case.
        sample.policy_over_legal = policyFromMass(mass);
        // Unsearched decisions, or a Gumbel SH search that never chose
        // (chosen == -1), record a uniform target. The trainer skips their
        // policy loss (the value target is still used).
        sample.skip_policy =
            cfg_.mask_uniform_policy && (!searchable || summary.chosen < 0);

        const size_t pick = pickSelfPlayAction(cfg_, searchable, summary, ids, legal,
                                               mass, decisions, rng);
        const ::open_spiel::Action act = legal[pick];
        out.samples.push_back(std::move(sample));
        out.acting_players.push_back(static_cast<int>(cp));
        out.actions_played.push_back(static_cast<int32_t>(act));
        state->ApplyAction(act);
        ++decisions;
    }

    out.decisions = decisions;
    out.returns = state->Returns();
    out.exit_reason = static_cast<int>(exit_reason);
    for (size_t i = 0; i < out.samples.size(); ++i) {
        const int seat = out.acting_players[i];
        out.samples[i].value = (seat >= 0 && static_cast<size_t>(seat) < out.returns.size())
                                   ? static_cast<float>(out.returns[static_cast<size_t>(seat)])
                                   : 0.0f;
    }
    out.worlds_checked = worlds.checked();
    out.world_check_violations = worlds.violations();
    out.world_check_problems = worlds.problems();
    return out;
}

SelfPlayStats runSelfPlayGames(const ::open_spiel::Game& game,
                               std::shared_ptr<::open_spiel::algorithms::Evaluator> evaluator,
                               ReplayBuffer& buffer,
                               const SelfPlayConfig& cfg,
                               std::mt19937& rng) {
    const auto& rb_game = dynamic_cast<const ::riftbound::openspiel::RiftboundGame&>(game);
    const SelfPlayWorker worker(rb_game.cardDb(), cfg);
    SelfPlayStats stats;
    for (int g = 0; g < cfg.num_games; ++g) {
        SelfPlayGameRecord record = worker.playGame(game, evaluator, rng);
        ++stats.games_played;
        stats.total_decisions += record.decisions;
        stats.searched_decisions += record.searched_decisions;
        stats.worlds_checked += record.worlds_checked;
        stats.world_check_violations += record.world_check_violations;
        if (record.returns.size() >= 2) {
            if (record.returns[0] > 0.0) ++stats.p1_wins;
            else if (record.returns[1] > 0.0) ++stats.p2_wins;
            else ++stats.draws;
        }
        switch (static_cast<ExitReason>(record.exit_reason)) {
            case ExitReason::Terminal: ++stats.exit_terminal; break;
            case ExitReason::DecisionCap: ++stats.exit_cap; break;
            case ExitReason::LegalEmpty: ++stats.exit_stuck; break;
        }
        stats.last_exit_reason = record.exit_reason;
        for (const auto& p : record.world_check_problems)
            std::cerr << "  self-play: a sampled world contradicts what its player knows: "
                      << p << "\n";
        // Counted here, not from buffer.total_pushes(): workers share the buffer.
        stats.tuples_added += static_cast<int64_t>(record.samples.size());
        for (const auto& sample : record.samples)
            if (sample.skip_policy) ++stats.uniform_target_tuples;
        for (auto& s : record.samples) buffer.push(std::move(s));
        if (cfg.verbose) {
            std::cerr << "  self-play[V3] game " << (g + 1) << "/" << cfg.num_games
                      << "  decisions=" << record.decisions
                      << "  searched=" << record.searched_decisions
                      << "  W/L/D=" << stats.p1_wins << "/" << stats.p2_wins << "/" << stats.draws
                      << "  world=" << toString(cfg.world)
                      << "  det=" << toString(worker.determinizerMode())
                      << "  select=" << toString(cfg.select)
                      << "  target=" << toString(cfg.policy_target)
                      << "  buffer=" << buffer.size() << "\n";
        }
    }
    return stats;
}

}  // namespace riftbound::training
