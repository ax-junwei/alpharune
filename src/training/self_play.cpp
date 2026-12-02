#include "training/self_play.h"

#include "ml/libtorch_evaluator_with_model.h"
#include "training/heuristic_evaluator.h"
#include "training/replay_buffer.h"

#include "open_spiel/algorithms/mcts.h"
#include "open_spiel/spiel.h"

#include <boost/asio/post.hpp>
#include <boost/asio/thread_pool.hpp>
#include <torch/torch.h>

#include <algorithm>
#include <chrono>
#include <exception>
#include <iostream>
#include <memory>
#include <mutex>

namespace riftbound::training {

SelfPlayStats runSelfPlayV3(const ::open_spiel::Game& game,
                             ::riftbound::ml::V3Model model,
                             ReplayBuffer& buffer,
                             const SelfPlayConfig& cfg,
                             std::mt19937& rng,
                             int /*iter*/,
                             int /*game_idx*/) {
    std::shared_ptr<::open_spiel::algorithms::Evaluator> evaluator;
    if (cfg.use_model) {
        // One forward per expanded node (CombinedEvaluator).
        evaluator = ::riftbound::ml::makeEvaluatorFromModel(model);
    } else {
        evaluator = std::make_shared<HeuristicValueEvaluator>();
    }
    return runSelfPlayGames(game, std::move(evaluator), buffer, cfg, rng);
}

int resolveTorchThreadsPerWorker(int configured, const std::string& train_device) {
    if (configured < 0) return train_device == "cpu" ? 1 : 0;
    return configured;
}

void applyTorchThreadsPerWorker(int threads) {
    if (threads > 0) torch::set_num_threads(threads);
}

bool configureTorchInteropThreadsOnce(int threads) {
    static std::once_flag once;
    bool set = false;
    if (threads <= 0) return false;
    std::call_once(once, [&] {
        try {
            torch::set_num_interop_threads(threads);
            set = true;
        } catch (const std::exception& e) {
            std::cerr << "  note: LibTorch inter-op threads left as they are ("
                      << e.what() << ")\n";
        }
    });
    return set;
}

void accumulate(SelfPlayStats& total, const SelfPlayStats& game) {
    total.games_played += game.games_played;
    total.p1_wins += game.p1_wins;
    total.p2_wins += game.p2_wins;
    total.draws += game.draws;
    total.tuples_added += game.tuples_added;
    total.total_decisions += game.total_decisions;
    total.exit_terminal += game.exit_terminal;
    total.exit_cap += game.exit_cap;
    total.exit_stuck += game.exit_stuck;
    total.last_exit_reason = game.last_exit_reason;
    total.searched_decisions += game.searched_decisions;
    total.worlds_checked += game.worlds_checked;
    total.world_check_violations += game.world_check_violations;
    total.uniform_target_tuples += game.uniform_target_tuples;
}


SelfPlayStats runSelfPlayPool(const std::vector<SelfPlayJob>& jobs,
                              const ::riftbound::ml::V3Model& model,
                              ReplayBuffer& buffer,
                              const SelfPlayConfig& cfg,
                              int workers,
                              int torch_threads_per_worker,
                              int iter,
                              std::vector<SelfPlayStats>* per_game,
                              const SelfPlayGameCallback& on_game) {
    SelfPlayStats total;
    if (per_game) per_game->assign(jobs.size(), SelfPlayStats{});
    // Each job's exit reason by job index (-1: the job threw), so the
    // returned last_exit_reason is the last job's, whichever worker ends last.
    std::vector<int> exit_reasons(jobs.size(), -1);
    std::mutex mu;
    std::exception_ptr error;
    {
        boost::asio::thread_pool pool(static_cast<std::size_t>(std::max(1, workers)));
        for (size_t g = 0; g < jobs.size(); ++g) {
            boost::asio::post(pool, [&, g] {
                try {
                    applyTorchThreadsPerWorker(torch_threads_per_worker);
                    std::mt19937 rng(static_cast<uint32_t>(jobs[g].seed));
                    const auto start = std::chrono::steady_clock::now();
                    const SelfPlayStats s = runSelfPlayV3(*jobs[g].game, model, buffer, cfg, rng,
                                                          iter, static_cast<int>(g));
                    const double secs = std::chrono::duration<double>(
                                            std::chrono::steady_clock::now() - start)
                                            .count();
                    std::lock_guard<std::mutex> lk(mu);
                    accumulate(total, s);
                    exit_reasons[g] = s.last_exit_reason;
                    if (per_game) (*per_game)[g] = s;
                    if (on_game) on_game(static_cast<int>(g), s, total, secs);
                } catch (...) {
                    std::lock_guard<std::mutex> lk(mu);
                    if (!error) error = std::current_exception();
                }
            });
        }
        pool.join();
    }
    if (error) std::rethrow_exception(error);
    for (auto it = exit_reasons.rbegin(); it != exit_reasons.rend(); ++it) {
        if (*it >= 0) {
            total.last_exit_reason = *it;
            break;
        }
    }
    return total;
}

}  // namespace riftbound::training
