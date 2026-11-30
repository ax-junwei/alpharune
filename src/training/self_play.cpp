#include "training/self_play.h"

#include "ml/libtorch_evaluator_with_model.h"
#include "training/heuristic_evaluator.h"
#include "training/replay_buffer.h"

#include "open_spiel/algorithms/mcts.h"
#include "open_spiel/spiel.h"

#include <memory>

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

}  // namespace riftbound::training
