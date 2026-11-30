#pragma once
/// @file libtorch_evaluator.h
/// OpenSpiel MCTS evaluator backed by an in-memory V3 model, or by a
/// checkpoint written by TrainerV3 (weights plus a `.config.json` sidecar).

#include "open_spiel/algorithms/mcts.h"

#include <memory>
#include <string>

namespace riftbound::ml {

std::shared_ptr<::open_spiel::algorithms::Evaluator>
makeLibTorchEvaluator(const std::string& checkpoint_path);

/// The V3 evaluators also implement `riftbound::CombinedEvaluator`
/// (agents/ismcts_search.h): `EvaluateAndPrior` is one forward of the net for
/// both the value and the prior, so the information-set search pays one pass
/// per expanded node instead of two.
///
/// Forward passes a V3 evaluator has run (-1 for any other evaluator).
long evaluatorForwardCount(const ::open_spiel::algorithms::Evaluator& evaluator);

}  // namespace riftbound::ml
