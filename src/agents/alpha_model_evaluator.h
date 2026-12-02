#pragma once
/// @file alpha_model_evaluator.h
/// Loads a TrainerV3 V3 checkpoint (weights + `.config.json` sidecar) as an
/// information-set search evaluator. Defined in a LibTorch build; the
/// fallback in mcts_agent.cpp throws a clear error naming the path.

#include "open_spiel/algorithms/mcts.h"

#include <memory>
#include <string>

namespace riftbound {

/// Loads the checkpoint. Every failure is a std::runtime_error naming the
/// path, one line, no torch stack trace: missing file, directory, missing
/// or malformed or non-v3 sidecar, or weights torch cannot load.
std::shared_ptr<::open_spiel::algorithms::Evaluator>
makeAlphaModelEvaluator(const std::string& checkpoint_path);

/// The file-system and sidecar checks of makeAlphaModelEvaluator, without
/// loading the weights (LibTorch builds only).
void validateAlphaModelPath(const std::string& checkpoint_path);

}  // namespace riftbound
