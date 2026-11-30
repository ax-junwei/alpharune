#pragma once
/// @file self_play.h
/// Self-play for V3. Every decision is searched by the honest
/// information-set search (agents/ismcts_search.h) in worlds drawn from what
/// the acting player knows (training/self_play_game.h): PUCT selection with
/// the V3 prior and Dirichlet root noise, tournament-weighted determinization
/// by default. The root visit counts are the policy target; the game's return
/// from the acting seat is the value target. Both go into the replay buffer.
///
/// PUCT is the AlphaZero selection rule: the V3 prior is part of the search
/// that produces the visit counts. Bootstrap iterations (`use_model = false`)
/// run the same determinized search with the heuristic value and a uniform
/// prior, so their tuples are just as honest.

#include "ml/v3_model.h"
#include "training/self_play_game.h"

#include <cstdint>
#include <random>

namespace open_spiel { class Game; }

namespace riftbound::training {

class ReplayBuffer;

SelfPlayStats runSelfPlayV3(const ::open_spiel::Game& game,
                             ::riftbound::ml::V3Model model,
                             ReplayBuffer& buffer,
                             const SelfPlayConfig& cfg,
                             std::mt19937& rng,
                             int iter = -1,
                             int game_idx = -1);

}  // namespace riftbound::training
