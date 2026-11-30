// Phase 4 with LibTorch: honest V3 self-play with the V3 evaluator in the
// determinized PUCT search (training/self_play_game.h, self_play.h).
//
//   SelfPlayV3HonestAndDeterministicTest
//     one game, check_worlds, det=weighted, mcts_sims=8, V3 prior and value:
//     no WorldSampler::check violation, every pi sums to 1, the same seed and
//     weights give bit-identical replay tuples, and the search pays at most
//     one V3 forward per simulation (EvaluateAndPrior) plus the root prior.
//
// Built with -DRIFTBOUND_BUILD_LIBTORCH=ON:
//   RIFTBOUND_ROOT=. ./build-libtorch/riftbound_self_play_tests

#include <gtest/gtest.h>

#include "ml/feature_extractor.h"
#include "ml/libtorch_evaluator_with_model.h"
#include "ml/v3_model.h"
#include "openspiel/action_vocab.h"
#include "openspiel/riftbound_game.h"
#include "training/replay_buffer.h"
#include "training/self_play.h"
#include "training/self_play_game.h"

#include "open_spiel/spiel.h"

#include <cstdlib>
#include <iostream>
#include <string>

namespace riftbound::test::self_play_v3 {

std::string repoRoot() {
    const char* root = std::getenv("RIFTBOUND_ROOT");
    return root && *root ? std::string(root) : std::string(".");
}

std::string tournamentRoot() { return repoRoot() + "/internal/tournament-data"; }

std::shared_ptr<const ::open_spiel::Game> loadTournamentGame(int seed) {
    const std::string d = tournamentRoot() + "/budapest-showdown-2026-11-28/";
    return ::open_spiel::LoadGame("riftbound(deck1=" + d + "013-kristijan-masic.txt,deck2=" + d +
                                  "008-cc-jey.txt,seed=" + std::to_string(seed) + ")");
}

ml::V3Model smallModel() {
    // One intra-op thread: a batch of one is slower spread over many.
    torch::set_num_threads(1);
    torch::manual_seed(20261130);
    ml::V3ModelConfig cfg;
    cfg.input_dim = ml::kStateFeatureDim;
    cfg.trunk_hidden = 32;
    cfg.trunk_blocks = 1;
    cfg.policy_hidden = 32;
    cfg.value_hidden = 16;
    cfg.num_action_slots = openspiel::kNumSlots;
    return ml::V3Model(cfg);
}

training::SelfPlayConfig honestConfig() {
    training::SelfPlayConfig cfg;
    cfg.mcts_sims = 8;
    cfg.max_decisions = 600;
    cfg.use_model = true;
    cfg.world = training::SelfPlayWorld::Sampled;
    cfg.det = DeterminizerMode::Weighted;
    cfg.check_worlds = true;
    cfg.det_roots = {tournamentRoot()};
    return cfg;
}

TEST(SelfPlayV3HonestAndDeterministicTest, V3GameIsHonestRepeatableAndSinglePass) {
    auto game = loadTournamentGame(2026);
    ASSERT_NE(game, nullptr);
    const auto cfg = honestConfig();
    const auto& rb_game = static_cast<const openspiel::RiftboundGame&>(*game);
    const training::SelfPlayWorker worker(rb_game.cardDb(), cfg);
    ASSERT_EQ(worker.determinizerMode(), DeterminizerMode::Weighted);
    ml::V3Model model = smallModel();

    long forwards[2] = {0, 0};
    training::SelfPlayGameRecord runs[2];
    for (int r = 0; r < 2; ++r) {
        auto evaluator = ml::makeEvaluatorFromModel(model);
        std::mt19937 rng(424242);
        runs[r] = worker.playGame(*game, evaluator, rng);
        forwards[r] = ml::evaluatorForwardCount(*evaluator);
    }
    const auto& a = runs[0];
    const auto& b = runs[1];
    EXPECT_GT(a.decisions, 20);
    EXPECT_GT(a.searched_decisions, 10);
    EXPECT_EQ(a.worlds_checked, a.searched_decisions * cfg.mcts_sims);
    EXPECT_EQ(a.world_check_violations, 0);
    for (const auto& p : a.world_check_problems) ADD_FAILURE() << p;
    ASSERT_EQ(a.samples.size(), static_cast<size_t>(a.decisions));
    for (size_t i = 0; i < a.samples.size(); ++i) {
        const auto& s = a.samples[i];
        ASSERT_EQ(s.flat_state.size(), static_cast<size_t>(ml::kStateFeatureDim));
        ASSERT_EQ(s.policy_over_legal.size(), s.legal_actions.size());
        double sum = 0.0;
        for (float p : s.policy_over_legal) sum += p;
        EXPECT_NEAR(sum, 1.0, 1e-5) << "tuple " << i;
        EXPECT_GE(s.value, -1.0f);
        EXPECT_LE(s.value, 1.0f);
    }
    ASSERT_EQ(a.samples.size(), b.samples.size());
    EXPECT_EQ(a.actions_played, b.actions_played);
    EXPECT_EQ(a.returns, b.returns);
    for (size_t i = 0; i < a.samples.size(); ++i) {
        EXPECT_EQ(a.samples[i].flat_state, b.samples[i].flat_state) << "tuple " << i;
        EXPECT_EQ(a.samples[i].legal_actions, b.samples[i].legal_actions) << "tuple " << i;
        EXPECT_EQ(a.samples[i].policy_over_legal, b.samples[i].policy_over_legal) << "tuple " << i;
        EXPECT_EQ(a.samples[i].value, b.samples[i].value) << "tuple " << i;
    }
    // One forward per expanded node (EvaluateAndPrior) and one root prior per
    // search: at most sims + 1 per searched decision. Separate Evaluate and
    // Prior calls would need about twice that.
    EXPECT_EQ(forwards[0], forwards[1]);
    EXPECT_GT(forwards[0], a.searched_decisions);
    EXPECT_LE(forwards[0], a.searched_decisions * (cfg.mcts_sims + 1));
    std::cout << "[ V3 self-play (det=weighted, sims=8): " << a.decisions << " decisions, "
              << a.searched_decisions << " searched, " << a.worlds_checked
              << " worlds checked, " << a.world_check_violations << " violations, "
              << forwards[0] << " V3 forwards ]\n";
}

TEST(SelfPlayV3HonestAndDeterministicTest, RunSelfPlayV3FillsTheBufferHonestly) {
    auto game = loadTournamentGame(77);
    ASSERT_NE(game, nullptr);
    auto cfg = honestConfig();
    cfg.max_decisions = 120;
    training::ReplayBuffer buffer(4096);
    ml::V3Model model = smallModel();
    for (bool use_model : {true, false}) {   // V3, then the heuristic bootstrap
        cfg.use_model = use_model;
        std::mt19937 rng(99);
        const auto stats = training::runSelfPlayV3(*game, model, buffer, cfg, rng);
        EXPECT_EQ(stats.games_played, 1);
        EXPECT_EQ(stats.tuples_added, stats.total_decisions);
        EXPECT_GT(stats.worlds_checked, 0);
        EXPECT_EQ(stats.world_check_violations, 0);
    }
}

}  // namespace riftbound::test::self_play_v3
