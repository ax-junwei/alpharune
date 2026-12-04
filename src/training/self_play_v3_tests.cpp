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
#include "rules/deck_validator.h"
#include "training/config_driver.h"
#include "training/replay_buffer.h"
#include "training/self_play.h"
#include "training/self_play_game.h"
#include "training/trainer_v3.h"
#include "agents/alpha_model_evaluator.h"
#include "config/config.h"

#include "open_spiel/spiel.h"

#include <nlohmann/json.hpp>

#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <iostream>
#include <mutex>
#include <numeric>
#include <set>
#include <string>
#include <thread>
#include <vector>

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
        EXPECT_EQ(a.samples[i].skip_policy, b.samples[i].skip_policy) << "tuple " << i;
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

TEST(SelfPlayPoolTest, TwoWorkersCountTuplesPerGame) {
    auto cfg = honestConfig();
    cfg.mcts_sims = 4;
    ml::V3Model model = smallModel();
    std::vector<training::SelfPlayJob> jobs;
    for (int seed : {11, 12, 13, 14}) {
        training::SelfPlayJob job;
        job.game = loadTournamentGame(seed);
        ASSERT_NE(job.game, nullptr);
        job.seed = seed * 101;
        jobs.push_back(job);
    }
    for (bool use_model : {false, true}) {   // the heuristic bootstrap, then V3
        cfg.use_model = use_model;
        // Long enough for the heuristic games to end on their own (different
        // lengths per game); V3 games are capped to keep the test short.
        cfg.max_decisions = use_model ? 40 : 600;
        training::ReplayBuffer buffer(1 << 16);
        std::vector<training::SelfPlayStats> per_game;
        int callbacks = 0;
        int64_t last_running = 0;
        // on_game runs on the worker that played the job (under the pool's
        // lock): the ids show that two threads, neither the test's, ran games.
        std::set<std::thread::id> game_threads;
        const training::SelfPlayStats total = training::runSelfPlayPool(
            jobs, model, buffer, cfg, /*workers=*/2, /*torch_threads_per_worker=*/1, 0,
            &per_game,
            [&](int job, const training::SelfPlayStats& game,
                const training::SelfPlayStats& so_far, double) {
                ++callbacks;
                game_threads.insert(std::this_thread::get_id());
                EXPECT_GE(job, 0);
                EXPECT_EQ(game.games_played, 1);
                EXPECT_EQ(so_far.tuples_added, last_running + game.tuples_added);
                last_running = so_far.tuples_added;
            });
        ASSERT_EQ(per_game.size(), jobs.size());
        EXPECT_EQ(callbacks, static_cast<int>(jobs.size()));
        EXPECT_EQ(game_threads.size(), 2u) << "games ran on " << game_threads.size()
                                           << " distinct thread(s)";
        EXPECT_EQ(game_threads.count(std::this_thread::get_id()), 0u);
        // The last job's, by index, whichever worker finished last.
        EXPECT_EQ(total.last_exit_reason, per_game.back().last_exit_reason);
        int64_t sum_tuples = 0, sum_decisions = 0;
        for (size_t g = 0; g < per_game.size(); ++g) {
            const auto& s = per_game[g];
            EXPECT_EQ(s.games_played, 1) << "game " << g;
            EXPECT_GT(s.total_decisions, 0) << "game " << g;
            EXPECT_EQ(s.tuples_added, s.total_decisions) << "game " << g;
            EXPECT_EQ(s.world_check_violations, 0) << "game " << g;
            sum_tuples += s.tuples_added;
            sum_decisions += s.total_decisions;
        }
        EXPECT_EQ(total.games_played, static_cast<int>(jobs.size()));
        EXPECT_EQ(total.tuples_added, sum_tuples);
        EXPECT_EQ(total.total_decisions, sum_decisions);
        EXPECT_EQ(last_running, sum_tuples);
        EXPECT_EQ(buffer.total_pushes(), sum_tuples);
        EXPECT_EQ(static_cast<int64_t>(buffer.size()), sum_tuples);

        // Each job plays the same game on one worker: the 2-worker accounting
        // is per game, not an artefact of the interleaving.
        training::ReplayBuffer solo_buffer(1 << 16);
        std::vector<training::SelfPlayStats> solo;
        training::runSelfPlayPool(jobs, model, solo_buffer, cfg, 1, 1, 0, &solo);
        ASSERT_EQ(solo.size(), per_game.size());
        for (size_t g = 0; g < solo.size(); ++g) {
            EXPECT_EQ(solo[g].tuples_added, per_game[g].tuples_added) << "game " << g;
            EXPECT_EQ(solo[g].total_decisions, per_game[g].total_decisions) << "game " << g;
            EXPECT_EQ(solo[g].searched_decisions, per_game[g].searched_decisions) << "game " << g;
        }
        std::cout << "[ 2-worker pool (" << (use_model ? "V3" : "heuristic") << "): "
                  << jobs.size() << " games, " << sum_tuples << " tuples (per game:";
        for (const auto& s : per_game) std::cout << ' ' << s.tuples_added;
        std::cout << "), "
                  << buffer.total_pushes() << " buffer pushes ]\n";
    }
}

TEST(TorchThreadsPerWorkerTest, AutoIsOneOnCpuAndAWorkersSettingIsItsOwn) {
    EXPECT_EQ(training::resolveTorchThreadsPerWorker(-1, "cpu"), 1);
    EXPECT_EQ(training::resolveTorchThreadsPerWorker(-1, "cuda:0"), 0);
    EXPECT_EQ(training::resolveTorchThreadsPerWorker(0, "cpu"), 0);
    EXPECT_EQ(training::resolveTorchThreadsPerWorker(3, "cuda:0"), 3);

    const int original_threads = torch::get_num_threads();
    torch::set_num_threads(2);
    const int main_threads = torch::get_num_threads();
    ASSERT_EQ(main_threads, 2);
    int seen = -1;
    std::thread worker([&] {
        training::applyTorchThreadsPerWorker(1);
        seen = torch::get_num_threads();
    });
    worker.join();
    EXPECT_EQ(seen, 1);
    EXPECT_EQ(torch::get_num_threads(), main_threads);   // the worker's own thread only
    int untouched = -1;
    std::thread other([&] {
        training::applyTorchThreadsPerWorker(0);   // 0: leave it
        untouched = torch::get_num_threads();
    });
    other.join();
    EXPECT_GE(untouched, 1);
    torch::set_num_threads(original_threads);   // as the test found it
    EXPECT_EQ(torch::get_num_threads(), original_threads);
}

TEST(DeckPoolValidationTest, AnIllegalPoolDeckFailsFastWithItsNameAndErrors) {
    config::DeckPools pools;
    pools.self = {repoRoot() + "/decks/missfortune.txt"};
    pools.opponent = {repoRoot() + "/decks/khazix.txt"};
    EXPECT_EQ(training::validateDeckPools(pools, 20261123), 20261123);   // the date it used
    EXPECT_EQ(training::validateDeckPools(pools, 0), utcCalendarDate());  // 0: today, UTC

    // The pre-ban Yasuo list (3 Stellacorn Herder, banned from 20261123) is
    // kept as a fixture: legal on 20261122, illegal on 20261123.
    pools.opponent.push_back(repoRoot() + "/tests/fixtures/decks/yasuo_546_prebans.txt");
    EXPECT_NO_THROW(training::validateDeckPools(pools, 20261122));
    const int before = legalityDate();
    try {
        training::validateDeckPools(pools, 20261123);
        ADD_FAILURE() << "an illegal opponent deck was accepted";
    } catch (const std::runtime_error& e) {
        const std::string what = e.what();
        EXPECT_NE(what.find("opponent pool"), std::string::npos) << what;
        EXPECT_NE(what.find("yasuo_546_prebans.txt"), std::string::npos) << what;
        // One line per distinct error, with its count (3 copies).
        EXPECT_NE(what.find("Banned card in main deck: Stellacorn Herder (x3)"),
                  std::string::npos) << what;
        EXPECT_NE(what.find("on 20261123: 1 illegal deck(s), 0 that do not load"),
                  std::string::npos) << what;
        EXPECT_EQ(what.find("khazix.txt"), std::string::npos) << what;
    }
    EXPECT_EQ(legalityDate(), before);   // dated validation leaves the clock alone

    pools.self.push_back(repoRoot() + "/decks/no_such_deck.txt");
    try {
        training::validateDeckPools(pools, 20261123);
        ADD_FAILURE() << "a missing self deck was accepted";
    } catch (const std::runtime_error& e) {
        const std::string what = e.what();
        // A deck that does not load is counted apart from illegal ones.
        EXPECT_NE(what.find("1 illegal deck(s), 1 that do not load"), std::string::npos) << what;
        EXPECT_NE(what.find("self pool"), std::string::npos) << what;
        EXPECT_NE(what.find("does not load"), std::string::npos) << what;
    }
}

training::SelfPlayConfig gumbelHonestConfig() {
    auto cfg = honestConfig();
    cfg.select = SelectionPolicy::Gumbel;
    cfg.policy_target = training::PolicyTarget::Improved;
    cfg.gumbel_act = training::GumbelAct::SH;
    return cfg;
}

TEST(SelfPlayV3HonestAndDeterministicTest, V3GumbelGameIsHonestRepeatableAndSinglePass) {
    auto game = loadTournamentGame(2026);
    ASSERT_NE(game, nullptr);
    const auto cfg = gumbelHonestConfig();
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
        ASSERT_EQ(s.policy_over_legal.size(), s.legal_actions.size());
        double sum = 0.0;
        for (float p : s.policy_over_legal) sum += p;
        EXPECT_NEAR(sum, 1.0, 1e-5) << "tuple " << i;
    }
    ASSERT_EQ(a.samples.size(), b.samples.size());
    EXPECT_EQ(a.actions_played, b.actions_played);
    EXPECT_EQ(a.returns, b.returns);
    for (size_t i = 0; i < a.samples.size(); ++i) {
        EXPECT_EQ(a.samples[i].flat_state, b.samples[i].flat_state) << "tuple " << i;
        EXPECT_EQ(a.samples[i].legal_actions, b.samples[i].legal_actions) << "tuple " << i;
        EXPECT_EQ(a.samples[i].policy_over_legal, b.samples[i].policy_over_legal) << "tuple " << i;
        EXPECT_EQ(a.samples[i].skip_policy, b.samples[i].skip_policy) << "tuple " << i;
        EXPECT_EQ(a.samples[i].value, b.samples[i].value) << "tuple " << i;
    }
    EXPECT_EQ(forwards[0], forwards[1]);
    EXPECT_GT(forwards[0], a.searched_decisions);
    EXPECT_LE(forwards[0], a.searched_decisions * (cfg.mcts_sims + 1));
    std::cout << "[ V3 Gumbel self-play (target=improved, act=sh, sims=8): "
              << a.decisions << " decisions, " << a.searched_decisions << " searched, "
              << a.worlds_checked << " worlds checked, " << a.world_check_violations
              << " violations, " << forwards[0] << " V3 forwards ]\n";
}

std::string writePatchedSmoke(const std::function<void(nlohmann::json&)>& patch,
                              const std::string& name) {
    const std::string src = repoRoot() + "/configs/smoke_miss_fortune_v3.json";
    std::ifstream in(src);
    nlohmann::json j;
    in >> j;
    patch(j);
    const auto dir = std::filesystem::temp_directory_path() / "alpharune-prb-cfg";
    std::filesystem::create_directories(dir);
    const auto outp = dir / name;
    std::ofstream out(outp);
    out << j.dump(2);
    return outp.string();
}

TEST(ConfigParseTest, DefaultsStayPuctVisitsAutoWhenKeysAreAbsent) {
    const auto cfg = config::parseConfig(repoRoot() + "/configs/smoke_miss_fortune_v3.json");
    ASSERT_TRUE(cfg.training.has_value());
    const auto& m = cfg.training->mcts;
    EXPECT_EQ(m.select, "puct");
    EXPECT_EQ(m.policy_target, "auto");
    EXPECT_EQ(m.gumbel_act, "sh");
    EXPECT_EQ(m.gumbel_m, 0);
    EXPECT_EQ(m.gumbel_scale, 1.0);
    EXPECT_EQ(m.gumbel_c_scale, 1.0);
    EXPECT_FALSE(cfg.training->entropy_coef.has_value());
}

TEST(ConfigParseTest, GumbelKeysParseAndSelfPlayAgentWins) {
    const auto path = writePatchedSmoke(
        [](nlohmann::json& j) {
            j["training"]["mcts"]["select"] = "puct";
            j["training"]["mcts"]["policy_target"] = "visits";
            j["training"]["mcts"]["gumbel_m"] = 4;
            j["training"]["mcts"]["gumbel_c_scale"] = 0.1;
            j["training"]["self_play_agent"]["select"] = "gumbel";
            j["training"]["self_play_agent"]["policy_target"] = "improved";
            j["training"]["self_play_agent"]["gumbel_m"] = 8;
            j["training"]["self_play_agent"]["gumbel_c_scale"] = 1.0;
            j["training"]["self_play_agent"]["gumbel_act"] = "sh";
            j["training"]["entropy_coef"] = 0.01;
        },
        "agent-wins.json");
    const auto cfg = config::parseConfig(path);
    const auto& m = cfg.training->mcts;
    EXPECT_EQ(m.select, "gumbel");
    EXPECT_EQ(m.policy_target, "improved");
    EXPECT_EQ(m.gumbel_m, 8);
    EXPECT_EQ(m.gumbel_c_scale, 1.0);
    EXPECT_EQ(m.gumbel_act, "sh");
    ASSERT_TRUE(cfg.training->entropy_coef.has_value());
    EXPECT_NEAR(*cfg.training->entropy_coef, 0.01, 1e-12);
}

TEST(ConfigParseTest, ImprovedTargetWithoutGumbelIsRejected) {
    const auto path = writePatchedSmoke(
        [](nlohmann::json& j) {
            j["training"]["mcts"]["select"] = "puct";
            j["training"]["mcts"]["policy_target"] = "improved";
        },
        "improved-puct.json");
    EXPECT_THROW(config::parseConfig(path), config::ConfigError);
}

TEST(ConfigParseTest, UctSelectIsRejectedForSelfPlay) {
    const auto path = writePatchedSmoke(
        [](nlohmann::json& j) { j["training"]["mcts"]["select"] = "uct"; },
        "uct.json");
    EXPECT_THROW(config::parseConfig(path), config::ConfigError);
}

TEST(ConfigParseTest, NegativeGumbelMIsRejected) {
    const auto path = writePatchedSmoke(
        [](nlohmann::json& j) {
            j["training"]["mcts"]["select"] = "gumbel";
            j["training"]["mcts"]["gumbel_m"] = -1;
        },
        "neg-m.json");
    EXPECT_THROW(config::parseConfig(path), config::ConfigError);
}

TEST(TrainerV3PolicyMaskTest, UniformTargetTuplesAreLeftOutOfThePolicyLoss) {
    training::TrainerConfig cfg;
    cfg.entropy_coef = 0.0;
    cfg.mask_uniform_policy = true;

    auto make_sample = [](bool skip) {
        training::ReplaySample s;
        s.flat_state.assign(static_cast<size_t>(ml::kStateFeatureDim), 0.0f);
        s.legal_actions = {0, 1, 2};
        s.policy_over_legal = {0.5f, 0.3f, 0.2f};
        s.value = 1.0f;
        s.skip_policy = skip;
        return s;
    };
    const auto kept = make_sample(false);
    const auto skipped = make_sample(true);

    {
        torch::manual_seed(7);
        training::TrainerV3 trainer(smallModel(), cfg);
        const auto st = trainer.step({skipped, skipped, skipped});
        EXPECT_EQ(st.policy_loss, 0.0f)
            << "an all-uniform-target batch must not train the policy";
        EXPECT_TRUE(std::isfinite(st.value_loss));
        EXPECT_GT(st.value_loss, 0.0f);
        EXPECT_TRUE(std::isfinite(st.total_loss));
        EXPECT_EQ(st.n_policy_rows, 0);
        EXPECT_FLOAT_EQ(st.masked_fraction, 1.0f);
    }
    {
        torch::manual_seed(7);
        training::TrainerV3 trainer(smallModel(), cfg);
        const auto st = trainer.step({kept, skipped, kept});
        EXPECT_GT(st.policy_loss, 0.0f);
        EXPECT_TRUE(std::isfinite(st.policy_loss));
        EXPECT_TRUE(std::isfinite(st.value_loss));
        EXPECT_TRUE(std::isfinite(st.total_loss));
        EXPECT_EQ(st.n_policy_rows, 2);
        EXPECT_FLOAT_EQ(st.masked_fraction, 1.0f / 3.0f);
    }
}

// torch::where backprops through both branches, so an all-masked policy
// mean of the form where(keep_sum>0, sum/keep_sum, 0) still evaluates
// 0/0 on the backward of the unused branch and writes NaNs into the
// weights. This test takes one AdamW step on a fully skipped batch and
// requires every parameter and gradient to stay finite.
TEST(TrainerV3PolicyMaskTest, AnAllMaskedBatchKeepsFiniteParametersAndGradients) {
    training::TrainerConfig cfg;
    cfg.entropy_coef = 0.02;  // exercise the entropy mean as well
    cfg.mask_uniform_policy = true;

    auto skipped = [] {
        training::ReplaySample s;
        s.flat_state.assign(static_cast<size_t>(ml::kStateFeatureDim), 0.0f);
        s.legal_actions = {0, 1, 2};
        s.policy_over_legal = {0.5f, 0.3f, 0.2f};
        s.value = 1.0f;
        s.skip_policy = true;
        return s;
    }();

    torch::manual_seed(7);
    training::TrainerV3 trainer(smallModel(), cfg);
    const auto st = trainer.step({skipped, skipped, skipped});
    EXPECT_EQ(st.policy_loss, 0.0f);
    EXPECT_TRUE(std::isfinite(st.policy_loss));
    EXPECT_TRUE(std::isfinite(st.value_loss));
    EXPECT_TRUE(std::isfinite(st.total_loss));
    EXPECT_EQ(st.n_policy_rows, 0);
    EXPECT_FLOAT_EQ(st.masked_fraction, 1.0f);

    int n_params = 0;
    for (const auto& param : trainer.model()->parameters()) {
        ++n_params;
        ASSERT_TRUE(param.defined());
        EXPECT_TRUE(torch::all(torch::isfinite(param)).item<bool>())
            << "parameter is not finite after an all-masked step";
        ASSERT_TRUE(param.grad().defined())
            << "parameter has no gradient after an all-masked step";
        EXPECT_TRUE(torch::all(torch::isfinite(param.grad())).item<bool>())
            << "gradient is not finite after an all-masked step";
    }
    EXPECT_GT(n_params, 0);
}

namespace {

/// Three rows with distinct, non-uniform targets over three actions, so a
/// masked row carries a nonzero cross-entropy (unlike a forced row).
std::vector<training::ReplaySample> mixedMaskBatch(bool mark) {
    std::vector<training::ReplaySample> batch;
    const std::vector<std::vector<float>> targets = {
        {0.7f, 0.2f, 0.1f}, {0.1f, 0.1f, 0.8f}, {0.3f, 0.4f, 0.3f}};
    for (size_t r = 0; r < targets.size(); ++r) {
        training::ReplaySample s;
        s.flat_state.assign(static_cast<size_t>(ml::kStateFeatureDim), 0.0f);
        s.flat_state[r] = 1.0f;  // distinct rows
        s.legal_actions = {0, 1, 2};
        s.policy_over_legal = targets[r];
        s.value = r == 0 ? 1.0f : -0.5f;
        s.skip_policy = mark && r == 1;
        batch.push_back(std::move(s));
    }
    return batch;
}

/// Policy loss of each row alone, from the same initial weights.
std::vector<float> perRowPolicyLoss(const training::TrainerConfig& cfg,
                                    const std::vector<training::ReplaySample>& batch) {
    std::vector<float> out;
    for (const auto& s : batch) {
        training::TrainerConfig one = cfg;
        one.mask_uniform_policy = false;
        torch::manual_seed(7);
        training::TrainerV3 trainer(smallModel(), one);
        auto row = s;
        row.skip_policy = false;
        out.push_back(trainer.step({row}).policy_loss);
    }
    return out;
}

std::vector<torch::Tensor> paramsOf(training::TrainerV3& t) {
    std::vector<torch::Tensor> out;
    for (const auto& p : t.model()->parameters()) out.push_back(p.detach().clone());
    return out;
}

}  // namespace

// Mask off (the default): skip_policy is ignored and the step is the
// pre-S2 one, op for op: a batch with marked rows trains bit-identically
// to the same batch unmarked, and the policy loss is the mean over all
// rows.
TEST(TrainerV3PolicyMaskTest, MaskOffIsThePreS2LossAndIgnoresSkipPolicy) {
    training::TrainerConfig cfg;
    cfg.entropy_coef = 0.02;
    ASSERT_FALSE(cfg.mask_uniform_policy) << "the mask must default to off";

    torch::manual_seed(7);
    training::TrainerV3 marked(smallModel(), cfg);
    const auto sm = marked.step(mixedMaskBatch(/*mark=*/true));
    torch::manual_seed(7);
    training::TrainerV3 unmarked(smallModel(), cfg);
    const auto su = unmarked.step(mixedMaskBatch(/*mark=*/false));

    EXPECT_EQ(sm.policy_loss, su.policy_loss);
    EXPECT_EQ(sm.value_loss, su.value_loss);
    EXPECT_EQ(sm.total_loss, su.total_loss);
    EXPECT_EQ(sm.n_policy_rows, 3);
    EXPECT_EQ(sm.masked_fraction, 0.0f);
    const auto pm = paramsOf(marked);
    const auto pu = paramsOf(unmarked);
    ASSERT_EQ(pm.size(), pu.size());
    for (size_t i = 0; i < pm.size(); ++i) {
        EXPECT_TRUE(torch::equal(pm[i], pu[i])) << "parameter " << i << " differs";
    }

    const auto rows = perRowPolicyLoss(cfg, mixedMaskBatch(true));
    const float mean_all = (rows[0] + rows[1] + rows[2]) / 3.0f;
    EXPECT_NEAR(sm.policy_loss, mean_all, 1e-5f);
    EXPECT_GT(rows[1], 0.0f) << "the marked row must carry policy loss for this test";
}

// Mask on: the marked row leaves the policy mean, which is then over the
// two kept rows; value MSE still uses every row.
TEST(TrainerV3PolicyMaskTest, MaskOnAveragesOnlyTheKeptRows) {
    training::TrainerConfig cfg;
    cfg.entropy_coef = 0.0;
    cfg.mask_uniform_policy = true;

    torch::manual_seed(7);
    training::TrainerV3 on(smallModel(), cfg);
    const auto s_on = on.step(mixedMaskBatch(true));
    training::TrainerConfig off_cfg = cfg;
    off_cfg.mask_uniform_policy = false;
    torch::manual_seed(7);
    training::TrainerV3 off(smallModel(), off_cfg);
    const auto s_off = off.step(mixedMaskBatch(true));

    const auto rows = perRowPolicyLoss(cfg, mixedMaskBatch(true));
    EXPECT_NEAR(s_on.policy_loss, (rows[0] + rows[2]) / 2.0f, 1e-5f);
    EXPECT_NEAR(s_off.policy_loss, (rows[0] + rows[1] + rows[2]) / 3.0f, 1e-5f);
    EXPECT_NE(s_on.policy_loss, s_off.policy_loss);
    EXPECT_EQ(s_on.value_loss, s_off.value_loss) << "value MSE uses every row either way";
    EXPECT_EQ(s_on.n_policy_rows, 2);
    EXPECT_FLOAT_EQ(s_on.masked_fraction, 1.0f / 3.0f);
}

TEST(ConfigParseTest, PolicyMaskDefaultsToAutoAndResolvesOnOnlyUnderGumbel) {
    const auto cfg = config::parseConfig(repoRoot() + "/configs/smoke_miss_fortune_v3.json");
    EXPECT_EQ(cfg.training->mcts.policy_mask, "auto");
    EXPECT_FALSE(training::resolvePolicyMask(SelectionPolicy::PUCT, "auto"));
    EXPECT_TRUE(training::resolvePolicyMask(SelectionPolicy::Gumbel, "auto"));
    EXPECT_TRUE(training::resolvePolicyMask(SelectionPolicy::PUCT, "on"));
    EXPECT_FALSE(training::resolvePolicyMask(SelectionPolicy::Gumbel, "off"));
    EXPECT_THROW(training::resolvePolicyMask(SelectionPolicy::Gumbel, "yes"),
                 std::invalid_argument);
    EXPECT_FALSE(training::SelfPlayConfig{}.mask_uniform_policy);

    const auto on = writePatchedSmoke(
        [](nlohmann::json& j) { j["training"]["mcts"]["policy_mask"] = "on"; }, "mask-on.json");
    EXPECT_EQ(config::parseConfig(on).training->mcts.policy_mask, "on");
    const auto bad = writePatchedSmoke(
        [](nlohmann::json& j) { j["training"]["mcts"]["policy_mask"] = "maybe"; },
        "mask-bad.json");
    EXPECT_THROW(config::parseConfig(bad), config::ConfigError);
}

// model=PATH: every bad checkpoint is a one-line std::runtime_error that
// names the path (no torch stack trace); a real one loads.
TEST(AlphaModelEvaluatorTest, BadCheckpointsGiveOneLineErrorsAndAGoodOneLoads) {
    namespace fs = std::filesystem;
    const fs::path dir = fs::temp_directory_path() / "alpharune_model_errors";
    fs::remove_all(dir);
    fs::create_directories(dir / "a_dir.pt");
    auto expectError = [](const std::string& path, const std::string& needle) {
        try {
            (void)makeAlphaModelEvaluator(path);
            ADD_FAILURE() << path << " loaded";
        } catch (const std::runtime_error& e) {
            const std::string what = e.what();
            EXPECT_NE(what.find("alpha model='" + path + "'"), std::string::npos) << what;
            EXPECT_NE(what.find(needle), std::string::npos) << what;
            EXPECT_EQ(what.find('\n'), std::string::npos) << "multi-line: " << what;
        }
    };
    expectError((dir / "missing.pt").string(), "file not found");
    expectError((dir / "a_dir.pt").string(), "is a directory");

    const std::string no_side = (dir / "no_sidecar.pt").string();
    std::ofstream(no_side) << "x";
    expectError(no_side, "no sidecar");

    const std::string bad_json = (dir / "bad_json.pt").string();
    std::ofstream(bad_json) << "x";
    std::ofstream(bad_json + ".config.json") << "{not json";
    expectError(bad_json, "not valid JSON");

    const std::string v2 = (dir / "v2.pt").string();
    std::ofstream(v2) << "x";
    std::ofstream(v2 + ".config.json") << R"({"kind":"v2"})";
    expectError(v2, "not kind \"v3\"");

    // A real checkpoint, then the same weights truncated.
    training::TrainerConfig cfg;
    torch::manual_seed(7);
    training::TrainerV3 trainer(smallModel(), cfg);
    const std::string good = (dir / "good.pt").string();
    trainer.save(good);
    EXPECT_NE(makeAlphaModelEvaluator(good), nullptr);

    const std::string corrupt = (dir / "corrupt.pt").string();
    {
        std::ifstream in(good, std::ios::binary);
        std::string bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        std::ofstream(corrupt, std::ios::binary) << bytes.substr(0, bytes.size() / 3);
    }
    fs::copy_file(good + ".config.json", corrupt + ".config.json");
    expectError(corrupt, "not a loadable V3 checkpoint");
    fs::remove_all(dir);
}

}  // namespace riftbound::test::self_play_v3
