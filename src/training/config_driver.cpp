#include "training/config_driver.h"

#include "ml/feature_extractor.h"
#include "ml/v3_model.h"
#include "openspiel/action_vocab.h"
#include "openspiel/riftbound_game.h"
#include "rules/deck_validator.h"
#include "training/replay_buffer.h"
#include "training/self_play.h"
#include "training/trainer_v3.h"

#include "open_spiel/spiel.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace riftbound::training {

namespace {

struct DeckPair {
    std::string deck1;
    std::string deck2;
};

DeckPair samplePair(const ::riftbound::config::DeckPools& pools,
                     double mirror_ratio,
                     std::mt19937& rng) {
    std::uniform_real_distribution<double> unit(0.0, 1.0);
    std::uniform_int_distribution<size_t> self_d(0, pools.self.size() - 1);
    const bool mirror = pools.opponent.empty() || unit(rng) < mirror_ratio;
    DeckPair pair;
    pair.deck1 = pools.self[self_d(rng)];
    if (mirror) {
        pair.deck2 = pools.self[self_d(rng)];
    } else {
        std::uniform_int_distribution<size_t> opp_d(0, pools.opponent.size() - 1);
        pair.deck2 = pools.opponent[opp_d(rng)];
    }
    return pair;
}

int gameSeed(int config_seed, int iter, int game) {
    uint32_t x = static_cast<uint32_t>(config_seed) * 1000003u ^
                 static_cast<uint32_t>(iter) * 9176u ^
                 static_cast<uint32_t>(game) * 31337u;
    x %= 1000000000u;
    if (x == 0) x = 1;
    return static_cast<int>(x);
}

std::string gameString(const std::string& registry, const DeckPair& pair, int seed) {
    // No game_mode: the default is duel, which draws each setup battlefield
    // at random. Match would search those two picks and write them into the
    // replay buffer. The registry parameter is accepted and ignored.
    return "riftbound(deck1=" + pair.deck1 +
           ",deck2=" + pair.deck2 +
           ",registry=" + registry +
           ",seed=" + std::to_string(seed) + ")";
}

::riftbound::ml::V3ModelConfig buildV3ModelConfig(
    const ::riftbound::config::ModelConfig& m) {
    ::riftbound::ml::V3ModelConfig out;
    out.input_dim = ::riftbound::ml::kStateFeatureDim;
    out.trunk_hidden = m.trunk_hidden;
    out.trunk_blocks = m.trunk_blocks;
    out.policy_hidden = m.policy_hidden;
    out.value_hidden = m.value_hidden;
    // Per-description head. Not kNumActions (slot * twin plane).
    out.num_action_slots = ::riftbound::openspiel::kNumSlots;
    return out;
}

torch::Device parseDevice(const std::string& s) {
    if (s == "cpu") return torch::kCPU;
    if (s == "cuda" || s == "cuda:0") {
        if (!torch::cuda::is_available()) {
            throw std::runtime_error(
                "training.train_device='" + s +
                "' but this LibTorch build has no CUDA");
        }
        return torch::kCUDA;
    }
    if (s.rfind("cuda:", 0) == 0) {
        if (!torch::cuda::is_available()) {
            throw std::runtime_error("CUDA device requested but LibTorch has no CUDA");
        }
        const int idx = std::stoi(s.substr(5));
        return torch::Device(torch::kCUDA, static_cast<torch::DeviceIndex>(idx));
    }
    throw std::runtime_error("unknown device string: '" + s + "'");
}

void pruneCheckpoints(const std::string& dir, int keep_last_n) {
    if (keep_last_n <= 0) return;
    namespace fs = std::filesystem;
    struct Item { int iter; fs::path path; };
    std::vector<Item> ckpts;
    for (const auto& entry : fs::directory_iterator(dir)) {
        const auto name = entry.path().filename().string();
        if (entry.path().extension() == ".pt" && name.rfind("iter_", 0) == 0) {
            ckpts.push_back({std::stoi(entry.path().stem().string().substr(5)),
                             entry.path()});
        }
    }
    std::sort(ckpts.begin(), ckpts.end(),
              [](const Item& a, const Item& b) { return a.iter < b.iter; });
    while (static_cast<int>(ckpts.size()) > keep_last_n) {
        fs::remove(ckpts.front().path);
        fs::remove(ckpts.front().path.string() + ".config.json");
        ckpts.erase(ckpts.begin());
    }
}

/// Adds the run's legality date to a checkpoint's .config.json (written
/// by TrainerV3::save), so a resumed or evaluated model knows its card pool.
void recordLegalityDate(const std::string& config_json, int legality_date) {
    nlohmann::json j;
    {
        std::ifstream in(config_json);
        if (in) j = nlohmann::json::parse(in, nullptr, /*allow_exceptions=*/false);
    }
    if (!j.is_object()) j = nlohmann::json::object();
    j["legality_date"] = legality_date;
    std::ofstream(config_json) << j.dump(2);
}

const char* exitTag(int reason) {
    switch (reason) {
        case 0: return "term";
        case 1: return "cap";
        case 2: return "stuck";
        default: return "?";
    }
}

}  // namespace

int validateDeckPools(const ::riftbound::config::DeckPools& pools, int legality_date) {
    const auto& db = ::riftbound::openspiel::sharedCards().db;
    // Dated validation: reads no global clock and changes none.
    const int date = resolveLegalityDate(legality_date);
    const DeckValidator validator(db);
    std::string problems;
    int illegal = 0, unloadable = 0;
    auto check = [&](const char* pool, const std::vector<std::string>& paths) {
        for (const auto& path : paths) {
            std::string why;
            try {
                const DeckSubmission deck = DeckValidator::loadFromDeckList(path, db);
                const ValidationResult r = validator.validateOn(deck, date);
                if (r.is_legal) continue;
                // The validator reports a banned card once per copy: list
                // each distinct error once, in order, with its count.
                std::vector<std::pair<std::string, int>> errors;
                for (const auto& e : r.errors) {
                    auto it = std::find_if(errors.begin(), errors.end(),
                                           [&](const auto& x) { return x.first == e; });
                    if (it == errors.end()) errors.emplace_back(e, 1);
                    else ++it->second;
                }
                for (const auto& [e, n] : errors) {
                    why += "\n    " + e + (n > 1 ? " (x" + std::to_string(n) + ")" : "");
                }
                ++illegal;
            } catch (const std::exception& e) {
                why = std::string("\n    does not load: ") + e.what();
                ++unloadable;
            }
            problems += std::string("\n  ") + pool + " pool: " + path + why;
        }
    };
    check("self", pools.self);
    check("opponent", pools.opponent);
    if (illegal + unloadable > 0) {
        throw std::runtime_error("training.deck_pools on " + std::to_string(date) + ": " +
                                 std::to_string(illegal) + " illegal deck(s), " +
                                 std::to_string(unloadable) + " that do not load:" + problems);
    }
    return date;
}

int runConfigTraining(const ::riftbound::config::Config& cfg) {
    if (!cfg.training.has_value()) {
        throw std::runtime_error("runConfigTraining called without a training block");
    }
    const auto& t = *cfg.training;
    if (t.model.kind != "v3") {
        throw std::runtime_error("V3 is the only model this binary trains (kind=" +
                                 t.model.kind + ")");
    }

    // The run's legality date, resolved once (0 = today's UTC date): the
    // pools are validated on it and the weighted prior reads it, so neither
    // follows the clock past a ban date or 00:00 UTC.
    // Fail before anything is built or written: every pool deck must be legal
    // on it.
    const int legality_date = validateDeckPools(t.deck_pools, t.legality_date);
    std::cout << "Legality date: " << legality_date
              << (t.legality_date == 0 ? " (today, UTC)" : " (training.legality_date)")
              << "\n";
    std::cout << "Deck pools: " << t.deck_pools.self.size() << " self + "
              << t.deck_pools.opponent.size() << " opponent lists legal on "
              << legality_date << "\n";

    std::filesystem::create_directories(t.checkpoint_dir);
    auto device = parseDevice(t.train_device);

    // LibTorch threads (self_play.h): one intra-op thread per self-play
    // worker on CPU by default; the trainer's thread keeps its own count.
    // Inter-op is pinned to 1 only when training on CPU: on a GPU device an
    // explicit per-worker count leaves LibTorch's inter-op pool as it is.
    const int torch_threads =
        resolveTorchThreadsPerWorker(t.torch_threads_per_worker, t.train_device);
    if (t.train_device == "cpu" && torch_threads > 0) configureTorchInteropThreadsOnce(1);
    const int train_threads = torch::get_num_threads();
    std::cout << "LibTorch threads: trainer intra-op=" << train_threads
              << "  per self-play worker intra-op="
              << (torch_threads > 0 ? std::to_string(torch_threads) : std::string("default"))
              << "  inter-op=" << torch::get_num_interop_threads() << "\n";

    TrainerConfig train_cfg;
    train_cfg.learning_rate = t.optimizer.lr;
    train_cfg.weight_decay = t.optimizer.weight_decay;
    train_cfg.grad_clip = t.optimizer.grad_clip;

    // Seeded weights: the same config seed builds the same initial model.
    torch::manual_seed(static_cast<uint64_t>(cfg.seed));
    auto v3_cfg = buildV3ModelConfig(t.model);
    ::riftbound::ml::V3Model model(v3_cfg);
    if (t.resume_checkpoint.has_value()) {
        std::cout << "Resuming V3 from " << *t.resume_checkpoint << "\n";
        torch::load(model, *t.resume_checkpoint);
    }
    TrainerV3 trainer(model, train_cfg, device);
    std::cout << "Model architecture: V3 (residual MLP on flat features, "
              << "input_dim=" << v3_cfg.input_dim
              << "  trunk=" << v3_cfg.trunk_blocks << "x" << v3_cfg.trunk_hidden
              << "  policy_slots=" << v3_cfg.num_action_slots
              << "  device=" << t.train_device << ")\n";

    ReplayBuffer buffer(static_cast<size_t>(t.replay_capacity));
    std::mt19937 rng(static_cast<uint32_t>(cfg.seed));

    std::cout << std::fixed << std::setprecision(4);
    std::cout << "Training legend='" << t.legend
              << "'  self_pool=" << t.deck_pools.self.size()
              << "  opp_pool=" << t.deck_pools.opponent.size()
              << "  mirror_ratio=" << t.mirror_ratio << "\n";
    if (t.start_iter > 0) {
        std::cout << "Resuming at iter " << t.start_iter << "\n";
    }

    std::optional<int> bootstrap_ended_at_iter;
    const bool gate_enabled = t.bootstrap_value_loss_threshold > 0.0;
    if (gate_enabled) {
        std::cout << "Bootstrap exit gate: value_loss < "
                  << t.bootstrap_value_loss_threshold
                  << " and iter >= " << t.bootstrap_iters_min
                  << " (cap at iter " << t.bootstrap_iters << ")\n";
    }

    const auto t_total_start = std::chrono::steady_clock::now();
    int completed = 0;
    for (int iter = t.start_iter; iter < t.iterations; ++iter) {
        std::cout << "\n=== iter " << iter << " / " << t.iterations << " ===\n";

        const int bootstrap_cap = bootstrap_ended_at_iter.value_or(t.bootstrap_iters);
        const bool is_bootstrap = iter < bootstrap_cap;

        SelfPlayConfig sp_cfg;
        sp_cfg.num_games = 1;
        sp_cfg.mcts_sims = is_bootstrap ? t.bootstrap_mcts_sims
                                        : t.self_play_agent.sims.value_or(50);
        sp_cfg.max_decisions = t.max_decisions_per_game;
        sp_cfg.uct_c = t.mcts.uct_c;
        sp_cfg.use_model = !is_bootstrap;
        sp_cfg.dirichlet_alpha = t.mcts.dirichlet_alpha;
        sp_cfg.dirichlet_fraction = t.mcts.dirichlet_fraction;
        sp_cfg.temperature = t.mcts.temperature;
        sp_cfg.temperature_drop_at_decision = t.mcts.temperature_drop_at_decision;
        // Honest worlds: drawn from what the acting player knows, the
        // opponent's unseen cards tournament-weighted by default. The prior
        // is the process-wide immutable index, shared by every worker.
        sp_cfg.world = parseSelfPlayWorld(t.mcts.world);
        sp_cfg.det = parseDeterminizerMode(t.mcts.det);
        sp_cfg.det_region = t.mcts.det_region;
        sp_cfg.check_worlds = t.mcts.check_worlds;
        sp_cfg.det_legality_date = legality_date;
        sp_cfg.select = parseSelectionPolicy(t.mcts.select);
        sp_cfg.gumbel_m = t.mcts.gumbel_m;
        sp_cfg.gumbel_c_visit = t.mcts.gumbel_c_visit;
        sp_cfg.gumbel_c_scale = t.mcts.gumbel_c_scale;
        sp_cfg.gumbel_scale = t.mcts.gumbel_scale;
        sp_cfg.gumbel_nonroot = parseGumbelNonRoot(t.mcts.gumbel_nonroot);
        sp_cfg.gumbel_act = parseGumbelAct(t.mcts.gumbel_act);
        sp_cfg.policy_target = resolvePolicyTarget(sp_cfg.select, t.mcts.policy_target);
        sp_cfg.mask_uniform_policy = resolvePolicyMask(sp_cfg.select, t.mcts.policy_mask);
        trainer.setMaskUniformPolicy(sp_cfg.mask_uniform_policy);
        if (sp_cfg.select == SelectionPolicy::Gumbel) {
            sp_cfg.dirichlet_fraction = 0.0;
        }

        // Entropy decays for 10 iterations after bootstrap. The value head
        // is never frozen for V3. Q4: under the improved target the default
        // bonus is 0 (pi' already regularises toward the prior); an explicit
        // training.entropy_coef overrides either way.
        constexpr int kEntropyDecayIters = 10;
        double entropy_coef = 0.0;
        if (t.entropy_coef.has_value()) {
            entropy_coef = *t.entropy_coef;
        } else if (sp_cfg.policy_target != PolicyTarget::Improved) {
            if (is_bootstrap) {
                entropy_coef = 0.02;
            } else {
                const int post = iter - t.bootstrap_iters;
                if (post < kEntropyDecayIters) {
                    entropy_coef = 0.02 * (1.0 - static_cast<double>(post) / kEntropyDecayIters);
                }
            }
        }
        trainer.setEntropyCoef(entropy_coef);
        trainer.setFreezeValueHead(false);

        if (is_bootstrap) {
            std::cout << "  [bootstrap] iter " << iter << " < " << t.bootstrap_iters
                      << " — heuristic ISMCTS (sims=" << sp_cfg.mcts_sims
                      << "), V3 is not in the search\n";
        }
        if (iter == t.start_iter) {
            std::cout << "  self-play search: ISMCTS "
                      << (sp_cfg.select == SelectionPolicy::Gumbel ? "GUMBEL" : "PUCT");
            if (sp_cfg.select == SelectionPolicy::Gumbel) {
                std::cout << " m="
                          << (sp_cfg.gumbel_m == 0 ? "auto" : std::to_string(sp_cfg.gumbel_m))
                          << " c_visit=" << sp_cfg.gumbel_c_visit
                          << " c_scale=" << sp_cfg.gumbel_c_scale
                          << " gscale=" << sp_cfg.gumbel_scale;
            }
            std::cout << "  world=" << t.mcts.world
                      << "  det="
                      << (sp_cfg.world == SelfPlayWorld::Perfect ? "(none)" : t.mcts.det)
                      << "  det_region=" << t.mcts.det_region
                      << "  check_worlds=" << (sp_cfg.check_worlds ? "on" : "off")
                      << "  target=" << toString(sp_cfg.policy_target);
            if (sp_cfg.mask_uniform_policy) std::cout << "  policy_mask=on";
            std::cout << "\n";
            if (sp_cfg.select == SelectionPolicy::Gumbel) {
                std::cout << "  dirichlet_* ignored under select=gumbel (Gumbel root noise)\n";
                if (sp_cfg.gumbel_act == GumbelAct::SH) {
                    std::cout << "  temperature / temperature_drop_at_decision ignored "
                                 "under gumbel_act=sh\n";
                }
            }
            if (t.entropy_coef.has_value()) {
                std::cout << "  entropy_coef=" << *t.entropy_coef
                          << " (training.entropy_coef)\n";
            } else if (sp_cfg.policy_target == PolicyTarget::Improved) {
                std::cout << "  entropy bonus 0 under policy_target=improved "
                             "(override with training.entropy_coef)\n";
            }
        }

        std::vector<SelfPlayJob> jobs;
        jobs.reserve(static_cast<size_t>(t.games_per_iter));
        for (int g = 0; g < t.games_per_iter; ++g) {
            const DeckPair pair = samplePair(t.deck_pools, t.mirror_ratio, rng);
            SelfPlayJob job;
            job.seed = gameSeed(cfg.seed, iter, g);
            job.game = ::open_spiel::LoadGame(gameString(cfg.registry, pair, job.seed));
            if (!job.game) {
                throw std::runtime_error("LoadGame(\"riftbound\") returned null");
            }
            jobs.push_back(std::move(job));
        }

        const auto t_sp_start = std::chrono::steady_clock::now();
        const SelfPlayStats agg = runSelfPlayPool(
            jobs, model, buffer, sp_cfg, t.num_self_play_workers, torch_threads, iter, nullptr,
            [&](int g, const SelfPlayStats& s, const SelfPlayStats& so_far, double game_secs) {
                const char* outcome = s.p1_wins ? "P1" : s.p2_wins ? "P2"
                                                      : s.draws     ? "draw"
                                                                    : "?";
                std::cout << "  [iter " << iter << "] game " << (g + 1) << "/"
                          << t.games_per_iter
                          << "  dec=" << s.total_decisions
                          << "  result=" << outcome
                          << "  exit=" << exitTag(s.last_exit_reason)
                          << "  iter_WLD=" << so_far.p1_wins << "/" << so_far.p2_wins
                          << "/" << so_far.draws
                          << "  buf=" << buffer.size()
                          << "  (" << game_secs << "s)\n"
                          << std::flush;
            });
        // Workers set their own intra-op count; the trainer's thread keeps
        // its own, and this puts the process default back to it as well.
        if (torch_threads > 0) torch::set_num_threads(train_threads);

        const auto sp_secs = std::chrono::duration<double>(
                                 std::chrono::steady_clock::now() - t_sp_start)
                                 .count();
        std::cout << "  self-play: " << agg.games_played << " games, "
                  << agg.tuples_added << " tuples, W/L/D="
                  << agg.p1_wins << "/" << agg.p2_wins << "/" << agg.draws
                  << "  exit_term/cap/stuck="
                  << agg.exit_terminal << "/" << agg.exit_cap << "/" << agg.exit_stuck
                  << "  avg_dec="
                  << (agg.games_played > 0 ? agg.total_decisions / agg.games_played : 0)
                  << "  (" << sp_secs << "s)\n";
        if (agg.worlds_checked > 0) {
            std::cout << "  world checks: " << agg.worlds_checked << " worlds, "
                      << agg.world_check_violations << " violations\n";
        }
        if (sp_cfg.mask_uniform_policy) {
            std::cout << "  policy mask: " << agg.uniform_target_tuples << "/"
                      << agg.tuples_added
                      << " tuples skipped (uniform target, unsearched or chosen=-1)\n";
        }

        if (buffer.size() < static_cast<size_t>(t.batch_size)) {
            std::cout << "  buffer too small (" << buffer.size()
                      << " < batch_size " << t.batch_size << ") — skipping train\n";
            ++completed;
            continue;
        }

        const auto t_tr_start = std::chrono::steady_clock::now();
        double sum_pl = 0, sum_vl = 0, sum_tl = 0;
        double sum_policy_rows = 0, sum_masked_frac = 0, sum_batch = 0;
        for (int s = 0; s < t.train_steps_per_iter; ++s) {
            auto batch = buffer.sample(static_cast<size_t>(t.batch_size), rng);
            const auto st = trainer.step(batch);
            sum_pl += st.policy_loss;
            sum_vl += st.value_loss;
            sum_tl += st.total_loss;
            sum_policy_rows += st.n_policy_rows;
            sum_masked_frac += st.masked_fraction;
            sum_batch += static_cast<double>(batch.size());
        }
        const auto tr_secs = std::chrono::duration<double>(
                                 std::chrono::steady_clock::now() - t_tr_start)
                                 .count();
        if (t.train_steps_per_iter > 0) {
            const double n = static_cast<double>(t.train_steps_per_iter);
            std::cout << "  train:     " << t.train_steps_per_iter << " steps, "
                      << "loss policy=" << (sum_pl / n)
                      << " value=" << (sum_vl / n)
                      << " total=" << (sum_tl / n);
            if (trainer.maskUniformPolicy()) {
                std::cout << "  n_policy_rows=" << (sum_policy_rows / n)
                          << "/" << (sum_batch / n)
                          << " mask=" << (sum_masked_frac / n);
            }
            std::cout << "  (" << tr_secs << "s)\n";
        }

        if (gate_enabled && !bootstrap_ended_at_iter.has_value() && is_bootstrap &&
            t.train_steps_per_iter > 0) {
            const double last_value_loss = sum_vl / t.train_steps_per_iter;
            if (iter + 1 >= t.bootstrap_iters_min &&
                last_value_loss < t.bootstrap_value_loss_threshold) {
                bootstrap_ended_at_iter = iter + 1;
                std::cout << "  [gate] value_loss " << last_value_loss
                          << " < " << t.bootstrap_value_loss_threshold
                          << " — bootstrap ends at iter " << (iter + 1) << "\n";
            }
        }

        if (t.checkpoint_every_iter > 0 &&
            (iter % t.checkpoint_every_iter == 0 || iter == t.iterations - 1)) {
            const auto path = t.checkpoint_dir + "/iter_" + std::to_string(iter) + ".pt";
            trainer.save(path);
            recordLegalityDate(path + ".config.json", legality_date);
            std::cout << "  saved " << path << "\n";
            pruneCheckpoints(t.checkpoint_dir, t.keep_last_n);
        }
        ++completed;
    }

    const auto total_secs = std::chrono::duration<double>(
                                std::chrono::steady_clock::now() - t_total_start)
                                .count();
    std::cout << "\nDone. " << completed << " iterations in " << total_secs << "s\n";
    return completed;
}

}  // namespace riftbound::training
