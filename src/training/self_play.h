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
#include <functional>
#include <memory>
#include <random>
#include <string>
#include <vector>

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

// ─── LibTorch threads per self-play worker ─────────────────────────────────
//
// A self-play worker evaluates one position at a time (a batch of one). With
// LibTorch's default intra-op pool (one OpenMP thread per core) every worker
// fans each forward out over all cores, and N workers oversubscribe the box
// N-fold (measured ~12x slower per forward on 8 cores). One intra-op thread
// per worker avoids that.
//
// LibTorch 2.5.1 (OpenMP backend), verified on the box: `set_num_threads(n)`
// sets the CALLING thread's OpenMP thread count (and MKL's, thread-locally)
// at once, and stores n as the process default that a thread which has not
// yet run a parallel op picks up on its first one. A thread that already
// ran one (the trainer's main thread) keeps its own count. So each worker
// calls it at the start of its task, and the main thread restores its own
// count after the pool (see runConfigTraining).

/// The intra-op thread count a worker sets. `configured`:
/// -1 (default, auto): 1 when `train_device` is "cpu", else 0;
///  0: leave LibTorch's default (GPU behaviour is unchanged);
///  n > 0: n.
int resolveTorchThreadsPerWorker(int configured, const std::string& train_device);

/// torch::set_num_threads(threads) on the calling thread; nothing when
/// threads <= 0.
void applyTorchThreadsPerWorker(int threads);

/// torch::set_num_interop_threads(threads), at most once per process
/// (std::call_once). LibTorch allows it only before the inter-op pool has
/// started, so a refusal is caught and reported, never fatal. Returns
/// whether this process's first call set it. Self-play does not use the
/// inter-op pool (no at::launch / torch::jit::fork); this only keeps it
/// from being sized to every core.
bool configureTorchInteropThreadsOnce(int threads);

// ─── A pool of self-play workers ───────────────────────────────────────────

struct SelfPlayJob {
    std::shared_ptr<const ::open_spiel::Game> game;
    /// Seeds the job's own std::mt19937, so a job plays the same game
    /// whichever worker runs it.
    int seed = 1;
};

/// Called once per finished game, under the pool's stats lock (calls do not
/// overlap): the job's index, that game's stats, the iteration's running
/// total including it, and the game's wall time in seconds.
using SelfPlayGameCallback =
    std::function<void(int job, const SelfPlayStats& game,
                       const SelfPlayStats& so_far, double seconds)>;

/// Runs every job (one game each, `runSelfPlayV3`) on `workers` threads
/// that share `model` and `buffer`. Each worker task first applies
/// `torch_threads_per_worker` (applyTorchThreadsPerWorker). Returns the
/// summed stats, with last_exit_reason the highest-index job's (not the
/// job that finished last: the result does not depend on worker timing);
/// `per_game` (optional) gets each job's own stats, by job index. The
/// `so_far` passed to `on_game` is the running sum in completion order.
/// The first exception thrown by a game is rethrown after the pool has
/// joined.
SelfPlayStats runSelfPlayPool(const std::vector<SelfPlayJob>& jobs,
                              const ::riftbound::ml::V3Model& model,
                              ReplayBuffer& buffer,
                              const SelfPlayConfig& cfg,
                              int workers,
                              int torch_threads_per_worker,
                              int iter = -1,
                              std::vector<SelfPlayStats>* per_game = nullptr,
                              const SelfPlayGameCallback& on_game = {});

/// Adds `game` into `total` (every counter; last_exit_reason is `game`'s).
void accumulate(SelfPlayStats& total, const SelfPlayStats& game);

}  // namespace riftbound::training
