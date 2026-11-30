#pragma once
/// @file batch_runner.h
/// Parallel game execution via boost::asio::thread_pool.
/// Posts GameRunner work units to the pool, collects aggregate results.

#include "core/card_db.h"
#include "cards/card_registry.h"
#include "engine/game_runner.h"
#include "rules/deck_validator.h"

namespace riftbound {

class BatchRunner {
public:
    BatchRunner(const CardDB& card_db,
                const CardRegistry& card_registry,
                int num_threads);

    /// Run N games with the given decks and config template.
    /// Results are written to the provided AggregateResults object.
    /// If a game throws, games not yet started are skipped and the first
    /// exception is rethrown here once the running ones have finished.
    ///
    /// `telemetry`, when not null, receives every finished game's per-card
    /// telemetry: each game fills its own local collector (the engine takes
    /// no lock) which is merged in under a mutex once the game ends. The
    /// merge only adds counters, so the totals do not depend on scheduling.
    /// Its seat tracking (setTracked) is honoured. `results.record_games`
    /// asks for one GameRecord per game in `results.games`.
    void runBatch(
        const DeckSubmission& deck1,
        const DeckSubmission& deck2,
        int num_games,
        const GameConfig& config_template,
        AggregateResults& results,
        CardTelemetryCollector* telemetry = nullptr);

private:
    const CardDB& card_db_;
    const CardRegistry& card_registry_;
    int num_threads_;
};

} // namespace riftbound
