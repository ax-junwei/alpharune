#pragma once
/// @file card_telemetry.h
/// Per-card telemetry for simulated games (PR 3, deck explorer).
///
/// A CardTelemetryCollector accumulates, per seat and per CardDefId, how often
/// a card was in a deck, in the post-mulligan opening hand, drawn (in hand at
/// any point), played and stuck in hand, with the outcome of each game in
/// each bucket, plus play-efficiency sums. GameEngine::runGame fills one when
/// handed a non-null pointer; with nullptr (the default) the engine does no
/// telemetry work and allocates nothing for it.
///
/// BatchRunner::runBatch gives every game its own local collector and merges
/// it into the caller's collector once the game ends (sums only, so the
/// merged totals do not depend on thread scheduling).
///
/// Presence counts are at most +1 per game per seat per CardDefId. Outcomes:
/// a game with a winner is "decided" (wins_* / losses_*); a game that hit the
/// turn limit is a timeout (timeouts_*); any other game without a winner is a
/// draw (draws_*). Win rates are over decided games only.

#include "core/card_db.h"
#include "core/types.h"

#include <array>
#include <cstdint>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

namespace riftbound {

struct GameState;
struct CardPlayedEvent;

/// Outcome of one game for one seat.
enum class SeatOutcome : uint8_t { Win, Loss, Draw, Timeout };

/// Counters for one card (one seat, one CardDefId, or a name aggregate).
struct CardTelemetryStats {
    // Presence (games; at most +1 per game per seat).
    int64_t games_in_deck = 0;
    int64_t games_in_opening_hand = 0;  // post-mulligan
    int64_t games_drawn = 0;            // opening hand OR in hand at any point
    int64_t games_played = 0;
    int64_t games_stuck_in_hand = 0;    // drawn, never played, still in hand at game end

    // Outcomes per presence bucket.
    int64_t wins_in_deck = 0, losses_in_deck = 0, draws_in_deck = 0, timeouts_in_deck = 0;
    int64_t wins_in_opening_hand = 0, losses_in_opening_hand = 0, draws_in_opening_hand = 0,
            timeouts_in_opening_hand = 0;
    int64_t wins_drawn = 0, losses_drawn = 0, draws_drawn = 0, timeouts_drawn = 0;
    int64_t wins_played = 0, losses_played = 0, draws_played = 0, timeouts_played = 0;

    // Play efficiency (every play, not once per game).
    int64_t total_plays = 0;
    int64_t total_energy_spent = 0;
    int64_t total_printed_energy = 0;
    int64_t total_turn_played = 0;
    int64_t free_plays = 0;  // printed energy > 0, none spent

    void add(const CardTelemetryStats& o);
    bool operator==(const CardTelemetryStats&) const = default;
};

/// Rates derived from CardTelemetryStats (see deriveTelemetry).
struct CardTelemetryDerived {
    int64_t n_drawn = 0;       // wins_drawn + losses_drawn
    int64_t n_not_drawn = 0;   // decided in-deck games where it was not drawn
    int64_t n_played = 0;      // wins_played + losses_played
    double wr_in_deck = 0.0;
    double wr_drawn = 0.0;
    double wr_not_drawn = 0.0;
    double wr_played = 0.0;
    double delta_drawn_wr = 0.0;   // wr_drawn - wr_not_drawn (0 when either side is empty)
    double delta_played_wr = 0.0;  // wr_played - wr_not_drawn (0 when either side is empty)
    double stuck_rate = 0.0;       // games_stuck_in_hand / max(1, games_drawn)
    double avg_discount_realized = 0.0;  // (printed - spent) / total_plays
    double avg_turn_played = 0.0;
    bool low_sample = true;        // n_drawn < 10 || n_not_drawn < 5
};

/// The derived rates. Every ratio with a zero denominator is 0.
CardTelemetryDerived deriveTelemetry(const CardTelemetryStats& s);

/// One row of a name-aggregated report.
struct CardTelemetrySummary {
    std::string name;  // lower-case card name
    std::string printed_name;
    CardTelemetryStats stats;
    CardTelemetryDerived derived;
};

class CardTelemetryCollector {
public:
    using SeatMap = std::map<CardDefId, CardTelemetryStats>;

    /// Per-card stats of a seat (Player1 / Player2).
    SeatMap& seat(PlayerId p) { return seats_[index(p)]; }
    const SeatMap& seat(PlayerId p) const { return seats_[index(p)]; }

    /// Games recorded for a seat, by outcome.
    struct SeatGames {
        int64_t games = 0, wins = 0, losses = 0, draws = 0, timeouts = 0;
        bool operator==(const SeatGames&) const = default;
    };
    const SeatGames& games(PlayerId p) const { return games_[index(p)]; }

    /// Whether games record this seat (both by default). An untracked seat
    /// costs nothing per game.
    void setTracked(PlayerId p, bool on) { tracked_[index(p)] = on; }
    bool tracked(PlayerId p) const { return tracked_[index(p)]; }

    /// Adds `other`'s counters seat by seat.
    void merge(const CardTelemetryCollector& other);
    /// Adds `other`'s seat `from` into this collector's seat `to`.
    void mergeSeat(const CardTelemetryCollector& other, PlayerId from, PlayerId to);

    void clear();
    bool empty() const { return games_[0].games == 0 && games_[1].games == 0; }

    /// Name-aggregated rows (lower-case name), over the seats asked for,
    /// sorted by name. A card name printed on several CardDefIds is one row.
    std::vector<CardTelemetrySummary> summarize(const CardDB& db, bool seat1 = true,
                                                bool seat2 = true) const;

    /// Record one finished game's per-seat facts (used by CardTelemetryGame).
    void recordGame(PlayerId p, SeatOutcome outcome);

    static int index(PlayerId p) { return p == PlayerId::Player2 ? 1 : 0; }

private:
    std::array<SeatMap, 2> seats_;
    std::array<SeatGames, 2> games_{};
    std::array<bool, 2> tracked_{true, true};
};

/// The per-game recorder GameEngine drives while a collector is attached.
/// begin() after setup, observeHands() at every decision, markOpeningHands()
/// after the mulligans, onCardPlayed() per CardPlayedEvent, finish() at the
/// end. finish() writes into the sink.
class CardTelemetryGame {
public:
    CardTelemetryGame(CardTelemetryCollector& sink, const CardDB& db) : sink_(sink), db_(db) {}

    void begin(const GameState& state);
    void observeHands(const GameState& state);
    void markOpeningHands(const GameState& state);
    void onCardPlayed(const GameState& state, const CardPlayedEvent& e);
    void finish(const GameState& state);

private:
    struct Tracked {
        CardDefId def = kInvalidId;
        uint8_t seat = 0;
        bool champion = false;  // starts in the champion zone: never "drawn"
        bool opening = false;
        bool seen = false;
        bool played = false;
    };
    struct Plays {
        int64_t plays = 0, energy = 0, printed = 0, turns = 0, free_plays = 0;
    };

    CardTelemetryCollector& sink_;
    const CardDB& db_;
    std::unordered_map<uint32_t, Tracked> objects_;  // GameObjectId raw -> card
    std::array<std::map<CardDefId, Plays>, 2> plays_;
    bool finished_ = false;
};

}  // namespace riftbound
