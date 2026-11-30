/// @file card_telemetry.cpp
/// See card_telemetry.h.

#include "engine/card_telemetry.h"

#include "core/events.h"
#include "core/game_state.h"

#include <algorithm>
#include <cctype>
#include <set>

namespace riftbound {

void CardTelemetryStats::add(const CardTelemetryStats& o) {
    games_in_deck += o.games_in_deck;
    games_in_opening_hand += o.games_in_opening_hand;
    games_drawn += o.games_drawn;
    games_played += o.games_played;
    games_stuck_in_hand += o.games_stuck_in_hand;
    wins_in_deck += o.wins_in_deck;
    losses_in_deck += o.losses_in_deck;
    draws_in_deck += o.draws_in_deck;
    timeouts_in_deck += o.timeouts_in_deck;
    wins_in_opening_hand += o.wins_in_opening_hand;
    losses_in_opening_hand += o.losses_in_opening_hand;
    draws_in_opening_hand += o.draws_in_opening_hand;
    timeouts_in_opening_hand += o.timeouts_in_opening_hand;
    wins_drawn += o.wins_drawn;
    losses_drawn += o.losses_drawn;
    draws_drawn += o.draws_drawn;
    timeouts_drawn += o.timeouts_drawn;
    wins_played += o.wins_played;
    losses_played += o.losses_played;
    draws_played += o.draws_played;
    timeouts_played += o.timeouts_played;
    total_plays += o.total_plays;
    total_energy_spent += o.total_energy_spent;
    total_printed_energy += o.total_printed_energy;
    total_turn_played += o.total_turn_played;
    free_plays += o.free_plays;
}

namespace {

double ratio(int64_t num, int64_t den) {
    return den > 0 ? static_cast<double>(num) / static_cast<double>(den) : 0.0;
}

std::string lowerCopy(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return s;
}

/// Adds one outcome to a bucket's four counters.
void count(SeatOutcome o, int64_t& w, int64_t& l, int64_t& d, int64_t& t) {
    switch (o) {
        case SeatOutcome::Win: ++w; break;
        case SeatOutcome::Loss: ++l; break;
        case SeatOutcome::Draw: ++d; break;
        case SeatOutcome::Timeout: ++t; break;
    }
}

}  // namespace

CardTelemetryDerived deriveTelemetry(const CardTelemetryStats& s) {
    CardTelemetryDerived d;
    d.n_drawn = s.wins_drawn + s.losses_drawn;
    const int64_t wins_not_drawn = s.wins_in_deck - s.wins_drawn;
    const int64_t losses_not_drawn = s.losses_in_deck - s.losses_drawn;
    d.n_not_drawn = wins_not_drawn + losses_not_drawn;
    d.n_played = s.wins_played + s.losses_played;
    d.wr_in_deck = ratio(s.wins_in_deck, s.wins_in_deck + s.losses_in_deck);
    d.wr_drawn = ratio(s.wins_drawn, d.n_drawn);
    d.wr_not_drawn = ratio(wins_not_drawn, d.n_not_drawn);
    d.wr_played = ratio(s.wins_played, d.n_played);
    d.delta_drawn_wr = (d.n_drawn > 0 && d.n_not_drawn > 0) ? d.wr_drawn - d.wr_not_drawn : 0.0;
    d.delta_played_wr = (d.n_played > 0 && d.n_not_drawn > 0) ? d.wr_played - d.wr_not_drawn : 0.0;
    d.stuck_rate = static_cast<double>(s.games_stuck_in_hand) /
                   static_cast<double>(std::max<int64_t>(1, s.games_drawn));
    d.avg_discount_realized = ratio(s.total_printed_energy - s.total_energy_spent, s.total_plays);
    d.avg_turn_played = ratio(s.total_turn_played, s.total_plays);
    d.low_sample = d.n_drawn < 10 || d.n_not_drawn < 5;
    return d;
}

// ── CardTelemetryCollector ─────────────────────────────────────────────────

void CardTelemetryCollector::merge(const CardTelemetryCollector& other) {
    mergeSeat(other, PlayerId::Player1, PlayerId::Player1);
    mergeSeat(other, PlayerId::Player2, PlayerId::Player2);
}

void CardTelemetryCollector::mergeSeat(const CardTelemetryCollector& other, PlayerId from,
                                       PlayerId to) {
    SeatMap& dst = seats_[index(to)];
    for (const auto& [id, stats] : other.seats_[index(from)]) dst[id].add(stats);
    SeatGames& g = games_[index(to)];
    const SeatGames& o = other.games_[index(from)];
    g.games += o.games;
    g.wins += o.wins;
    g.losses += o.losses;
    g.draws += o.draws;
    g.timeouts += o.timeouts;
}

void CardTelemetryCollector::clear() {
    for (auto& s : seats_) s.clear();
    games_ = {};
}

void CardTelemetryCollector::recordGame(PlayerId p, SeatOutcome outcome) {
    SeatGames& g = games_[index(p)];
    ++g.games;
    count(outcome, g.wins, g.losses, g.draws, g.timeouts);
}

std::vector<CardTelemetrySummary> CardTelemetryCollector::summarize(const CardDB& db, bool seat1,
                                                                    bool seat2) const {
    std::map<std::string, CardTelemetrySummary> rows;
    auto fold = [&](const SeatMap& m) {
        for (const auto& [id, stats] : m) {
            const CardDef& def = db.get(id);
            const std::string key = lowerCopy(def.name);
            CardTelemetrySummary& row = rows[key];
            if (row.name.empty()) {
                row.name = key;
                row.printed_name = def.name;
            }
            row.stats.add(stats);
        }
    };
    if (seat1) fold(seats_[0]);
    if (seat2) fold(seats_[1]);
    std::vector<CardTelemetrySummary> out;
    out.reserve(rows.size());
    for (auto& [key, row] : rows) {
        row.derived = deriveTelemetry(row.stats);
        out.push_back(std::move(row));
    }
    return out;
}

// ── CardTelemetryGame ──────────────────────────────────────────────────────

void CardTelemetryGame::begin(const GameState& state) {
    objects_.clear();
    for (auto& p : plays_) p.clear();
    finished_ = false;
    for (int s = 0; s < 2; ++s) {
        const PlayerId pid = s == 0 ? PlayerId::Player1 : PlayerId::Player2;
        if (!sink_.tracked(pid)) continue;
        const PlayerState& ps = state.players[static_cast<std::size_t>(s)];
        auto track = [&](GameObjectId id, bool champion) {
            if (!id.valid() || !state.objectExists(id)) return;
            Tracked t;
            t.def = state.getObject(id).card_def_id;
            t.seat = static_cast<uint8_t>(s);
            t.champion = champion;
            objects_[id.raw()] = t;
        };
        for (GameObjectId id : ps.main_deck) track(id, false);
        for (GameObjectId id : ps.hand) track(id, false);
        track(ps.chosen_champion, true);
    }
}

void CardTelemetryGame::observeHands(const GameState& state) {
    for (int s = 0; s < 2; ++s) {
        for (GameObjectId id : state.players[static_cast<std::size_t>(s)].hand) {
            auto it = objects_.find(id.raw());
            if (it != objects_.end() && !it->second.champion) it->second.seen = true;
        }
    }
}

void CardTelemetryGame::markOpeningHands(const GameState& state) {
    for (int s = 0; s < 2; ++s) {
        for (GameObjectId id : state.players[static_cast<std::size_t>(s)].hand) {
            auto it = objects_.find(id.raw());
            if (it == objects_.end() || it->second.champion) continue;
            it->second.opening = true;
            it->second.seen = true;
        }
    }
}

void CardTelemetryGame::onCardPlayed(const GameState& state, const CardPlayedEvent& e) {
    auto it = objects_.find(e.object.raw());
    if (it == objects_.end()) return;  // a token, or an untracked seat
    Tracked& t = it->second;
    t.played = true;
    Plays& p = plays_[t.seat][t.def];
    const int printed = db_.get(t.def).energy_cost;
    ++p.plays;
    p.energy += e.energy_spent;
    p.printed += printed;
    p.turns += state.turn.turn_number;
    if (printed > 0 && e.energy_spent == 0) ++p.free_plays;
}

void CardTelemetryGame::finish(const GameState& state) {
    if (finished_) return;
    finished_ = true;
    observeHands(state);

    const bool timeout = state.winner == PlayerId::None &&
                         state.game_over_reason == "Max turns reached";
    std::array<SeatOutcome, 2> outcome{};
    for (int s = 0; s < 2; ++s) {
        const PlayerId pid = s == 0 ? PlayerId::Player1 : PlayerId::Player2;
        if (state.winner == pid) outcome[s] = SeatOutcome::Win;
        else if (state.winner != PlayerId::None) outcome[s] = SeatOutcome::Loss;
        else outcome[s] = timeout ? SeatOutcome::Timeout : SeatOutcome::Draw;
    }

    // Per seat, per def: the OR of its copies' facts.
    struct Presence {
        bool opening = false, drawn = false, played = false, stuck = false;
    };
    std::array<std::map<CardDefId, Presence>, 2> presence;
    std::array<std::set<uint32_t>, 2> in_hand_now;
    for (int s = 0; s < 2; ++s)
        for (GameObjectId id : state.players[static_cast<std::size_t>(s)].hand)
            in_hand_now[static_cast<std::size_t>(s)].insert(id.raw());
    for (const auto& [raw, t] : objects_) {
        Presence& pr = presence[t.seat][t.def];
        pr.opening |= t.opening;
        pr.drawn |= t.seen;
        pr.played |= t.played;
        if (t.seen && !t.played && in_hand_now[t.seat].count(raw)) pr.stuck = true;
    }

    for (int s = 0; s < 2; ++s) {
        const PlayerId pid = s == 0 ? PlayerId::Player1 : PlayerId::Player2;
        if (!sink_.tracked(pid)) continue;
        sink_.recordGame(pid, outcome[s]);
        CardTelemetryCollector::SeatMap& dst = sink_.seat(pid);
        const SeatOutcome o = outcome[s];
        for (const auto& [def, pr] : presence[s]) {
            CardTelemetryStats& st = dst[def];
            ++st.games_in_deck;
            count(o, st.wins_in_deck, st.losses_in_deck, st.draws_in_deck, st.timeouts_in_deck);
            if (pr.opening) {
                ++st.games_in_opening_hand;
                count(o, st.wins_in_opening_hand, st.losses_in_opening_hand,
                      st.draws_in_opening_hand, st.timeouts_in_opening_hand);
            }
            if (pr.drawn) {
                ++st.games_drawn;
                count(o, st.wins_drawn, st.losses_drawn, st.draws_drawn, st.timeouts_drawn);
            }
            if (pr.played) {
                ++st.games_played;
                count(o, st.wins_played, st.losses_played, st.draws_played, st.timeouts_played);
            }
            // "Stuck": drawn, never played (no copy played), a copy still in hand.
            if (pr.stuck && !pr.played) ++st.games_stuck_in_hand;
        }
        for (const auto& [def, p] : plays_[s]) {
            CardTelemetryStats& st = dst[def];
            st.total_plays += p.plays;
            st.total_energy_spent += p.energy;
            st.total_printed_energy += p.printed;
            st.total_turn_played += p.turns;
            st.free_plays += p.free_plays;
        }
    }
}

}  // namespace riftbound
