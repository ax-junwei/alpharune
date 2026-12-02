#pragma once
/// @file mcts_agent.h
/// AgentInterface adapters for search: OpenSpiel's MCTSBot, and an information-set
/// MCTS (the ISMCTSBot algorithm, see IsMctsSearch in agents/ismcts_search.h).
///
/// `MctsAgent` is perfect-information search (it sees hidden cards);
/// `IsMctsAgent` is honest by default: it searches worlds drawn from what its
/// player knows (determinizer.h). Both need the mirror described here — the
/// honest one only as the position its worlds are drawn from.
///
/// MCTS works on a clone-able `open_spiel::State` that wraps the
/// engine. The agent keeps one such state as a mirror of the game it is
/// playing in: at each `selectAction` it replays the choices the live
/// game has made since the agent's previous decision
/// (`GameState::action_history`, one exact token per decision) onto the
/// mirror, then searches from it. The mirror is built from the same
/// decks and engine seed, so it is the live position exactly — RNG stream
/// included — at every kind of decision, mid-chain and mid-combat too.
///
/// If the history cannot reproduce the live state (wrong `engine_seed`,
/// or `StateEditor` god-mode edits, which bypass the engine and its
/// history), the agent falls back to resuming a copy of the live
/// GameState. That works only at top-level main-phase decisions, and the
/// copy's future shuffles are not the live game's; any other decision is
/// then answered with a uniformly random legal action instead of a search.
///
/// The agent is single-threaded internally. Two instances in the same
/// game are independent: each owns its mirror and its search tree.
///
/// Wiring: see `buildAgent` in `src/main.cpp` (`mcts:sims=N`).

#include "agent_interface.h"
#include "agents/determinizer_mode.h"
#include "agents/ismcts_search_options.h"
#include "agents/search_agent_spec.h"
#include "agents/search_summary.h"

#include <cstdint>
#include <memory>
#include <random>
#include <string>
#include <vector>

// The OpenSpiel evaluator is only held by shared_ptr here; the header
// stays free of OpenSpiel/absl includes (riftbound_tests links only
// riftbound_core and includes this header).
namespace open_spiel::algorithms { class Evaluator; }

namespace riftbound {

/// Perfect-information MCTS: searches in exact copies of the live game, so it
/// sees the opponent's hand, both deck orders and every future shuffle. A
/// benchmark rung only, never a teacher (it would teach acting on cards a
/// player cannot see); the honest search is IsMctsAgent.
class MctsAgent : public AgentInterface {
public:
    /// `deck1_path` / `deck2_path` MUST match the decks of the engine
    /// running this game. `registry_path` is ignored (card data is
    /// compiled in); the parameter is kept for source compatibility.
    /// `engine_seed` MUST equal the seed passed to GameEngine::runGame
    /// for this game: the mirror replays the live game's choices on an
    /// engine seeded with it. With a different seed the replay does not
    /// reproduce the live state; the agent detects that and degrades as
    /// described above rather than planning in a phantom game.
    /// `mcts_seed` drives MCTSBot's internal exploration RNG — it
    /// affects tiebreak order in the search tree but not the game
    /// state. Distinct per-seat so two MctsAgent instances in the
    /// same game explore independent trees.
    /// `sims` is the MCTSBot simulation budget per decision.
    MctsAgent(std::string deck1_path,
              std::string deck2_path,
              std::string registry_path,
              uint64_t    engine_seed,
              uint64_t    mcts_seed,
              int         sims,
              MatchFormat format = MatchFormat::BestOf1);
    ~MctsAgent() override;

    MctsAgent(const MctsAgent&) = delete;
    MctsAgent& operator=(const MctsAgent&) = delete;

    Intent selectAction(
        const GameState& state,
        const std::vector<Intent>& legal_actions
    ) override;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

/// Information-set MCTS — same wiring shape as MctsAgent. The search is the
/// algorithm of OpenSpiel's `ISMCTSBot` (UCT, one world per simulation, tree
/// nodes keyed by what the player to move observes), implemented in
/// agents/ismcts_search.cpp with ordered containers so that a game is a
/// function of its seeds (`IsMctsSearch`, shared with V3 self-play). This
/// agent always searches with `SelectionPolicy::UCT`.
///
/// **Honest by default** (`WorldModel::Sampled`): each simulation runs in a
/// world drawn by `WorldSampler` (determinizer.h) from what the deciding
/// player knows — the opponent's hand, facedown cards and deck drawn from a
/// model of a legal deck around their legend, both deck orders shuffled except
/// the slots the player knows, the engine's RNG reseeded. The search never
/// reads a card the player cannot see: two live games that differ only in
/// such cards give the same search (IsMctsHonestTest). It still needs both
/// deck lists and the engine seed, as MctsAgent does, to keep a mirror of the
/// live game that the worlds are drawn from — only the drawing is honest.
///
/// `det` (DeterminizerOptions) chooses how a sampled world draws the
/// opponent's unseen cards: Uniform (the default: a random legal deck around
/// their legend) or Weighted (tournament-weighted: the legend's tournament
/// lists conditioned on what the player has seen, agents/deck_prior.h; the
/// prior is read once per process, `DeckPriorIndex::shared`). Weighted with
/// `WorldModel::Perfect` is rejected (std::invalid_argument).
///
/// `WorldModel::Perfect` searches in copies of the real game instead: it sees
/// the opponent's hand and both deck orders. A benchmark rung only, never a
/// teacher. The root mix is the same either way: it chooses among legal
/// actions and does not change what a world is allowed to see.
///
/// The move played is `chooseMixedRootAction` on the root visits: every
/// action with at least three quarters of the leader's visits is drawn in
/// proportion to its own visits, from the search seed. One action in that
/// set is played outright, so a clear best stays pure and does not draw.
/// The same seed repeats the same choice. `lastSearch()` still reports
/// every option's visits.
///
/// Decisions not searched: the setup battlefield choice of a Match (CR 488.5;
/// the opponent's pick is held by the engine's suspended call, which a world
/// cannot redraw — item L3) is answered uniformly from the agent's RNG. A
/// Duel (the default, CR 487.5) has no such decision. `format` must be the
/// live game's Mode of Play: the mirror plays the same setup.
class IsMctsAgent : public AgentInterface {
public:
    enum class WorldModel { Sampled, Perfect };

    IsMctsAgent(std::string deck1_path,
                std::string deck2_path,
                std::string registry_path,
                uint64_t    engine_seed,
                uint64_t    mcts_seed,
                int         sims,
                WorldModel  world = WorldModel::Sampled,
                MatchFormat format = MatchFormat::BestOf1,
                DeterminizerOptions det = {},
                IsMctsSearchOptions select = {},
                std::shared_ptr<::open_spiel::algorithms::Evaluator> evaluator = nullptr);
    ~IsMctsAgent() override;

    IsMctsAgent(const IsMctsAgent&) = delete;
    IsMctsAgent& operator=(const IsMctsAgent&) = delete;

    Intent selectAction(
        const GameState& state,
        const std::vector<Intent>& legal_actions
    ) override;

    /// The root of the search behind the last answer (see SearchSummary).
    const SearchSummary& lastSearch() const;

    /// Check every sampled world against the searcher's knowledge
    /// (WorldSampler::check) and throw std::logic_error on a disagreement.
    /// Off by default (costs a second pass per simulation); also switched on
    /// by the environment variable RIFTBOUND_ISMCTS_CHECK_WORLDS=1.
    void setCheckWorlds(bool on);
    /// Worlds checked so far.
    long worldsChecked() const;
    /// How its sampled worlds draw the opponent's unseen cards (Uniform for
    /// world=perfect, which draws none).
    DeterminizerMode determinizerMode() const;

    /// Evaluator calls (Evaluate / EvaluateAndPrior) across every search
    /// this seat has run.
    long evaluatorCalls() const;

    /// The options this seat was built with (UCT c=2 unless the caller set
    /// select / c / the Gumbel keys).
    const IsMctsSearchOptions& searchOptions() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

/// A seat for a real game: the honest information-set search (`IsMctsAgent`,
/// sampled worlds), answering only with an action the engine offered. The
/// action it plays is that search's root mix.
///
/// CLI: `alpha`, or `alpha:sims=N[,world=sampled|perfect][,det=uniform|weighted]`
/// plus `select=uct|puct|gumbel` (default uct), `c=X`, the Gumbel keys, and
/// `model=PATH` (a V3 checkpoint as the evaluator, LibTorch builds)
/// (agents/search_agent_spec.h). With no `sims`,
/// the budget is `kDefaultSims` — 50, the same budget as the
/// `ismcts:sims=50` matchup seat. `world=perfect` searches the real hidden
/// cards instead. Under Gumbel the seat plays the Sequential-Halving final
/// action (`summary.chosen`) with no root mix; `gscale` defaults to 0.
class AlphaAgent : public AgentInterface {
public:
    /// Simulation budget of a bare `alpha` spec.
    static constexpr int kDefaultSims = 50;

    AlphaAgent(std::string deck1_path,
               std::string deck2_path,
               std::string registry_path,
               uint64_t    engine_seed,
               uint64_t    search_seed,
               int         sims = kDefaultSims,
               IsMctsAgent::WorldModel world = IsMctsAgent::WorldModel::Sampled,
               MatchFormat format = MatchFormat::BestOf1,
               DeterminizerOptions det = {},
               IsMctsSearchOptions select = {},
               std::shared_ptr<::open_spiel::algorithms::Evaluator> evaluator = nullptr);
    ~AlphaAgent() override;

    AlphaAgent(const AlphaAgent&) = delete;
    AlphaAgent& operator=(const AlphaAgent&) = delete;

    Intent selectAction(
        const GameState& state,
        const std::vector<Intent>& legal_actions
    ) override;

    const SearchSummary& lastSearch() const;
    void setCheckWorlds(bool on);
    long worldsChecked() const;
    DeterminizerMode determinizerMode() const;
    long evaluatorCalls() const;
    const IsMctsSearchOptions& searchOptions() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

/// Build an ismcts / alpha / mcts seat from a parsed spec (shared by
/// `riftbound`, `search_strength`, and `deck_explorer`). `model=PATH` loads
/// a V3 checkpoint as the evaluator (LibTorch builds); a bad path throws
/// with the path in the message. `model_evaluator`, when set, is used
/// instead of loading `spec.model` again (see loadSearchAgentModel).
std::unique_ptr<AgentInterface> makeSearchAgent(
    const SearchAgentSpec& spec,
    const std::string& deck1,
    const std::string& deck2,
    const std::string& registry,
    uint64_t engine_seed,
    uint64_t agent_seed,
    MatchFormat format = MatchFormat::BestOf1,
    std::shared_ptr<::open_spiel::algorithms::Evaluator> model_evaluator = nullptr);

/// Load `spec.model` once (nullptr when the spec has no model=). Tools call
/// this at startup so a bad checkpoint is a clear one-line error before any
/// game starts, and share the evaluator across games and threads.
std::shared_ptr<::open_spiel::algorithms::Evaluator>
loadSearchAgentModel(const SearchAgentSpec& spec);

/// Map a parsed ismcts/alpha spec onto search options. `gscale` defaults to
/// 0 (agent-seat Q6) unless the spec set it. `root_player_keys` is true for
/// sampled worlds, false for world=perfect, as today's seats.
IsMctsSearchOptions searchOptionsFromSpec(const SearchAgentSpec& spec, bool root_player_keys);

} // namespace riftbound
