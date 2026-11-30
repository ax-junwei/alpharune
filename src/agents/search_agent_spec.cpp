#include "agents/search_agent_spec.h"

#include "rules/region_filter.h"

#include <algorithm>
#include <stdexcept>

namespace riftbound {

bool isSearchAgentKind(const std::string& kind) {
    return kind == "mcts" || kind == "ismcts" || kind == "alpha";
}

bool searchAgentTakesWorld(const std::string& kind) {
    return kind == "ismcts" || kind == "alpha";
}

SearchAgentSpec parseSearchAgentSpec(const std::string& s) {
    SearchAgentSpec out;
    out.raw = s;
    const auto colon = s.find(':');
    out.kind = colon == std::string::npos ? s : s.substr(0, colon);
    if (!isSearchAgentKind(out.kind))
        throw std::invalid_argument("Unknown agent kind '" + out.kind +
                                    "'. Expected one of: mcts, ismcts, alpha.");
    const bool world_kind = searchAgentTakesWorld(out.kind);
    bool region_set = false;
    if (colon != std::string::npos) {
        const std::string rest = s.substr(colon + 1);
        // key=value pairs separated by commas.
        std::size_t i = 0;
        while (i < rest.size()) {
            std::size_t comma = rest.find(',', i);
            if (comma == std::string::npos) comma = rest.size();
            const std::string item = rest.substr(i, comma - i);
            const auto eq = item.find('=');
            const std::string key = item.substr(0, eq);
            const bool known = key == "sims" ||
                               (world_kind && (key == "world" || key == "det" || key == "det_region"));
            if (!known || eq == std::string::npos) {
                std::string expected = world_kind
                    ? " Expected sims=N, world=sampled|perfect, det=uniform|weighted or det_region=CODES."
                    : " Expected sims=N.";
                if (!world_kind && (key == "det" || key == "det_region"))
                    expected += " det= applies only to agents that draw worlds (ismcts, alpha).";
                throw std::invalid_argument("Agent spec '" + s + "': unrecognised option '" + item +
                                            "'." + expected);
            }
            const std::string val = item.substr(eq + 1);
            if (key == "world") {
                if (val == "perfect") out.perfect_world = true;
                else if (val == "sampled") out.perfect_world = false;
                else throw std::invalid_argument("Agent spec '" + s +
                                                 "': world must be sampled or perfect, got '" + val + "'.");
            } else if (key == "det") {
                if (val == "weighted") out.det = DeterminizerMode::Weighted;
                else if (val == "uniform") out.det = DeterminizerMode::Uniform;
                else throw std::invalid_argument("Agent spec '" + s +
                                                 "': det must be uniform or weighted, got '" + val + "'.");
                out.det_set = true;
            } else if (key == "det_region") {
                std::string spec = val;
                std::replace(spec.begin(), spec.end(), '+', ',');
                try {
                    out.det_region = RegionFilter::parse(spec).describe();
                } catch (const std::exception& e) {
                    throw std::invalid_argument("Agent spec '" + s + "': det_region: " + e.what());
                }
                region_set = true;
            } else {
                std::size_t used = 0;
                try { out.sims = std::stoi(val, &used); } catch (const std::exception&) { used = 0; }
                if (used == 0 || used != val.size())
                    throw std::invalid_argument("Agent spec '" + s +
                                                "': sims must be a whole number, got '" + val + "'.");
                out.sims_set = true;
            }
            i = comma + 1;
        }
    }
    if (out.perfect_world && (out.det_set || region_set))
        throw std::invalid_argument("Agent spec '" + s +
                                    "': det= and det_region= choose how a sampled world is drawn; "
                                    "world=perfect searches the real cards and draws none.");
    if (region_set && out.det != DeterminizerMode::Weighted)
        throw std::invalid_argument("Agent spec '" + s + "': det_region= needs det=weighted.");
    if (out.kind == "alpha" && !out.sims_set) out.sims = kDefaultAlphaSims;
    if (out.sims <= 0)
        throw std::invalid_argument("Agent '" + out.kind + "' requires sims=N with N > 0 (e.g. " +
                                    out.kind + ":sims=50).");
    return out;
}

}  // namespace riftbound
