#include "agents/search_agent_spec.h"

#include "rules/region_filter.h"

#include <algorithm>
#include <cmath>
#include <set>
#include <stdexcept>

namespace riftbound {

bool isSearchAgentKind(const std::string& kind) {
    return kind == "mcts" || kind == "ismcts" || kind == "alpha";
}

bool searchAgentTakesWorld(const std::string& kind) {
    return kind == "ismcts" || kind == "alpha";
}

namespace {

bool isIntKey(const std::string& key) { return key == "sims" || key == "m"; }

bool isDoubleKey(const std::string& key) {
    return key == "c" || key == "c_visit" || key == "c_scale" || key == "gscale";
}

bool isGumbelOnlyKey(const std::string& key) {
    return key == "m" || key == "c_visit" || key == "c_scale" || key == "gscale" ||
           key == "nonroot";
}

int parseInt(const std::string& val, const std::string& spec, const std::string& key) {
    std::size_t used = 0;
    int n = 0;
    try {
        n = std::stoi(val, &used);
    } catch (const std::exception&) {
        used = 0;
    }
    if (used == 0 || used != val.size())
        throw std::invalid_argument("Agent spec '" + spec + "': " + key +
                                    " must be a whole number, got '" + val + "'.");
    return n;
}

double parseDouble(const std::string& val, const std::string& spec, const std::string& key) {
    std::size_t used = 0;
    double x = 0.0;
    try {
        x = std::stod(val, &used);
    } catch (const std::exception&) {
        used = 0;
    }
    if (used == 0 || used != val.size() || !std::isfinite(x))
        throw std::invalid_argument("Agent spec '" + spec + "': " + key +
                                    " must be a finite number, got '" + val + "'.");
    return x;
}

}  // namespace

std::string expandSearchAgentAlias(const std::string& s) {
    const auto colon = s.find(':');
    if (colon == std::string::npos) return s;
    const std::string rest = s.substr(colon + 1);
    if (rest.find('=') != std::string::npos) return s;
    const std::string kind = s.substr(0, colon);
    if (kind == "ismcts-perfect") return "ismcts:sims=" + rest + ",world=perfect";
    if (kind == "ismcts" || kind == "mcts" || kind == "alpha") return kind + ":sims=" + rest;
    return s;
}

std::string appendSearchSelect(const std::string& spec, const std::string& select) {
    const auto colon = spec.find(':');
    if (colon == std::string::npos) return spec + ":select=" + select;
    // An exact `select` key among the options, not a substring (a model
    // path may contain "select=").
    const std::string rest = spec.substr(colon + 1);
    std::size_t i = 0;
    while (i <= rest.size()) {
        std::size_t comma = rest.find(',', i);
        if (comma == std::string::npos) comma = rest.size();
        const std::string item = rest.substr(i, comma - i);
        if (item.substr(0, item.find('=')) == "select") return spec;
        i = comma + 1;
    }
    return spec + ",select=" + select;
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
    std::set<std::string> seen;
    if (colon != std::string::npos) {
        const std::string rest = s.substr(colon + 1);
        std::size_t i = 0;
        while (i < rest.size()) {
            std::size_t comma = rest.find(',', i);
            if (comma == std::string::npos) comma = rest.size();
            const std::string item = rest.substr(i, comma - i);
            const auto eq = item.find('=');
            const std::string key = item.substr(0, eq);
            const bool known =
                key == "sims" ||
                (world_kind && (key == "world" || key == "det" || key == "det_region" ||
                                key == "select" || key == "c" || key == "m" ||
                                key == "c_visit" || key == "c_scale" || key == "gscale" ||
                                key == "nonroot")) ||
                (out.kind == "alpha" && key == "model");
            if (!known || eq == std::string::npos) {
                std::string expected = world_kind
                    ? " Expected sims=N, world=sampled|perfect, det=uniform|weighted, "
                      "det_region=CODES, select=uct|puct|gumbel, c=X, or the Gumbel "
                      "keys m=, c_visit=, c_scale=, gscale=, nonroot=."
                    : " Expected sims=N.";
                if (out.kind == "alpha") expected += " alpha also takes model=PATH.";
                if (!world_kind && (key == "det" || key == "det_region"))
                    expected += " det= applies only to agents that draw worlds (ismcts, alpha).";
                if (!world_kind && (key == "select" || key == "c" || isGumbelOnlyKey(key)))
                    expected += " select= applies only to ismcts and alpha, not mcts.";
                if (out.kind != "alpha" && key == "model")
                    expected += " model= applies only to alpha seats.";
                throw std::invalid_argument("Agent spec '" + s + "': unrecognised option '" +
                                            item + "'." + expected);
            }
            if (!seen.insert(key).second)
                throw std::invalid_argument("Agent spec '" + s + "': " + key +
                                            "= is given more than once.");
            const std::string val = item.substr(eq + 1);
            if (key == "world") {
                if (val == "perfect") out.perfect_world = true;
                else if (val == "sampled") out.perfect_world = false;
                else
                    throw std::invalid_argument("Agent spec '" + s +
                                                "': world must be sampled or perfect, got '" +
                                                val + "'.");
            } else if (key == "det") {
                if (val == "weighted") out.det = DeterminizerMode::Weighted;
                else if (val == "uniform") out.det = DeterminizerMode::Uniform;
                else
                    throw std::invalid_argument("Agent spec '" + s +
                                                "': det must be uniform or weighted, got '" +
                                                val + "'.");
                out.det_set = true;
            } else if (key == "det_region") {
                std::string spec = val;
                std::replace(spec.begin(), spec.end(), '+', ',');
                try {
                    out.det_region = RegionFilter::parse(spec).describe();
                } catch (const std::exception& e) {
                    throw std::invalid_argument("Agent spec '" + s + "': det_region: " +
                                                e.what());
                }
                region_set = true;
            } else if (key == "select") {
                if (val != "uct" && val != "puct" && val != "gumbel")
                    throw std::invalid_argument(
                        "Agent spec '" + s +
                        "': select must be uct, puct or gumbel, got '" + val + "'.");
                out.select = val;
                out.select_set = true;
            } else if (key == "nonroot") {
                if (val != "deterministic" && val != "puct")
                    throw std::invalid_argument(
                        "Agent spec '" + s +
                        "': nonroot must be deterministic or puct, got '" + val + "'.");
                out.gumbel_nonroot = val;
                out.gumbel_nonroot_set = true;
            } else if (key == "model") {
                if (val.empty())
                    throw std::invalid_argument("Agent spec '" + s +
                                                "': model=PATH needs a non-empty path.");
                out.model = val;
            } else if (isIntKey(key)) {
                const int n = parseInt(val, s, key);
                if (key == "sims") {
                    out.sims = n;
                    out.sims_set = true;
                } else {
                    if (n < 0)
                        throw std::invalid_argument("Agent spec '" + s +
                                                    "': m must be >= 0 (0 = auto), got '" +
                                                    val + "'.");
                    out.gumbel_m = n;
                    out.gumbel_m_set = true;
                }
            } else if (isDoubleKey(key)) {
                const double x = parseDouble(val, s, key);
                if (key == "c" && x <= 0.0)
                    throw std::invalid_argument("Agent spec '" + s +
                                                "': c must be > 0, got '" + val + "'.");
                if (key != "c" && x < 0.0)
                    throw std::invalid_argument("Agent spec '" + s + "': " + key +
                                                " must be >= 0, got '" + val + "'.");
                if (key == "c") {
                    out.c = x;
                    out.c_set = true;
                } else if (key == "c_visit") {
                    out.gumbel_c_visit = x;
                    out.gumbel_c_visit_set = true;
                } else if (key == "c_scale") {
                    out.gumbel_c_scale = x;
                    out.gumbel_c_scale_set = true;
                } else {
                    out.gumbel_scale = x;
                    out.gumbel_scale_set = true;
                }
            }
            i = comma + 1;
        }
    }
    if (out.perfect_world && (out.det_set || region_set))
        throw std::invalid_argument(
            "Agent spec '" + s +
            "': det= and det_region= choose how a sampled world is drawn; "
            "world=perfect searches the real cards and draws none.");
    if (region_set && out.det != DeterminizerMode::Weighted)
        throw std::invalid_argument("Agent spec '" + s + "': det_region= needs det=weighted.");
    if (out.select != "gumbel" &&
        (out.gumbel_m_set || out.gumbel_c_visit_set || out.gumbel_c_scale_set ||
         out.gumbel_scale_set || out.gumbel_nonroot_set))
        throw std::invalid_argument(
            "Agent spec '" + s +
            "': m=, c_visit=, c_scale=, gscale= and nonroot= are Gumbel keys "
            "(they need select=gumbel).");
    if (out.kind == "alpha" && !out.sims_set) out.sims = kDefaultAlphaSims;
    if (out.sims <= 0)
        throw std::invalid_argument("Agent '" + out.kind +
                                    "' requires sims=N with N > 0 (e.g. " + out.kind +
                                    ":sims=50).");
    return out;
}

}  // namespace riftbound
